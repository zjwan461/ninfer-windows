#pragma once

#include <cuda_bf16.h>
#include <math_constants.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

__device__ __forceinline__ std::int64_t sparse_cache_offset(std::int32_t page,
                                                             std::int32_t kv_head,
                                                             std::int32_t page_offset,
                                                             std::int32_t d, std::int32_t width,
                                                             std::int32_t kv_heads) {
    return static_cast<std::int64_t>(width) * 64 * (kv_head + kv_heads * page) +
           static_cast<std::int64_t>(width) * page_offset + d;
}

__global__ void kv_cache_append_bf16_kernel(const __nv_bfloat16* new_k,
                                            const __nv_bfloat16* new_v,
                                            const std::int32_t* positions, __nv_bfloat16* cache_k,
                                            __half* cache_v, const std::int32_t* tables,
                                            std::int32_t table_stride,
                                            const std::int32_t* table_rows, std::int32_t width,
                                            std::int32_t kv_heads, std::int32_t tokens) {
    const std::int32_t* block_table = tables + static_cast<std::int64_t>(table_rows[0]) * table_stride;
    const std::int32_t t  = blockIdx.x;
    const std::int32_t kv = blockIdx.y;
    if (t >= tokens) { return; }
    const std::int32_t position = positions[t];
    const std::int32_t page     = block_table[position >> 6];
    const std::int64_t base     = sparse_cache_offset(page, kv, position & 63, 0, width, kv_heads);
    for (std::int32_t d = threadIdx.x; d < width; d += blockDim.x) {
        cache_k[base + d] = new_k[static_cast<std::int64_t>(width) * (kv + kv_heads * t) + d];
        cache_v[base + d] = __float2half_rn(__bfloat162float(
            new_v[static_cast<std::int64_t>(width) * (kv + kv_heads * t) + d]));
    }
}

// One block per (query, head). D <= 256 and blockDim.x == 256.
__global__ void sparse_attention_bf16_kernel(const __nv_bfloat16* q, const __nv_bfloat16* new_k,
                                             const __nv_bfloat16* new_v,
                                             const std::int32_t* selection,
                                             const std::int32_t* positions,
                                             const __nv_bfloat16* cache_k,
                                             const __half* cache_v,
                                             const std::int32_t* tables, std::int32_t table_stride,
                                             const std::int32_t* table_rows, std::int32_t rows,
                                             std::int32_t tokens,
                                             std::int32_t heads, std::int32_t kv_heads,
                                             std::int32_t width, float scale,
                                             __nv_bfloat16* out) {
    __shared__ float reduction[256];
    const std::int32_t t   = blockIdx.x;
    const std::int32_t h   = blockIdx.y;
    const std::int32_t tid = threadIdx.x;
    const std::int32_t group  = heads / kv_heads;
    const std::int32_t kv     = h / group;
    const std::int32_t pos    = positions[t];
    const std::int32_t first_position = positions[0];
    const std::int32_t* block_table =
        tables + static_cast<std::int64_t>(table_rows[0]) * table_stride;
    const std::int64_t q_base = static_cast<std::int64_t>(width) * (h + static_cast<std::int64_t>(heads) * t);
    const float q_value       = tid < width ? __bfloat162float(q[q_base + tid]) : 0.0F;

    struct RowSource {
        const __nv_bfloat16* k;
        std::int64_t offset;
        bool from_chunk;
    };
    const auto row_source = [&](std::int32_t index) -> RowSource {
        if (index >= first_position && index < first_position + tokens) {
            return {new_k,
                    static_cast<std::int64_t>(width) *
                        (kv + static_cast<std::int64_t>(kv_heads) * (index - first_position)),
                    true};
        }
        const std::int32_t page = block_table[index >> 6];
        const std::int64_t offset = sparse_cache_offset(page, kv, index & 63, 0, width, kv_heads);
        return {cache_k, offset, false};
    };
    // 256 threads cover a 256-wide head; the reduction stays inside a warp and the per-warp
    // partials are read back by every thread, so a key costs one __syncthreads() instead of six.
    const std::int32_t warps = static_cast<std::int32_t>(blockDim.x) >> 5;
    const auto dot = [&](const __nv_bfloat16* k, std::int64_t offset) -> float {
        float partial = tid < width ? q_value * __bfloat162float(k[offset + tid]) : 0.0F;
        for (int delta = 16; delta > 0; delta >>= 1) {
            partial += __shfl_down_sync(0xffffffffu, partial, delta);
        }
        if ((tid & 31) == 0) { reduction[tid >> 5] = partial; }
        __syncthreads();
        float total = 0.0F;
        for (std::int32_t warp = 0; warp < warps; ++warp) { total += reduction[warp]; }
        // Every thread has read the partials before the next key overwrites them.
        __syncthreads();
        return total;
    };

    // One pass over the selection with an online softmax: the QK dot runs once per key instead of
    // twice, and the value accumulation stays in registers (only the score needs the block).
    float running_max = -CUDART_INF_F;
    float running_sum = 0.0F;
    float accumulated = 0.0F;
    for (std::int32_t r = 0; r < rows; ++r) {
        const std::int32_t index = selection[r + static_cast<std::int64_t>(rows) * t];
        if (index < 0 || index > pos) { continue; }
        const RowSource src   = row_source(index);
        const float score     = dot(src.k, src.offset) * scale;
        const float value     = tid < width
                                    ? (src.from_chunk ? __bfloat162float(new_v[src.offset + tid])
                                                      : __half2float(cache_v[src.offset + tid]))
                                    : 0.0F;
        if (score > running_max) {
            const float correction = __expf(running_max - score);
            running_sum            = running_sum * correction + 1.0F;
            accumulated            = accumulated * correction + value;
            running_max            = score;
        } else {
            const float weight = __expf(score - running_max);
            running_sum += weight;
            accumulated += weight * value;
        }
    }
    if (tid < width) {
        out[q_base + tid] =
            __float2bfloat16(running_sum > 0.0F ? accumulated / running_sum : 0.0F);
    }
}


// Decode attention over the selected cells, shaped like the chunked kernel Strata runs for the same
// attention: one block per (chunk of cells, KV head) serves every query head of the group from one
// read of the chunk, and a merge kernel rescales the partials with a log-sum-exp.
//
//   grid (tokens, kv_heads, chunks): chunk max, sum and value accumulator for the whole group
//   grid (tokens, heads):            merge the chunks
//
// Head width is the model's 256, so one warp covers a row with eight values per lane.
constexpr int kChunkCells    = 64;
constexpr int kChunkThreads  = 256;
constexpr int kChunkWarps    = kChunkThreads / 32;
constexpr int kChunkHeadDim  = 256;
constexpr int kChunkMaxGroup = 16;

__global__ void __launch_bounds__(kChunkThreads) sparse_attention_chunk_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const std::int32_t* selection, const std::int32_t* positions, const __nv_bfloat16* cache_k,
    const __half* cache_v, const std::int32_t* tables, std::int32_t table_stride,
    const std::int32_t* table_rows, std::int32_t rows, std::int32_t tokens, std::int32_t heads,
    std::int32_t kv_heads, std::int32_t chunks, float scale, float* part_m, float* part_l,
    float* part_acc) {
    __shared__ float scores[kChunkMaxGroup][kChunkCells];
    __shared__ std::int64_t offsets[kChunkCells];
    __shared__ bool live[kChunkCells];
    __shared__ bool from_chunk_cell[kChunkCells];
    // One staged key row: every warp of the group scores from shared instead of re-reading the row.
    __shared__ __nv_bfloat16 staged_k[kChunkHeadDim];
    const std::int32_t t     = blockIdx.x;
    const std::int32_t kv    = blockIdx.y;
    const std::int32_t chunk = blockIdx.z;
    const std::int32_t tid   = threadIdx.x;
    const std::int32_t lane  = tid & 31;
    const std::int32_t warp  = tid >> 5;
    const std::int32_t group = heads / kv_heads;
    if (group <= 0 || group > kChunkMaxGroup) { return; }
    const std::int32_t first_head     = kv * group;
    const std::int32_t pos            = positions[t];
    const std::int32_t first_position = positions[0];
    const std::int32_t* block_table =
        tables + static_cast<std::int64_t>(table_rows[0]) * table_stride;

    const std::int32_t begin = chunk * kChunkCells;
    const std::int32_t end   = min(begin + kChunkCells, rows);
    const std::int32_t cells = end > begin ? end - begin : 0;

    // One thread resolves one row: how a cell maps to the chunk or to a paged row is the same for
    // every head.
    if (tid < cells) {
        const std::int32_t index = selection[(begin + tid) + static_cast<std::int64_t>(rows) * t];
        const bool usable        = index >= 0 && index <= pos;
        live[tid]                = usable;
        const bool in_chunk      = usable && index >= first_position &&
                              index < first_position + tokens;
        from_chunk_cell[tid]     = in_chunk;
        offsets[tid] = in_chunk
                           ? static_cast<std::int64_t>(kChunkHeadDim) *
                                 (kv + static_cast<std::int64_t>(kv_heads) *
                                           (index - first_position))
                           : (usable ? sparse_cache_offset(block_table[index >> 6], kv, index & 63,
                                                          0, kChunkHeadDim, kv_heads)
                                     : 0);
    }
    __syncthreads();

    // Scores. Warp w owns heads w, w + kChunkWarps, ...: each lane covers eight dimensions, so a
    // row is one warp reduction and needs no block barrier.
    float q_local[kChunkMaxGroup][8];
    for (std::int32_t h = warp; h < group; h += kChunkWarps) {
        const std::int64_t q_base = static_cast<std::int64_t>(kChunkHeadDim) *
                                    (first_head + h + static_cast<std::int64_t>(heads) * t);
        for (std::int32_t j = 0; j < 8; ++j) {
            q_local[h][j] = __bfloat162float(q[q_base + lane * 8 + j]);
        }
    }
    for (std::int32_t c = 0; c < cells; ++c) {
        // Warp 0 stages the row once; the group's warps then score from shared, so a chunk's keys
        // are read from global memory once instead of once per query head.
        if (warp == 0 && live[c]) {
            const __nv_bfloat16* k_row = from_chunk_cell[c] ? new_k : cache_k;
            const uint4 packed =
                *reinterpret_cast<const uint4*>(k_row + offsets[c] + lane * 8);
            *reinterpret_cast<uint4*>(staged_k + lane * 8) = packed;
        }
        __syncthreads();
        if (!live[c]) {
            for (std::int32_t h = warp; h < group; h += kChunkWarps) {
                scores[h][c] = -CUDART_INF_F;
            }
            __syncthreads();
            continue;
        }
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(staged_k + lane * 8);
        float k_local[8];
        for (std::int32_t j = 0; j < 4; ++j) {
            const float2 both = __bfloat1622float2(pairs[j]);
            k_local[2 * j]    = both.x;
            k_local[2 * j + 1] = both.y;
        }
        for (std::int32_t h = warp; h < group; h += kChunkWarps) {
            float partial = 0.0F;
            for (std::int32_t j = 0; j < 8; ++j) { partial += k_local[j] * q_local[h][j]; }
            for (int delta = 16; delta > 0; delta >>= 1) {
                partial += __shfl_down_sync(0xffffffffu, partial, delta);
            }
            if (lane == 0) { scores[h][c] = partial * scale; }
        }
        __syncthreads();
    }
    __syncthreads();

    const std::int64_t slot =
        ((static_cast<std::int64_t>(t) * kv_heads + kv) * chunks + chunk) * kChunkMaxGroup;
    // Chunk max and weights for each head, warp-local: lane and lane + 32 split the cells.
    for (std::int32_t h = warp; h < group; h += kChunkWarps) {
        const float a = scores[h][lane];
        const float b = lane + 32 < cells ? scores[h][lane + 32] : -CUDART_INF_F;
        float maximum = fmaxf(a, b);
        for (int delta = 16; delta > 0; delta >>= 1) {
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, delta));
        }
        maximum = __shfl_sync(0xffffffffu, maximum, 0);
        const float ea = a == -CUDART_INF_F ? 0.0F : __expf(a - maximum);
        const float eb = b == -CUDART_INF_F ? 0.0F : __expf(b - maximum);
        float sum      = ea + eb;
        for (int delta = 16; delta > 0; delta >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        }
        if (lane == 0) {
            part_m[slot + h] = maximum;
            part_l[slot + h] = sum;
        }
        scores[h][lane] = ea;
        if (lane + 32 < cells) { scores[h][lane + 32] = eb; }
    }
    __syncthreads();

    // Values: thread t owns dimension t, so one V read serves every head of the group.
    float acc[kChunkMaxGroup];
    for (std::int32_t h = 0; h < group; ++h) { acc[h] = 0.0F; }
    for (std::int32_t c = 0; c < cells; ++c) {
        if (!live[c]) { continue; }
        const std::int64_t row = offsets[c];
        const float v          = from_chunk_cell[c] ? __bfloat162float(new_v[row + tid])
                                                    : __half2float(cache_v[row + tid]);
        for (std::int32_t h = 0; h < group; ++h) { acc[h] = fmaf(scores[h][c], v, acc[h]); }
    }
    for (std::int32_t h = 0; h < group; ++h) {
        part_acc[(slot + h) * kChunkHeadDim + tid] = acc[h];
    }
}

__global__ void __launch_bounds__(kChunkThreads) sparse_attention_merge_kernel(
    const float* part_m, const float* part_l, const float* part_acc, std::int32_t heads,
    std::int32_t chunks, std::int32_t kv_heads, std::int32_t tokens, __nv_bfloat16* out) {
    const std::int32_t t   = blockIdx.x;
    const std::int32_t h   = blockIdx.y;
    const std::int32_t tid = threadIdx.x;
    const std::int32_t group = heads / kv_heads;
    const std::int32_t kv    = h / group;
    // The kernel stores the group's heads by their local index.
    const std::int32_t local = h - kv * group;
    const std::int64_t base =
        (static_cast<std::int64_t>(t) * kv_heads + kv) * chunks * kChunkMaxGroup + local;
    float maximum = -CUDART_INF_F;
    for (std::int32_t c = 0; c < chunks; ++c) {
        const float m = part_m[base + static_cast<std::int64_t>(c) * kChunkMaxGroup];
        maximum       = m > maximum ? m : maximum;
    }
    float total = 0.0F;
    float acc   = 0.0F;
    for (std::int32_t c = 0; c < chunks; ++c) {
        const std::int64_t slot = base + static_cast<std::int64_t>(c) * kChunkMaxGroup;
        const float m           = part_m[slot];
        const float l           = part_l[slot];
        if (l <= 0.0F || m == -CUDART_INF_F) { continue; }
        const float factor = __expf(m - maximum);
        total += l * factor;
        acc += part_acc[slot * kChunkHeadDim + tid] * factor;
    }
    const std::int64_t q_base =
        static_cast<std::int64_t>(kChunkHeadDim) * (h + static_cast<std::int64_t>(heads) * t);
    out[q_base + tid] = __float2bfloat16(total > 0.0F ? acc / total : 0.0F);
}

} // namespace ninfer::ops::detail