#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/kernel/e8_root_codec.cuh"

#include <cstdio>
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
                                            const std::int32_t* table_rows, std::int32_t row_stride, std::int32_t width,
                                            std::int32_t kv_heads, std::int32_t tokens) {
    const std::int32_t* block_table = tables + static_cast<std::int64_t>(table_rows[blockIdx.x * row_stride]) * table_stride;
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
                                             const std::int32_t* table_rows, std::int32_t row_stride, std::int32_t rows,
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
        tables + static_cast<std::int64_t>(table_rows[t * row_stride]) * table_stride;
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
constexpr int kChunkBatch     = 8; // rows staged per barrier

// The chunked prompt kernel reads the paged cache directly. A quantized cache stores codes plus
// per-row (fp8) or per-group (int8) scales, so the same tiling needs a load that dequantizes; the
// mode selects it at compile time and leaves the bf16 path byte-identical.
enum class ChunkKvMode : int { Bf16 = 0, Fp8 = 1, Int8 = 2, Rk8v4 = 3, Rk4v4 = 4, Rk4v4E8 = 5, Rk2v4E8 = 6 };
constexpr std::int32_t kChunkScaleGroup = 64;

// The rotated storages put K and V through an in-group H64: keys are decoded and un-rotated for the
// dot product with a natural query, values stay in the H64 domain while they accumulate and the sum is
// rotated once. Both transforms are the same self-inverse butterfly, so one helper serves both.
__device__ constexpr bool chunk_kv_rotated(ChunkKvMode mode) {
    return mode == ChunkKvMode::Rk8v4 || mode == ChunkKvMode::Rk4v4 ||
           mode == ChunkKvMode::Rk4v4E8 || mode == ChunkKvMode::Rk2v4E8;
}

// Un-rotates (and rotates, being its own inverse) the 64-wide group this lane's eight dimensions
// belong to. Strides 1, 2 and 4 stay inside the lane's eight values; 8, 16 and 32 pair the eight lanes
// that share the group, which is what the width-8 shuffle gives. The order matches
// sparse64_rotate_groups in the dense kernel.
__device__ __forceinline__ void chunk_kv_rotate8(float value[8], std::int32_t lane) {
    for (std::int32_t stride = 1; stride < 8; stride <<= 1) {
        for (std::int32_t i = 0; i < 8; ++i) {
            if ((i & stride) == 0) {
                const float low      = value[i];
                const float high     = value[i | stride];
                value[i]             = __fadd_rn(low, high);
                value[i | stride]    = __fsub_rn(low, high);
            }
        }
    }
    for (std::int32_t lane_stride = 1; lane_stride <= 4; lane_stride <<= 1) {
        for (std::int32_t i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, value[i], lane_stride, 8);
            value[i]          = (lane & lane_stride) == 0 ? __fadd_rn(value[i], other)
                                                          : __fsub_rn(other, value[i]);
        }
    }
    for (std::int32_t i = 0; i < 8; ++i) { value[i] = __fmul_rn(value[i], 0x1p-3f); }
}

__device__ __forceinline__ float chunk_kv_code(ChunkKvMode mode, std::uint8_t code, __half scale) {
    if (mode == ChunkKvMode::Fp8) {
        __nv_fp8_e4m3 value;
        value.__x = code;
        return static_cast<float>(value) * __half2float(scale);
    }
    return static_cast<float>(static_cast<std::int8_t>(code)) * __half2float(scale);
}

template <int kGroup, ChunkKvMode kMode = ChunkKvMode::Bf16>
__global__ void __launch_bounds__(kChunkThreads) sparse_attention_chunk_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const std::int32_t* selection, const std::int32_t* positions, const void* cache_k,
    const void* cache_v, const void* cache_k_scale, const void* cache_v_scale,
    const std::int32_t* tables, std::int32_t table_stride,
    const std::int32_t* table_rows, std::int32_t row_stride, std::int32_t rows, std::int32_t tokens, std::int32_t heads,
    std::int32_t kv_heads, std::int32_t chunks, float scale, float* part_m, float* part_l,
    float* part_acc) {
    const auto* cache_k_bf16 = static_cast<const __nv_bfloat16*>(cache_k);
    const auto* cache_v_half = static_cast<const __half*>(cache_v);
    const auto* cache_k_code = static_cast<const std::uint8_t*>(cache_k);
    const auto* cache_v_code = static_cast<const std::uint8_t*>(cache_v);
    const auto* cache_k_scale_half = static_cast<const __half*>(cache_k_scale);
    const auto* cache_v_scale_half = static_cast<const __half*>(cache_v_scale);
    __shared__ float sq[kChunkMaxGroup][kChunkHeadDim]; // the group's queries, read once
    __shared__ float scores[kChunkMaxGroup][kChunkCells]; // scores, then probabilities
    __shared__ std::int64_t srow[kChunkCells];
    __shared__ std::int32_t spage[kChunkCells];
    __shared__ std::int32_t soff[kChunkCells];
    __shared__ float vrow[kChunkHeadDim];
    __shared__ std::int64_t sscale_k[kChunkCells];
    __shared__ std::int64_t sscale_v[kChunkCells];
    __shared__ bool schunk[kChunkCells];
    const std::int32_t t     = blockIdx.x;
    const std::int32_t kv    = blockIdx.y;
    const std::int32_t chunk = blockIdx.z;
    const std::int32_t tid   = threadIdx.x;
    const std::int32_t lane  = tid & 31;
    const std::int32_t warp  = tid >> 5;
    constexpr std::int32_t group = kGroup;
    const std::int32_t chunk_base = chunk * kChunkCells;
    const std::int32_t chunk_size = min(kChunkCells, rows - chunk_base);
    const std::int64_t slot =
        ((static_cast<std::int64_t>(t) * kv_heads + kv) * chunks + chunk) * kChunkMaxGroup;
    if (chunk_size <= 0) {
        if (tid < group) {
            part_m[slot + tid] = -CUDART_INF_F;
            part_l[slot + tid] = 0.0F;
        }
        return;
    }
    const std::int32_t first_head     = kv * group;
    const std::int32_t pos            = positions[t];
    const std::int32_t first_position = positions[0];
    const std::int32_t* block_table =
        tables + static_cast<std::int64_t>(table_rows[t * row_stride]) * table_stride;

    // The group's queries live in shared for the whole chunk: a cell's key row is loaded once and
    // multiplied against every head, so no head re-reads it.
    for (std::int32_t i = tid; i < group * kChunkHeadDim; i += kChunkThreads) {
        const std::int32_t h = i / kChunkHeadDim;
        const std::int32_t d = i % kChunkHeadDim;
        sq[h][d] = __bfloat162float(
            q[static_cast<std::int64_t>(kChunkHeadDim) *
                  (first_head + h + static_cast<std::int64_t>(heads) * t) +
              d]);
    }
    if (tid < chunk_size) {
        const std::int32_t index =
            selection[(chunk_base + tid) + static_cast<std::int64_t>(rows) * t];
        const bool usable    = index >= 0 && index <= pos;
        const bool in_chunk  = usable && index >= first_position &&
                              index < first_position + tokens;
        schunk[tid] = in_chunk;
        // A quantized cache already holds the chunk: the op appends before attending, so the codes
        // are the authoritative copy and `new_k`/`new_v` (bf16) are not consulted.
        srow[tid]   = !usable
                          ? -1
                          : (kMode != ChunkKvMode::Bf16 || !in_chunk)
                                ? sparse_cache_offset(block_table[index >> 6], kv, index & 63, 0,
                                                      kChunkHeadDim, kv_heads)
                                : static_cast<std::int64_t>(kChunkHeadDim) *
                                      (kv + static_cast<std::int64_t>(kv_heads) *
                                                (index - first_position));
        spage[tid] = usable ? block_table[index >> 6] : 0;
        soff[tid]  = usable ? (index & 63) : 0;
        if (kMode != ChunkKvMode::Bf16) {
            schunk[tid] = false;
            if (usable) {
                const std::int32_t page = block_table[index >> 6];
                const std::int32_t off  = index & 63;
                // One scale plane entry per row for fp8, four per row for int8's 64-wide groups.
                const std::int32_t plane =
                    kMode == ChunkKvMode::Fp8 ? 1 : (kChunkHeadDim / kChunkScaleGroup);
                sscale_k[tid] = sparse_cache_offset(page, kv, off, 0, plane, kv_heads);
                sscale_v[tid] = sscale_k[tid];
            } else {
                sscale_k[tid] = 0;
                sscale_v[tid] = 0;
            }
        }
    }
    __syncthreads();


    // One warp per cell: one 16-byte key load per lane serves every head of the group.
    for (std::int32_t c = warp; c < chunk_size; c += kChunkWarps) {
        if (srow[c] < 0) {
            if (lane < group) { scores[lane][c] = -CUDART_INF_F; }
            continue;
        }
        float k_local[8];
        if constexpr (kMode == ChunkKvMode::Bf16) {
            const __nv_bfloat16* k_row = schunk[c] ? new_k : cache_k_bf16;
            const uint4 packed = *reinterpret_cast<const uint4*>(k_row + srow[c] + lane * 8);
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
            for (std::int32_t j = 0; j < 4; ++j) {
                const float2 both  = __bfloat1622float2(pairs[j]);
                k_local[2 * j]     = both.x;
                k_local[2 * j + 1] = both.y;
            }
        } else {
            // Eight code bytes per lane cover the same eight dimensions the bf16 path reads.
            const std::uint64_t codes =
                *reinterpret_cast<const std::uint64_t*>(cache_k_code + srow[c] + lane * 8);
            // One row scale for fp8; one 64-wide group scale for int8.
            const std::int32_t scale_index =
                sscale_k[c] + (kMode == ChunkKvMode::Int8 ? (lane * 8) / kChunkScaleGroup : 0);
            const __half scale = cache_k_scale_half[scale_index];
            for (std::int32_t j = 0; j < 8; ++j) {
                k_local[j] = chunk_kv_code(
                    kMode, static_cast<std::uint8_t>((codes >> (8 * j)) & 0xFF), scale);
            }
        }
        if constexpr (chunk_kv_rotated(kMode)) {
            // The rotated storages keep one scale per 64-wide group, and this lane's eight dimensions
            // sit inside group `lane / 8`. The row is decoded here and then un-rotated in place.
            const __half group_scale = cache_k_scale_half[sscale_k[c] + (lane / 8)];
            if constexpr (kMode == ChunkKvMode::Rk8v4) {
                const std::int64_t base =
                    sparse_cache_offset(spage[c], kv, soff[c], lane * 8, kChunkHeadDim, kv_heads);
                for (std::int32_t j = 0; j < 8; ++j) {
                    k_local[j] = static_cast<float>(static_cast<std::int8_t>(cache_k_code[base + j])) *
                                 __half2float(group_scale);
                }
            } else if constexpr (kMode == ChunkKvMode::Rk2v4E8) {
                // rk2v4-e8 keys are one (root, log-radius/axis) byte pair per eight dimensions.
                const std::int64_t base =
                    sparse_cache_offset(spage[c], kv, soff[c], lane * 2, 64, kv_heads);
                std::int8_t decoded[8];
                e8_root_decode_8d_fast(static_cast<std::uint8_t>(cache_k_code[base]),
                                       static_cast<std::uint8_t>(cache_k_code[base + 1]), decoded);
                for (std::int32_t j = 0; j < 8; ++j) {
                    k_local[j] = static_cast<float>(decoded[j]) * __half2float(group_scale);
                }
            } else {
                // rk4v4 and rk4v4-e8 pack two signed 4-bit codes per byte.
                const std::int64_t base =
                    sparse_cache_offset(spage[c], kv, soff[c], lane * 4, 128, kv_heads);
                const float s = __half2float(group_scale);
                for (std::int32_t j = 0; j < 4; ++j) {
                    const std::uint8_t packed = cache_k_code[base + j];
                    k_local[2 * j]     = static_cast<float>(kv_cache_unpack_i4(packed, 0)) * s;
                    k_local[2 * j + 1] = static_cast<float>(kv_cache_unpack_i4(packed, 1)) * s;
                }
            }
            chunk_kv_rotate8(k_local, lane);
        }
        for (std::int32_t h = 0; h < group; ++h) {
            // Two 16-byte shared loads per head; scalar reads of a lane-strided row would bank
            // conflict eight ways.
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float partial = k_local[0] * qa.x + k_local[1] * qa.y + k_local[2] * qa.z +
                            k_local[3] * qa.w + k_local[4] * qb.x + k_local[5] * qb.y +
                            k_local[6] * qb.z + k_local[7] * qb.w;
            for (int delta = 16; delta > 0; delta >>= 1) {
                partial += __shfl_down_sync(0xffffffffu, partial, delta);
            }
            if (lane == 0) { scores[h][c] = partial * scale; }
        }
    }
    __syncthreads();

    // Chunk max and weights for each head: one warp per head, the cells split as lane and lane + 32.
    for (std::int32_t h = warp; h < group; h += kChunkWarps) {
        // A partial last chunk leaves the tail of the row uninitialised; it must not score.
        const float a = lane < chunk_size ? scores[h][lane] : -CUDART_INF_F;
        const float b = lane + 32 < chunk_size ? scores[h][lane + 32] : -CUDART_INF_F;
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
        if (lane < chunk_size) { scores[h][lane] = ea; }
        if (lane + 32 < chunk_size) { scores[h][lane + 32] = eb; }
    }
    __syncthreads();

    // Values: thread t owns dimension t, so one V read serves every head of the group.
    float acc[kChunkMaxGroup];
    for (std::int32_t h = 0; h < group; ++h) { acc[h] = 0.0F; }
    for (std::int32_t c = 0; c < chunk_size; ++c) {
        if (srow[c] < 0) { continue; }
        float v = 0.0F;
        if constexpr (kMode == ChunkKvMode::Bf16) {
            v = schunk[c] ? __bfloat162float(new_v[srow[c] + tid])
                          : __half2float(cache_v_half[srow[c] + tid]);
        } else if constexpr (chunk_kv_rotated(kMode)) {
            // V stays in the H64 domain: decode it, accumulate, and rotate the sum at the end.
            const __half s = cache_v_scale_half[sscale_v[c] + (tid / kChunkScaleGroup)];
            const std::int64_t base =
                sparse_cache_offset(spage[c], kv, soff[c], tid >> 1, 128, kv_heads);
            v = static_cast<float>(kv_cache_unpack_i4(cache_v_code[base], tid & 1)) *
                __half2float(s);
        } else {
            const std::int32_t scale_index =
                sscale_v[c] + (kMode == ChunkKvMode::Int8 ? tid / kChunkScaleGroup : 0);
            v = chunk_kv_code(kMode, cache_v_code[srow[c] + tid], cache_v_scale_half[scale_index]);
        }
        for (std::int32_t h = 0; h < group; ++h) { acc[h] = fmaf(scores[h][c], v, acc[h]); }
    }
    if constexpr (chunk_kv_rotated(kMode)) {
        // The values were accumulated in the H64 domain, so the sum takes the same in-group
        // transform once - the dense kernel does it on the total, and the merge is linear in it.
        const std::int32_t local = tid & (kChunkScaleGroup - 1);
        for (std::int32_t h = 0; h < group; ++h) {
            vrow[tid] = acc[h];
            __syncthreads();
            for (std::int32_t stride = 1; stride < kChunkScaleGroup; stride <<= 1) {
                const std::int32_t partner = (tid & ~(kChunkScaleGroup - 1)) | (local ^ stride);
                if ((local & stride) == 0) {
                    const float lo = vrow[tid];
                    const float hi = vrow[partner];
                    vrow[tid]      = __fadd_rn(lo, hi);
                    vrow[partner]  = __fsub_rn(lo, hi);
                }
                __syncthreads();
            }
            vrow[tid] = __fmul_rn(vrow[tid], 0x1p-3f);
            __syncthreads();
            part_acc[(static_cast<std::int64_t>(slot) + h) * kChunkHeadDim + tid] = vrow[tid];
            __syncthreads();
        }
    } else {
        for (std::int32_t h = 0; h < group; ++h) {
            part_acc[(slot + h) * kChunkHeadDim + tid] = acc[h];
        }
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


// m16n8k16 FP16 MMA with FP32 accumulation. K arrives as BF16 in this engine and every BF16 value is
// exactly representable in FP16 (8 mantissa bits against 10), so the conversion on load is lossless;
// q is split into an FP16 hi + lo pair so the product keeps ~22 bits, as Strata's prompt kernel does.
__device__ __forceinline__ void sparse_attention_mma16816(float* c, const uint32_t* a,
                                                          const uint32_t* b) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ uint32_t sparse_attention_pack_half2(float lo, float hi) {
    const __half2 pair = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&pair);
}

// One warp scores `cells` cells for `rows` queries with the tensor cores. `qh`/`ql` hold the query
// group as FP16 hi and lo parts, `rows`-major; K is gathered per lane for the 8 cells of the current
// group. `out_scores` is the same [row][row stride] layout the CUDA-core path writes.
template <int kGroup>
__device__ __forceinline__ void sparse_attention_score_mma(
    const __half* qh, const __half* ql, const __nv_bfloat16* new_k,
    const __nv_bfloat16* cache_k, const std::int64_t* srow, const std::uint8_t* schunk,
    std::int32_t rows, float* out_scores, std::int32_t lanes_shift) {
    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x) & 31;
    const std::int32_t gid  = lane >> 2;
    const std::int32_t tig  = lane & 3;
    for (std::int32_t c0 = 0; c0 < rows; c0 += 8) {
        float c_frag[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (std::int32_t k0 = 0; k0 < kChunkHeadDim; k0 += 16) {
            const uint32_t a_hi[4] = {
                *reinterpret_cast<const uint32_t*>(&qh[gid * kChunkHeadDim + k0 + 2 * tig]),
                *reinterpret_cast<const uint32_t*>(&qh[(gid + 8) * kChunkHeadDim + k0 + 2 * tig]),
                *reinterpret_cast<const uint32_t*>(&qh[gid * kChunkHeadDim + k0 + 2 * tig + 8]),
                *reinterpret_cast<const uint32_t*>(&qh[(gid + 8) * kChunkHeadDim + k0 + 2 * tig + 8])};
            const uint32_t a_lo[4] = {
                *reinterpret_cast<const uint32_t*>(&ql[gid * kChunkHeadDim + k0 + 2 * tig]),
                *reinterpret_cast<const uint32_t*>(&ql[(gid + 8) * kChunkHeadDim + k0 + 2 * tig]),
                *reinterpret_cast<const uint32_t*>(&ql[gid * kChunkHeadDim + k0 + 2 * tig + 8]),
                *reinterpret_cast<const uint32_t*>(&ql[(gid + 8) * kChunkHeadDim + k0 + 2 * tig + 8])};
            // B is [k][n]: lane's column is the cell c0 + gid, its k rows are 2*tig(+1) and 2*tig+8(+1).
            const std::int32_t cell = c0 + gid;
            float b_lo[4]           = {0.0F, 0.0F, 0.0F, 0.0F};
            if (cell < rows && srow[cell] >= 0) {
                const __nv_bfloat16* k_row = schunk[cell] != 0 ? new_k : cache_k;
                const std::int32_t d0      = k0 + 2 * tig;
                b_lo[0] = __bfloat162float(k_row[srow[cell] + d0]);
                b_lo[1] = __bfloat162float(k_row[srow[cell] + d0 + 1]);
                b_lo[2] = __bfloat162float(k_row[srow[cell] + d0 + 8]);
                b_lo[3] = __bfloat162float(k_row[srow[cell] + d0 + 9]);
            }
            const uint32_t b[2] = {sparse_attention_pack_half2(b_lo[0], b_lo[1]),
                                   sparse_attention_pack_half2(b_lo[2], b_lo[3])};
            sparse_attention_mma16816(c_frag, a_hi, b);
            sparse_attention_mma16816(c_frag, a_lo, b);
        }
        // C is 16x8: lane holds rows gid and gid+8 at cells 2*tig and 2*tig+1.
        const std::int32_t col0 = c0 + 2 * tig;
        if (gid < kGroup) {
            if (col0 < rows) { out_scores[gid * rows + col0] = c_frag[0]; }
            if (col0 + 1 < rows) { out_scores[gid * rows + col0 + 1] = c_frag[1]; }
        }
        if (gid + 8 < kGroup) {
            if (col0 < rows) { out_scores[(gid + 8) * rows + col0] = c_frag[2]; }
            if (col0 + 1 < rows) { out_scores[(gid + 8) * rows + col0 + 1] = c_frag[3]; }
        }
    }
    (void)lanes_shift;
}


// Single-pass prompt attention: one block per (query, KV head) walks the whole selection with no
// split-K scratch and no merge kernel. This is the structure Strata replaced their decode-shaped
// prompt kernel with (`qsa_prompt_attn.hpp`): the decode-shaped path paid for global partials and a
// second launch, and was limited by instruction issue on CUDA cores. Step one keeps the same
// CUDA-core arithmetic as `sparse_attention_chunk_kernel` so the result is comparable token for
// token; the tensor-core MMAs come next.
template <int kGroup, bool kMma>
__global__ void __launch_bounds__(kChunkThreads) sparse_attention_prompt_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ new_k,
    const __nv_bfloat16* __restrict__ new_v, const std::int32_t* __restrict__ selection,
    const std::int32_t* __restrict__ positions, const __nv_bfloat16* __restrict__ cache_k,
    const __half* __restrict__ cache_v, const std::int32_t* __restrict__ tables,
    std::int32_t table_stride, const std::int32_t* __restrict__ table_rows, std::int32_t row_stride, std::int32_t rows,
    std::int32_t tokens, std::int32_t heads, std::int32_t kv_heads, float scale,
    __nv_bfloat16* __restrict__ out) {
    extern __shared__ float smem[];
    constexpr std::int32_t group = kGroup;
    float* sq                    = smem;                              // group * 256
    float* scores                = sq + group * kChunkHeadDim;        // group * rows
    std::int64_t* srow           = reinterpret_cast<std::int64_t*>(scores + group * rows);
    std::uint8_t* schunk         = reinterpret_cast<std::uint8_t*>(srow + rows);
    __half* qh                   = reinterpret_cast<__half*>(schunk + ((rows + 15) & ~15));
    __half* ql                   = qh + 16 * kChunkHeadDim;

    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t kv   = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t tid  = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t lane = tid & 31;
    const std::int32_t warp = tid >> 5;
    const std::int32_t first_head     = kv * group;
    const std::int32_t pos            = positions[t];
    const std::int32_t first_position = positions[0];
    const std::int32_t* block_table =
        tables + static_cast<std::int64_t>(table_rows[t * row_stride]) * table_stride;

    for (std::int32_t i = tid; i < group * kChunkHeadDim; i += kChunkThreads) {
        const std::int32_t h = i / kChunkHeadDim;
        const std::int32_t d = i % kChunkHeadDim;
        sq[i] = __bfloat162float(
            q[static_cast<std::int64_t>(kChunkHeadDim) *
                  (first_head + h + static_cast<std::int64_t>(heads) * t) +
              d]);
    }
    for (std::int32_t c = tid; c < rows; c += kChunkThreads) {
        const std::int32_t index = selection[c + static_cast<std::int64_t>(rows) * t];
        const bool usable        = index >= 0 && index <= pos;
        const bool in_chunk      = usable && index >= first_position &&
                              index < first_position + tokens;
        schunk[c] = in_chunk ? 1 : 0;
        srow[c]   = !usable ? -1
                  : in_chunk
                      ? static_cast<std::int64_t>(kChunkHeadDim) *
                            (kv + static_cast<std::int64_t>(kv_heads) * (index - first_position))
                      : sparse_cache_offset(block_table[index >> 6], kv, index & 63, 0,
                                            kChunkHeadDim, kv_heads);
    }
    __syncthreads();

    if constexpr (kMma) {
        // q as an FP16 hi + lo pair, pre-scaled by a power of two so its largest value sits near 2^14:
        // the scaling is exact and it keeps the lo halves out of FP16's subnormal range.
        float qmax = 0.0F;
        for (std::int32_t i = tid; i < group * kChunkHeadDim; i += kChunkThreads) {
            qmax = fmaxf(qmax, fabsf(sq[i]));
        }
        for (int delta = 16; delta > 0; delta >>= 1) {
            qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, delta));
        }
        __shared__ float s_qmax[kChunkWarps];
        if (lane == 0) { s_qmax[warp] = qmax; }
        __syncthreads();
        qmax = s_qmax[0];
        for (std::int32_t w = 1; w < kChunkWarps; ++w) { qmax = fmaxf(qmax, s_qmax[w]); }
        int exponent = 0;
        if (qmax > 0.0F) { frexpf(qmax, &exponent); }
        const float up = ldexpf(1.0F, 14 - exponent);
        for (std::int32_t i = tid; i < 16 * kChunkHeadDim; i += kChunkThreads) {
            const std::int32_t h = i / kChunkHeadDim;
            const float x = h < group ? sq[i] * up : 0.0F;
            const __half hi = __float2half_rn(x);
            qh[i]          = hi;
            ql[i]          = __float2half_rn(x - __half2float(hi));
        }
        __syncthreads();
        for (std::int32_t c0 = warp * 8; c0 < rows; c0 += kChunkWarps * 8) {
            float c_frag[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            for (std::int32_t k0 = 0; k0 < kChunkHeadDim; k0 += 16) {
                const uint32_t a_hi[4] = {
                    *reinterpret_cast<const uint32_t*>(&qh[(lane >> 2) * kChunkHeadDim + k0 +
                                                           2 * (lane & 3)]),
                    *reinterpret_cast<const uint32_t*>(&qh[((lane >> 2) + 8) * kChunkHeadDim + k0 +
                                                           2 * (lane & 3)]),
                    *reinterpret_cast<const uint32_t*>(&qh[(lane >> 2) * kChunkHeadDim + k0 +
                                                           2 * (lane & 3) + 8]),
                    *reinterpret_cast<const uint32_t*>(&qh[((lane >> 2) + 8) * kChunkHeadDim + k0 +
                                                           2 * (lane & 3) + 8])};
                const uint32_t a_lo[4] = {
                    *reinterpret_cast<const uint32_t*>(&ql[(lane >> 2) * kChunkHeadDim + k0 +
                                                           2 * (lane & 3)]),
                    *reinterpret_cast<const uint32_t*>(&ql[((lane >> 2) + 8) * kChunkHeadDim + k0 +
                                                           2 * (lane & 3)]),
                    *reinterpret_cast<const uint32_t*>(&ql[(lane >> 2) * kChunkHeadDim + k0 +
                                                           2 * (lane & 3) + 8]),
                    *reinterpret_cast<const uint32_t*>(&ql[((lane >> 2) + 8) * kChunkHeadDim + k0 +
                                                           2 * (lane & 3) + 8])};
                const std::int32_t cell = c0 + (lane >> 2);
                float kb[4]             = {0.0F, 0.0F, 0.0F, 0.0F};
                if (cell < rows && srow[cell] >= 0) {
                    const __nv_bfloat16* k_row = schunk[cell] != 0 ? new_k : cache_k;
                    const std::int32_t d0      = k0 + 2 * (lane & 3);
                    kb[0] = __bfloat162float(k_row[srow[cell] + d0]);
                    kb[1] = __bfloat162float(k_row[srow[cell] + d0 + 1]);
                    kb[2] = __bfloat162float(k_row[srow[cell] + d0 + 8]);
                    kb[3] = __bfloat162float(k_row[srow[cell] + d0 + 9]);
                }
                const uint32_t b[2] = {sparse_attention_pack_half2(kb[0], kb[1]),
                                       sparse_attention_pack_half2(kb[2], kb[3])};
                sparse_attention_mma16816(c_frag, a_hi, b);
                sparse_attention_mma16816(c_frag, a_lo, b);
            }
            const std::int32_t gid  = lane >> 2;
            const std::int32_t col0 = c0 + 2 * (lane & 3);
            const float down        = ldexpf(1.0F, exponent - 14) * scale;
            if (gid < group) {
                if (col0 < rows) { scores[gid * rows + col0] = c_frag[0] * down; }
                if (col0 + 1 < rows) { scores[gid * rows + col0 + 1] = c_frag[1] * down; }
            }
            if (gid + 8 < group) {
                if (col0 < rows) { scores[(gid + 8) * rows + col0] = c_frag[2] * down; }
                if (col0 + 1 < rows) { scores[(gid + 8) * rows + col0 + 1] = c_frag[3] * down; }
            }
        }
        for (std::int32_t c = tid; c < rows; c += kChunkThreads) {
            if (srow[c] < 0) {
                for (std::int32_t h = 0; h < group; ++h) { scores[h * rows + c] = -CUDART_INF_F; }
            }
        }
    } else {
    for (std::int32_t c = warp; c < rows; c += kChunkWarps) {
        if (srow[c] < 0) {
            if (lane < group) { scores[lane * rows + c] = -CUDART_INF_F; }
            continue;
        }
        const __nv_bfloat16* k_row = schunk[c] != 0 ? new_k : cache_k;
        const uint4 packed = *reinterpret_cast<const uint4*>(k_row + srow[c] + lane * 8);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
        float k_local[8];
        for (std::int32_t j = 0; j < 4; ++j) {
            const float2 both  = __bfloat1622float2(pairs[j]);
            k_local[2 * j]     = both.x;
            k_local[2 * j + 1] = both.y;
        }
        for (std::int32_t h = 0; h < group; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h * kChunkHeadDim + lane * 8]);
            const float4 qb =
                *reinterpret_cast<const float4*>(&sq[h * kChunkHeadDim + lane * 8 + 4]);
            float partial = k_local[0] * qa.x + k_local[1] * qa.y + k_local[2] * qa.z +
                            k_local[3] * qa.w + k_local[4] * qb.x + k_local[5] * qb.y +
                            k_local[6] * qb.z + k_local[7] * qb.w;
            for (int delta = 16; delta > 0; delta >>= 1) {
                partial += __shfl_down_sync(0xffffffffu, partial, delta);
            }
            if (lane == 0) { scores[h * rows + c] = partial * scale; }
        }
    }
    }
    __syncthreads();

    // Softmax over the whole selection: no chunk boundaries, so no log-sum-exp merge afterwards.
    for (std::int32_t h = warp; h < group; h += kChunkWarps) {
        float* row_scores = scores + h * rows;
        float maximum     = -CUDART_INF_F;
        for (std::int32_t c = lane; c < rows; c += 32) { maximum = fmaxf(maximum, row_scores[c]); }
        for (int delta = 16; delta > 0; delta >>= 1) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
        }
        float sum = 0.0F;
        for (std::int32_t c = lane; c < rows; c += 32) {
            const float s = row_scores[c];
            const float e = s == -CUDART_INF_F ? 0.0F : __expf(s - maximum);
            row_scores[c] = e;
            sum += e;
        }
        for (int delta = 16; delta > 0; delta >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, delta);
        }
        const float inverse = sum > 0.0F ? 1.0F / sum : 0.0F;
        for (std::int32_t c = lane; c < rows; c += 32) { row_scores[c] *= inverse; }
    }
    __syncthreads();

    // Values: thread tid owns dimension tid, so one V read serves every head of the group.
    float acc[kGroup];
    for (std::int32_t h = 0; h < group; ++h) { acc[h] = 0.0F; }
    for (std::int32_t c = 0; c < rows; ++c) {
        if (srow[c] < 0) { continue; }
        const float v = schunk[c] != 0 ? __bfloat162float(new_v[srow[c] + tid])
                                       : __half2float(cache_v[srow[c] + tid]);
        for (std::int32_t h = 0; h < group; ++h) {
            acc[h] = fmaf(scores[h * rows + c], v, acc[h]);
        }
    }
    for (std::int32_t h = 0; h < group; ++h) {
        out[static_cast<std::int64_t>(kChunkHeadDim) *
                (first_head + h + static_cast<std::int64_t>(heads) * t) +
            tid] = __float2bfloat16(acc[h]);
    }
}


} // namespace ninfer::ops::detail
