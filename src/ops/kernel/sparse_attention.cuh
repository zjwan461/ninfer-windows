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

} // namespace ninfer::ops::detail