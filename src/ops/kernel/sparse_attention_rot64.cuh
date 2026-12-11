#pragma once

// Rotated 64-group sparse gather for the fork-local rk8v4 and rk4v4 storages. Both store K with
// an in-group normalized H64 (rk8v4 keeps int8 codes, rk4v4 packs two signed 4-bit codes per
// byte) and V as packed signed 4-bit codes, all under the same H64. Unlike fp8 (which rotates Q
// once because the H256 is applied to the whole row), the H64 here acts within each 64-group, so
// a rotated row is decoded into shared memory and un-rotated group by group before the dot
// product. rk4v4-e8 stores the same packed signed 4-bit code pairs (the E8 lattice only shapes the
// encoder), so it shares the rk4v4 decode; rk2v4-e8 stores 2-byte E8-root codes (root, log-radius
// and axis) per 8 dimensions and decodes them with the E8 root table before the same un-rotation.

#include "ops/kernel/e8_root_codec.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

__device__ __forceinline__ std::int64_t sparse64_plane_offset(std::int32_t page,
                                                              std::int32_t kv_head,
                                                              std::int32_t page_offset,
                                                              std::int32_t d, std::int32_t width,
                                                              std::int32_t kv_heads) {
    return static_cast<std::int64_t>(width) * 64 * (kv_head + kv_heads * page) +
           static_cast<std::int64_t>(width) * page_offset + d;
}

// In-group normalized H64 (self-inverse): six butterflies inside each 64-element group, scaled by
// 2^-3, matching kv_cache_hadamard64.
__device__ __forceinline__ void sparse64_rotate_groups(float* vector, std::int32_t tid) {
    for (std::int32_t stride = 1; stride < 64; stride <<= 1) {
        if ((tid & stride) == 0) {
            const float low  = vector[tid];
            const float high = vector[tid | stride];
            vector[tid]      = __fadd_rn(low, high);
            vector[tid | stride] = __fsub_rn(low, high);
        }
        __syncthreads();
    }
    vector[tid] = __fmul_rn(vector[tid], 0x1p-3f);
    __syncthreads();
}

template <bool KInt8, bool KE8Root = false>
__global__ void sparse_attention_rot64_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const std::int32_t* selection, const std::int32_t* positions, const std::uint8_t* cache_k,
    const std::uint8_t* cache_v, const __half* cache_k_scale, const __half* cache_v_scale,
    const std::int32_t* tables, std::int32_t table_stride, const std::int32_t* table_rows, std::int32_t row_stride,
    std::int32_t rows, std::int32_t tokens, std::int32_t heads, std::int32_t kv_heads,
    std::int32_t width, float scale, __nv_bfloat16* out) {
    __shared__ float reduction[256];
    __shared__ float row[256];
    const std::int32_t t     = blockIdx.x;
    const std::int32_t h     = blockIdx.y;
    const std::int32_t tid   = threadIdx.x;
    const std::int32_t group = heads / kv_heads;
    const std::int32_t kv    = h / group;
    const std::int32_t pos   = positions[t];
    const std::int32_t first = positions[0];
    const std::int32_t* block_table =
        tables + static_cast<std::int64_t>(table_rows[t * row_stride]) * table_stride;
    const std::int64_t q_base =
        static_cast<std::int64_t>(width) * (h + static_cast<std::int64_t>(heads) * t);
    const float q_value = tid < width ? __bfloat162float(q[q_base + tid]) : 0.0F;

    const auto in_chunk = [&](std::int32_t index) {
        return index >= first && index < first + tokens;
    };
    const auto* k_scale = cache_k_scale;
    const auto* v_scale = cache_v_scale;

    // Decodes the cached row `index` into `row` and un-rotates it, once per (row, head, query).
    const auto load_cached_row = [&](std::int32_t index, bool key) {
        const std::int32_t page = block_table[index >> 6];
        const std::int32_t off  = index & 63;
        const std::int32_t g    = tid >> 6;
        const auto* codes       = key ? cache_k : cache_v;
        const float s = __half2float(key ? k_scale[sparse64_plane_offset(page, kv, off, g, 4, kv_heads)]
                                         : v_scale[sparse64_plane_offset(page, kv, off, g, 4, kv_heads)]);
        if (tid < width) {
            if (key && KE8Root) {
                // rk2v4-e8 keys: one (root, log-radius/axis) byte pair per 8 dimensions.
                const auto* pair = codes + sparse64_plane_offset(page, kv, off, (tid >> 3) * 2, 64, kv_heads);
                std::int8_t decoded[8];
                e8_root_decode_8d_fast(static_cast<std::uint8_t>(pair[0]),
                                       static_cast<std::uint8_t>(pair[1]), decoded);
                row[tid] = static_cast<float>(decoded[tid & 7]) * s;
            } else if (key && KInt8) {
                row[tid] = static_cast<float>(static_cast<std::int8_t>(
                               codes[sparse64_plane_offset(page, kv, off, tid, 256, kv_heads)])) *
                           s;
            } else {
                const std::uint8_t packed =
                    codes[sparse64_plane_offset(page, kv, off, tid >> 1, 128, kv_heads)];
                row[tid] = static_cast<float>(kv_cache_unpack_i4(packed, tid & 1)) * s;
            }
        } else {
            row[tid] = 0.0F;
        }
        __syncthreads();
        // K is un-rotated for the dot product with a natural Q; V stays in the H64 domain while
        // it is accumulated and the output is rotated once at the end.
        if (key) { sparse64_rotate_groups(row, tid); }
        else { __syncthreads(); }
    };

    float maximum = -CUDART_INF_F;
    for (std::int32_t r = 0; r < rows; ++r) {
        const std::int32_t index = selection[r + static_cast<std::int64_t>(rows) * t];
        if (index < 0 || index > pos) { continue; }
        if (in_chunk(index)) {
            const std::int64_t offset =
                static_cast<std::int64_t>(width) *
                (kv + static_cast<std::int64_t>(kv_heads) * (index - first));
            reduction[tid] = tid < width ? q_value * __bfloat162float(new_k[offset + tid]) : 0.0F;
        } else {
            load_cached_row(index, /*key*/ true);
            reduction[tid] = tid < width ? q_value * row[tid] : 0.0F;
        }
        __syncthreads();
        for (std::int32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) { reduction[tid] += reduction[tid + s]; }
            __syncthreads();
        }
        maximum = reduction[0] * scale > maximum ? reduction[0] * scale : maximum;
    }
    if (maximum == -CUDART_INF_F) {
        if (tid < width) { out[q_base + tid] = __float2bfloat16(0.0F); }
        return;
    }

    float total       = 0.0F;
    float accumulated = 0.0F;
    for (std::int32_t r = 0; r < rows; ++r) {
        const std::int32_t index = selection[r + static_cast<std::int64_t>(rows) * t];
        if (index < 0 || index > pos) { continue; }
        if (in_chunk(index)) {
            const std::int64_t offset =
                static_cast<std::int64_t>(width) *
                (kv + static_cast<std::int64_t>(kv_heads) * (index - first));
            reduction[tid] =
                tid < width ? q_value * __bfloat162float(new_k[offset + tid]) : 0.0F;
        } else {
            load_cached_row(index, /*key*/ true);
            reduction[tid] = tid < width ? q_value * row[tid] : 0.0F;
        }
        __syncthreads();
        for (std::int32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) { reduction[tid] += reduction[tid + s]; }
            __syncthreads();
        }
        const float weight = __expf(reduction[0] * scale - maximum);
        total += weight;
        float v = 0.0F;
        if (tid < width) {
            if (in_chunk(index)) {
                const std::int64_t offset =
                    static_cast<std::int64_t>(width) *
                    (kv + static_cast<std::int64_t>(kv_heads) * (index - first));
                row[tid] = __bfloat162float(new_v[offset + tid]);
                __syncthreads();
                sparse64_rotate_groups(row, tid);
                v = row[tid];
            } else {
                load_cached_row(index, /*key*/ false);
                v = row[tid];
            }
        }
        accumulated += weight * v;
        __syncthreads();
    }
    if (tid < width) {
        row[tid] = total > 0.0F ? accumulated / total : 0.0F;
    } else {
        row[tid] = 0.0F;
    }
    __syncthreads();
    sparse64_rotate_groups(row, tid);
    if (tid < width) { out[q_base + tid] = __float2bfloat16(row[tid]); }
}

} // namespace ninfer::ops::detail