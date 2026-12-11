#pragma once

// Storage-aware cached-row decode for the QSA sparse attention gather. The bf16 kernel lives in
// sparse_attention.cuh; this header adds the row-scaled fp8, group-scaled int8, NVFP4 and k8v4
// formats. Plane geometry follows paged_kv_storage_layout(): codes and scales are page-major with
// the leading extents below. Every rotated format stores H256(K) and/or H256(V) and rotates Q once
// per (query, head); a rotated V is un-rotated on the accumulated output.
//
// nvfp4 and k8v4 are implemented from the dense-path codecs (nvfp4_group16_codec.cuh) but are not
// yet validated on this sm_89 machine; they are expected to be qualified on an sm_120a card.

#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

enum class SparseKvMode : int { Fp8 = 0, Int8 = 1, Nvfp4 = 2, K8v4 = 3 };

__device__ __forceinline__ std::int64_t sparse_plane_offset(std::int32_t page, std::int32_t kv_head,
                                                             std::int32_t page_offset,
                                                             std::int32_t d, std::int32_t width,
                                                             std::int32_t kv_heads) {
    return static_cast<std::int64_t>(width) * 64 * (kv_head + kv_heads * page) +
           static_cast<std::int64_t>(width) * page_offset + d;
}

__device__ __forceinline__ float sparse_fp8_code_value(std::uint8_t code, __half scale) {
    __nv_fp8_e4m3 value;
    value.__x = code;
    return static_cast<float>(value) * __half2float(scale);
}

__device__ __forceinline__ float sparse_int8_code_value(std::int8_t code, __half scale) {
    return static_cast<float>(code) * __half2float(scale);
}

__device__ __forceinline__ float sparse_nvfp4_code_value(std::uint8_t packed, bool high_nibble,
                                                         std::uint8_t scale_byte) {
    const float2 pair = decode_nvfp4_e2m1x2(packed);
    return (high_nibble ? pair.y : pair.x) * decode_nvfp4_e4m3(scale_byte);
}

template <SparseKvMode Mode>
__device__ __forceinline__ bool sparse_rotates_v() {
    return Mode == SparseKvMode::Nvfp4 || Mode == SparseKvMode::K8v4;
}

template <SparseKvMode Mode>
__device__ __forceinline__ bool sparse_rotates_q() {
    return Mode != SparseKvMode::Int8;
}

// One block per (query, head). D <= 256 and blockDim.x == 256.
template <SparseKvMode Mode>
__global__ void sparse_attention_quant_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const std::int32_t* selection, const std::int32_t* positions, const std::uint8_t* cache_k,
    const std::uint8_t* cache_v, const std::uint8_t* cache_k_scale,
    const std::uint8_t* cache_v_scale, const std::int32_t* tables, std::int32_t table_stride,
    const std::int32_t* table_rows, std::int32_t row_stride, std::int32_t rows, std::int32_t tokens, std::int32_t heads,
    std::int32_t kv_heads, std::int32_t width, float scale, __nv_bfloat16* out) {
    __shared__ float reduction[256];
    __shared__ float qrow[256];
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

    // The H256 normalization is 2^-4; the transform is its own inverse.
    const auto rotate = [&](float* vector) {
        for (std::int32_t stride = 1; stride < 256; stride <<= 1) {
            if ((tid & stride) == 0) {
                const float low    = vector[tid];
                const float high   = vector[tid | stride];
                vector[tid]        = __fadd_rn(low, high);
                vector[tid | stride] = __fsub_rn(low, high);
            }
            __syncthreads();
        }
        vector[tid] = __fmul_rn(vector[tid], 0x1p-4f);
        __syncthreads();
    };

    qrow[tid] = tid < width ? __bfloat162float(q[q_base + tid]) : 0.0F;
    __syncthreads();
    if (sparse_rotates_q<Mode>()) { rotate(qrow); }
    const float q_value = qrow[tid];


    const auto cached_dot = [&](std::int32_t index) -> float {
        if (tid >= width) { return 0.0F; }
        const std::int32_t page = block_table[index >> 6];
        const std::int32_t off  = index & 63;
        float k_native          = 0.0F;
        float k_scale           = 1.0F;
        if constexpr (Mode == SparseKvMode::Fp8 || Mode == SparseKvMode::K8v4) {
            k_native = [&] {
                __nv_fp8_e4m3 value;
                value.__x = cache_k[sparse_plane_offset(page, kv, off, tid, width, kv_heads)];
                return static_cast<float>(value);
            }();
            k_scale = __half2float(reinterpret_cast<const __half*>(
                cache_k_scale)[sparse_plane_offset(page, kv, off, 0, 1, kv_heads)]);
        } else if constexpr (Mode == SparseKvMode::Int8) {
            k_native = static_cast<float>(static_cast<std::int8_t>(
                cache_k[sparse_plane_offset(page, kv, off, tid, width, kv_heads)]));
            k_scale = __half2float(reinterpret_cast<const __half*>(
                cache_k_scale)[sparse_plane_offset(page, kv, off, tid >> 6, 4, kv_heads)]);
        } else {
            const std::uint8_t packed =
                cache_k[sparse_plane_offset(page, kv, off, tid >> 1, 128, kv_heads)];
            const std::uint8_t nibble_scale = cache_k_scale
                [sparse_plane_offset(page, kv, off, tid >> 4, 16, kv_heads)];
            return q_value *
                   sparse_nvfp4_code_value(packed, (tid & 1) != 0, nibble_scale);
        }
        return q_value * k_native * k_scale;
    };
    // Cached V read. Every selected row at or below the query is already in the paged cache (the
    // op appends the chunk before attending), so the authoritative quantized copy is used instead
    // of the caller's transient `new_v` buffer.
    const auto cached_v = [&](std::int32_t index) -> float {
        if (tid >= width) { return 0.0F; }
        const std::int32_t page = block_table[index >> 6];
        const std::int32_t off  = index & 63;
        if constexpr (Mode == SparseKvMode::Fp8) {
            __nv_fp8_e4m3 value;
            value.__x = cache_v[sparse_plane_offset(page, kv, off, tid, width, kv_heads)];
            return static_cast<float>(value) *
                   __half2float(reinterpret_cast<const __half*>(
                       cache_v_scale)[sparse_plane_offset(page, kv, off, 0, 1, kv_heads)]);
        } else if constexpr (Mode == SparseKvMode::Int8) {
            return static_cast<float>(static_cast<std::int8_t>(
                       cache_v[sparse_plane_offset(page, kv, off, tid, width, kv_heads)])) *
                   __half2float(reinterpret_cast<const __half*>(
                       cache_v_scale)[sparse_plane_offset(page, kv, off, tid >> 6, 4, kv_heads)]);
        } else {
            const std::uint8_t packed =
                cache_v[sparse_plane_offset(page, kv, off, tid >> 1, 128, kv_heads)];
            const std::uint8_t nibble_scale =
                cache_v_scale[sparse_plane_offset(page, kv, off, tid >> 4, 16, kv_heads)];
            return sparse_nvfp4_code_value(packed, (tid & 1) != 0, nibble_scale);
        }
    };

    float maximum = -CUDART_INF_F;
    for (std::int32_t r = 0; r < rows; ++r) {
        const std::int32_t index = selection[r + static_cast<std::int64_t>(rows) * t];
        if (index < 0 || index > pos) { continue; }
        reduction[tid] = cached_dot(index);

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
        reduction[tid] = cached_dot(index);

        __syncthreads();
        for (std::int32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) { reduction[tid] += reduction[tid + s]; }
            __syncthreads();
        }
        const float weight = __expf(reduction[0] * scale - maximum);
        total += weight;
        const float v = cached_v(index);

        accumulated += weight * v;
        __syncthreads();
    }
    if (tid < width) {
        qrow[tid] = total > 0.0F ? accumulated / total : 0.0F;
    } else {
        qrow[tid] = 0.0F;
    }
    __syncthreads();
    if (sparse_rotates_v<Mode>()) { rotate(qrow); }
    if (tid < width) { out[q_base + tid] = __float2bfloat16(qrow[tid]); }
}

// One block per (query, head, row split). Above 2048 positions the selection holds thousands of
// rows, and one block per head leaves almost every SM idle: each split runs the same online
// softmax over its own row range and the merge recombines the partials. Numerics match the
// single-block kernel up to the softmax reassociation of the partial sums.
template <SparseKvMode Mode>
__global__ void __launch_bounds__(256) sparse_attention_quant_split_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* new_k, const __nv_bfloat16* new_v,
    const std::int32_t* selection, const std::int32_t* positions, const std::uint8_t* cache_k,
    const std::uint8_t* cache_v, const std::uint8_t* cache_k_scale,
    const std::uint8_t* cache_v_scale, const std::int32_t* tables, std::int32_t table_stride,
    const std::int32_t* table_rows, std::int32_t row_stride, std::int32_t rows, std::int32_t tokens, std::int32_t heads,
    std::int32_t kv_heads, std::int32_t width, std::int32_t splits, float scale, float* part_m,
    float* part_l, float* part_acc) {
    __shared__ float reduction[256];
    __shared__ float qrow[256];
    const std::int32_t t     = blockIdx.x;
    const std::int32_t h     = blockIdx.y;
    const std::int32_t split = blockIdx.z;
    const std::int32_t tid   = threadIdx.x;
    const std::int32_t group = heads / kv_heads;
    const std::int32_t kv    = h / group;
    const std::int32_t pos   = positions[t];
    const std::int32_t first = positions[0];
    const std::int32_t* block_table =
        tables + static_cast<std::int64_t>(table_rows[t * row_stride]) * table_stride;
    const std::int64_t q_base =
        static_cast<std::int64_t>(width) * (h + static_cast<std::int64_t>(heads) * t);
    // Even split: the first `rows % splits` splits take one extra row.
    const std::int32_t base_rows = rows / splits;
    const std::int32_t extra     = split < rows % splits ? 1 : 0;
    const std::int32_t begin = split * base_rows + (split < rows % splits ? split : rows % splits);
    const std::int32_t end   = begin + base_rows + extra;
    const std::int64_t slot  = (static_cast<std::int64_t>(t) * heads + h) * splits + split;

    const auto rotate = [&](float* vector) {
        for (std::int32_t stride = 1; stride < 256; stride <<= 1) {
            if ((tid & stride) == 0) {
                const float low      = vector[tid];
                const float high     = vector[tid | stride];
                vector[tid]          = __fadd_rn(low, high);
                vector[tid | stride] = __fsub_rn(low, high);
            }
            __syncthreads();
        }
        vector[tid] = __fmul_rn(vector[tid], 0x1p-4f);
        __syncthreads();
    };

    qrow[tid] = tid < width ? __bfloat162float(q[q_base + tid]) : 0.0F;
    __syncthreads();
    if (sparse_rotates_q<Mode>()) { rotate(qrow); }
    const float q_value = qrow[tid];

    const auto cached_dot = [&](std::int32_t index) -> float {
        if (tid >= width) { return 0.0F; }
        const std::int32_t page = block_table[index >> 6];
        const std::int32_t off  = index & 63;
        float k_native          = 0.0F;
        float k_scale           = 1.0F;
        if constexpr (Mode == SparseKvMode::Fp8) {
            __nv_fp8_e4m3 value;
            value.__x = cache_k[sparse_plane_offset(page, kv, off, tid, width, kv_heads)];
            k_native  = static_cast<float>(value);
            k_scale   = __half2float(reinterpret_cast<const __half*>(
                cache_k_scale)[sparse_plane_offset(page, kv, off, 0, 1, kv_heads)]);
        } else if constexpr (Mode == SparseKvMode::Int8) {
            k_native = static_cast<float>(static_cast<std::int8_t>(
                cache_k[sparse_plane_offset(page, kv, off, tid, width, kv_heads)]));
            k_scale  = __half2float(reinterpret_cast<const __half*>(
                cache_k_scale)[sparse_plane_offset(page, kv, off, tid >> 6, 4, kv_heads)]);
        } else {
            const std::uint8_t packed =
                cache_k[sparse_plane_offset(page, kv, off, tid >> 1, 128, kv_heads)];
            const std::uint8_t nibble_scale =
                cache_k_scale[sparse_plane_offset(page, kv, off, tid >> 4, 16, kv_heads)];
            return q_value * sparse_nvfp4_code_value(packed, (tid & 1) != 0, nibble_scale);
        }
        return q_value * k_native * k_scale;
    };
    // Cached V read. Every selected row at or below the query is already in the paged cache (the
    // op appends the chunk before attending), so the authoritative quantized copy is used instead
    // of the caller's transient `new_v` buffer.
    const auto cached_v = [&](std::int32_t index) -> float {
        if (tid >= width) { return 0.0F; }
        const std::int32_t page = block_table[index >> 6];
        const std::int32_t off  = index & 63;
        if constexpr (Mode == SparseKvMode::Fp8) {
            __nv_fp8_e4m3 value;
            value.__x = cache_v[sparse_plane_offset(page, kv, off, tid, width, kv_heads)];
            return static_cast<float>(value) *
                   __half2float(reinterpret_cast<const __half*>(
                       cache_v_scale)[sparse_plane_offset(page, kv, off, 0, 1, kv_heads)]);
        } else if constexpr (Mode == SparseKvMode::Int8) {
            return static_cast<float>(static_cast<std::int8_t>(
                       cache_v[sparse_plane_offset(page, kv, off, tid, width, kv_heads)])) *
                   __half2float(reinterpret_cast<const __half*>(
                       cache_v_scale)[sparse_plane_offset(page, kv, off, tid >> 6, 4, kv_heads)]);
        } else {
            const std::uint8_t packed =
                cache_v[sparse_plane_offset(page, kv, off, tid >> 1, 128, kv_heads)];
            const std::uint8_t nibble_scale =
                cache_v_scale[sparse_plane_offset(page, kv, off, tid >> 4, 16, kv_heads)];
            return sparse_nvfp4_code_value(packed, (tid & 1) != 0, nibble_scale);
        }
    };

    float maximum = -CUDART_INF_F;
    for (std::int32_t r = begin; r < end; ++r) {
        const std::int32_t index = selection[r + static_cast<std::int64_t>(rows) * t];
        if (index < 0 || index > pos) { continue; }
        reduction[tid] = cached_dot(index);
        __syncthreads();
        for (std::int32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) { reduction[tid] += reduction[tid + s]; }
            __syncthreads();
        }
        maximum = reduction[0] * scale > maximum ? reduction[0] * scale : maximum;
    }
    if (maximum == -CUDART_INF_F) {
        part_m[slot] = -CUDART_INF_F;
        part_l[slot] = 0.0F;
        if (tid < width) { part_acc[slot * width + tid] = 0.0F; }
        return;
    }

    float total       = 0.0F;
    float accumulated = 0.0F;
    for (std::int32_t r = begin; r < end; ++r) {
        const std::int32_t index = selection[r + static_cast<std::int64_t>(rows) * t];
        if (index < 0 || index > pos) { continue; }
        reduction[tid] = cached_dot(index);
        __syncthreads();
        for (std::int32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) { reduction[tid] += reduction[tid + s]; }
            __syncthreads();
        }
        const float weight = __expf(reduction[0] * scale - maximum);
        total += weight;
        float v = 0.0F;
        if (tid < width) {
            const std::int32_t page = block_table[index >> 6];
            const std::int32_t off  = index & 63;
            if constexpr (Mode == SparseKvMode::Fp8) {
                __nv_fp8_e4m3 value;
                value.__x = cache_v[sparse_plane_offset(page, kv, off, tid, width, kv_heads)];
                v         = static_cast<float>(value) *
                    __half2float(reinterpret_cast<const __half*>(
                        cache_v_scale)[sparse_plane_offset(page, kv, off, 0, 1, kv_heads)]);
            } else if constexpr (Mode == SparseKvMode::Int8) {
                v = static_cast<float>(static_cast<std::int8_t>(
                        cache_v[sparse_plane_offset(page, kv, off, tid, width, kv_heads)])) *
                    __half2float(reinterpret_cast<const __half*>(
                        cache_v_scale)[sparse_plane_offset(page, kv, off, tid >> 6, 4, kv_heads)]);
            } else {
                const std::uint8_t packed =
                    cache_v[sparse_plane_offset(page, kv, off, tid >> 1, 128, kv_heads)];
                const std::uint8_t nibble_scale =
                    cache_v_scale[sparse_plane_offset(page, kv, off, tid >> 4, 16, kv_heads)];
                v = sparse_nvfp4_code_value(packed, (tid & 1) != 0, nibble_scale);
            }
        }
        accumulated += weight * v;
        __syncthreads();
    }
    part_m[slot] = maximum;
    part_l[slot] = total;
    if (tid < width) {
        float value = total > 0.0F ? accumulated / total : 0.0F;
        part_acc[slot * width + tid] = value;
    }
}

__global__ void __launch_bounds__(256) sparse_attention_quant_merge_kernel(
    const float* part_m, const float* part_l, const float* part_acc, std::int32_t heads,
    std::int32_t splits, std::int32_t tokens, std::int32_t width, __nv_bfloat16* out) {
    const std::int32_t t   = blockIdx.x;
    const std::int32_t h   = blockIdx.y;
    const std::int32_t tid = threadIdx.x;
    const std::int64_t slot_base = (static_cast<std::int64_t>(t) * heads + h) * splits;
    float maximum = -CUDART_INF_F;
    for (std::int32_t s = 0; s < splits; ++s) {
        const float m = part_m[slot_base + s];
        maximum       = m > maximum ? m : maximum;
    }
    float total = 0.0F;
    float acc   = 0.0F;
    for (std::int32_t s = 0; s < splits; ++s) {
        const float m = part_m[slot_base + s];
        const float l = part_l[slot_base + s];
        if (l <= 0.0F || m == -CUDART_INF_F) { continue; }
        const float factor = __expf(m - maximum);
        total += l * factor;
        if (tid < width) { acc += part_acc[(slot_base + s) * width + tid] * factor; }
    }
    if (tid < width) {
        const std::int64_t q_base =
            static_cast<std::int64_t>(width) * (h + static_cast<std::int64_t>(heads) * t);
        out[q_base + tid] = __float2bfloat16(total > 0.0F ? acc / total : 0.0F);
    }
}



// Int8 decode over the selected cells, chunked like the bf16 kernel in sparse_attention.cuh: one block
// per (chunk of cells, KV head) serves every query head of the group from one read of the chunk, and
// the shared merge kernel rescales the partials. Every cell is read from the appended paged cache, so
// the chunk sees exactly what a dense pass would have stored (the simple kernel read in-chunk rows
// from the raw operands; that difference is why this path is not bit-identical to it).
constexpr int kQuantChunkCells   = 64;
constexpr int kQuantChunkThreads = 256;
constexpr int kQuantChunkWarps   = kQuantChunkThreads / 32;

__global__ void __launch_bounds__(kQuantChunkThreads) sparse_attention_chunk_int8_kernel(
    const __nv_bfloat16* q, const std::uint8_t* cache_k, const std::uint8_t* cache_v,
    const std::uint8_t* cache_k_scale, const std::uint8_t* cache_v_scale,
    const std::int32_t* selection, const std::int32_t* positions, const std::int32_t* tables,
    std::int32_t table_stride, const std::int32_t* table_rows, std::int32_t row_stride, std::int32_t rows,
    std::int32_t tokens, std::int32_t heads, std::int32_t kv_heads, std::int32_t chunks,
    float scale, float* part_m, float* part_l, float* part_acc) {
    __shared__ float sq[16][256];      // the group's queries, read once
    __shared__ float scores[16][64];   // scores, then probabilities
    __shared__ std::int64_t srow[64];
    __shared__ std::int32_t sidx[64];
    const std::int32_t t     = blockIdx.x;
    const std::int32_t kv    = blockIdx.y;
    const std::int32_t chunk = blockIdx.z;
    const std::int32_t tid   = threadIdx.x;
    const std::int32_t lane  = tid & 31;
    const std::int32_t warp  = tid >> 5;
    const std::int32_t group = heads / kv_heads;
    const std::int32_t chunk_base = chunk * kQuantChunkCells;
    const std::int32_t chunk_size = min(kQuantChunkCells, rows - chunk_base);
    const std::int64_t slot =
        ((static_cast<std::int64_t>(t) * kv_heads + kv) * chunks + chunk) * 16;
    const std::int32_t first_head = kv * group;
    const std::int32_t pos        = positions[t];
    const std::int32_t* block_table =
        tables + static_cast<std::int64_t>(table_rows[t * row_stride]) * table_stride;
    if (chunk_size <= 0) {
        if (tid < group) {
            part_m[slot + tid] = -CUDART_INF_F;
            part_l[slot + tid] = 0.0F;
        }
        return;
    }
    for (std::int32_t i = tid; i < group * 256; i += kQuantChunkThreads) {
        const std::int32_t h = i / 256;
        const std::int32_t d = i % 256;
        sq[h][d] = __bfloat162float(
            q[static_cast<std::int64_t>(256) *
                  (first_head + h + static_cast<std::int64_t>(heads) * t) +
              d]);
    }
    if (tid < chunk_size) {
        const std::int32_t index =
            selection[(chunk_base + tid) + static_cast<std::int64_t>(rows) * t];
        const bool usable = index >= 0 && index <= pos;
        sidx[tid] = index;
        srow[tid] = usable ? sparse_plane_offset(block_table[index >> 6], kv, index & 63, 0,
                                                 256, kv_heads)
                           : -1;
    }
    __syncthreads();

    // One warp per cell: each lane decodes eight codes with the row's 64-dim group scale.
    for (std::int32_t c = warp; c < chunk_size; c += kQuantChunkWarps) {
        if (srow[c] < 0) {
            if (lane < group) { scores[lane][c] = -CUDART_INF_F; }
            continue;
        }
        const std::int32_t page = block_table[sidx[c] >> 6];
        const std::int32_t off  = sidx[c] & 63;
        const __half k_scale =
            reinterpret_cast<const __half*>(
                cache_k_scale)[sparse_plane_offset(page, kv, off, (lane * 8) / 64, 4,
                                                    kv_heads)];
        float k_local[8];
        for (std::int32_t j = 0; j < 8; ++j) {
            k_local[j] = sparse_int8_code_value(
                static_cast<std::int8_t>(cache_k[srow[c] + lane * 8 + j]), k_scale);
        }
        for (std::int32_t h = 0; h < group; ++h) {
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
    for (std::int32_t h = warp; h < group; h += kQuantChunkWarps) {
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
    float acc[16];
    for (std::int32_t h = 0; h < group; ++h) { acc[h] = 0.0F; }
    for (std::int32_t c = 0; c < chunk_size; ++c) {
        if (srow[c] < 0) { continue; }
        const __half v_scale =
            reinterpret_cast<const __half*>(
                cache_v_scale)[sparse_plane_offset(block_table[sidx[c] >> 6], kv,
                                                    sidx[c] & 63, tid / 64, 4, kv_heads)];
        const float v = sparse_int8_code_value(
            static_cast<std::int8_t>(cache_v[srow[c] + tid]), v_scale);
        for (std::int32_t h = 0; h < group; ++h) { acc[h] = fmaf(scores[h][c], v, acc[h]); }
    }
    for (std::int32_t h = 0; h < group; ++h) {
        part_acc[(slot + h) * 256 + tid] = acc[h];
    }
}

} // namespace ninfer::ops::detail
