#pragma once

// Implements: include/ninfer/ops/indexer.h
// Match: contiguous token-major storage (element (channel, token) at token * channels + channel),
// statement-order FP32 arithmetic.

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void indexer_cos_sin_kernel(const std::int32_t* positions, float* cos, float* sin,
                                       std::int32_t rotary, std::int32_t tokens, float theta) {
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t half  = rotary / 2;
    const std::int32_t i     = static_cast<std::int32_t>(threadIdx.x);
    if (token >= tokens || i >= half) { return; }
    const float frequency =
        powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rotary));
    const float angle = static_cast<float>(positions[token]) * frequency;
    const float c     = cosf(angle);
    const float s     = sinf(angle);
    cos[static_cast<std::int64_t>(token) * rotary + i] = c;
    cos[static_cast<std::int64_t>(token) * rotary + i + half] = c;
    sin[static_cast<std::int64_t>(token) * rotary + i] = s;
    sin[static_cast<std::int64_t>(token) * rotary + i + half] = s;
}

__global__ void indexer_copy_columns_kernel(const __nv_bfloat16* src, std::int32_t src_offset,
                                            std::int32_t columns, __nv_bfloat16* dst,
                                            std::int32_t dst_offset, std::int32_t channels,
                                            std::int32_t src_columns, std::int32_t dst_columns,
                                            std::int64_t elements) {
    const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) { return; }
    const std::int32_t channel = static_cast<std::int32_t>(index / columns);
    const std::int32_t column  = static_cast<std::int32_t>(index % columns);
    dst[static_cast<std::int64_t>(dst_offset + column) * channels + channel] =
        src[static_cast<std::int64_t>(src_offset + column) * channels + channel];
    (void)src_columns;
    (void)dst_columns;
}

__global__ void indexer_group_mean_kernel(const __nv_bfloat16* __restrict__ x,
                                          __nv_bfloat16* out, std::int32_t channels,
                                          std::int32_t group, std::int32_t groups) {
    const std::int32_t g       = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t channel = static_cast<std::int32_t>(threadIdx.x);
    if (g >= groups || channel >= channels) { return; }
    float sum = 0.0f;
    for (std::int32_t k = 0; k < group; ++k) {
        sum += __bfloat162float(
            x[static_cast<std::int64_t>(g * group + k) * channels + channel]);
    }
    out[static_cast<std::int64_t>(g) * channels + channel] =
        __float2bfloat16(sum / static_cast<float>(group));
}

__global__ void indexer_rope_apply_kernel(const __nv_bfloat16* __restrict__ x,
                                          const float* __restrict__ cos,
                                          const float* __restrict__ sin, __nv_bfloat16* out,
                                          std::int32_t rotate, std::int32_t half,
                                          std::int32_t tokens) {
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t i     = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (token >= tokens || i >= half) { return; }
    const std::int64_t base = static_cast<std::int64_t>(token) * rotate;
    const std::int64_t low  = base + i;
    const std::int64_t high = base + i + half;
    const float c           = cos[static_cast<std::int64_t>(token) * (2 * half) + i];
    const float s           = sin[static_cast<std::int64_t>(token) * (2 * half) + i];
    const float a           = __bfloat162float(x[low]);
    const float b           = __bfloat162float(x[high]);
    out[low]                = __float2bfloat16(a * c - b * s);
    out[high]               = __float2bfloat16(b * c + a * s);
}

__global__ void indexer_rope_copy_kernel(const __nv_bfloat16* x, __nv_bfloat16* out,
                                         std::int64_t elements) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) { out[i] = x[i]; }
}

__global__ void indexer_scores_kernel(const __nv_bfloat16* __restrict__ q,
                                      const __nv_bfloat16* __restrict__ k, float* scores,
                                      std::int32_t heads, std::int32_t head_dim,
                                      std::int32_t tokens, std::int32_t groups, float scale,
                                      std::int32_t group_offset,
                                      const std::int32_t* __restrict__ groups_step,
                                      std::int32_t column_stride) {
    const std::int32_t g     = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.y);
    if (g >= groups || token >= tokens) { return; }
    // `k` holds the whole pool; this launch scored the slice starting at `group_offset`. A slice past
    // the live count still writes a score so the buffer is fully initialised, and the masked top-k
    // discards it.
    if (groups_step != nullptr && group_offset + g >= *groups_step) {
        scores[static_cast<std::int64_t>(token) * column_stride + g] = -1.0f;
        return;
    }
    float total = 0.0f;
    for (std::int32_t head = 0; head < heads; ++head) {
        float sum                = 0.0f;
        const std::int64_t qbase = static_cast<std::int64_t>(token) * (heads * head_dim) +
                                   head * head_dim;
        const std::int64_t kbase = static_cast<std::int64_t>(g) * head_dim;
        for (std::int32_t c = 0; c < head_dim; ++c) {
            sum += __bfloat162float(q[qbase + c]) * __bfloat162float(k[kbase + c]);
        }
        // The reference applies relu per head and sums the heads afterwards.
        if (sum > 0.0f) { total += sum; }
    }
    scores[static_cast<std::int64_t>(token) * column_stride + g] = total * scale;
}

__global__ void indexer_copy_columns_f32_kernel(const float* __restrict__ src,
                                                std::int32_t src_offset, float* __restrict__ dst,
                                                std::int32_t dst_offset, std::int32_t columns,
                                                std::int32_t channels) {
    const std::int64_t total = static_cast<std::int64_t>(columns) * channels;
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const std::int32_t channel = static_cast<std::int32_t>(idx % channels);
    const std::int32_t column  = static_cast<std::int32_t>(idx / channels);
    dst[static_cast<std::int64_t>(dst_offset + column) * channels + channel] =
        src[static_cast<std::int64_t>(src_offset + column) * channels + channel];
}
// Tiled bf16 scores: stage the (32-token x heads*128) q block and the (32-group x 128) k block in
// shared memory.  The scalar kernel re-read 2 KiB of q/k per output; this reads each block once.
constexpr std::int32_t kScoresTile    = 32;
constexpr std::int32_t kScoresHeadDim = 128;
constexpr std::int32_t kScoresMaxHeads = 8;

__global__ void indexer_scores_tiled_kernel(const __nv_bfloat16* __restrict__ q,
                                            const __nv_bfloat16* __restrict__ k, float* scores,
                                            std::int32_t heads, std::int32_t tokens,
                                            std::int32_t groups, float scale,
                                            const std::int32_t* __restrict__ groups_step,
                                            std::int32_t group_offset = 0) {
    const std::int32_t token0 = static_cast<std::int32_t>(blockIdx.x) * kScoresTile;
    const std::int32_t group0 = static_cast<std::int32_t>(blockIdx.y) * kScoresTile;
    // The grid is sized for the plan's capacity so its shape is constant; a tile beyond the pools
    // that exist so far has nothing to score. `k` may be one slice of the pool, so the live count is
    // shifted into slice-local indices here.
    const std::int32_t live =
        (groups_step != nullptr ? *groups_step : group_offset + groups) - group_offset;
    if (group0 >= live) { return; }
    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* sq = smem;
    __nv_bfloat16* sk = smem + static_cast<std::size_t>(heads) * kScoresTile * kScoresHeadDim;
    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x); idx < kScoresTile * kScoresHeadDim;
         idx += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t g = idx / kScoresHeadDim;
        const std::int32_t c = idx % kScoresHeadDim;
        const std::int32_t gg = group0 + g;
        sk[idx] = gg < groups ? k[static_cast<std::int64_t>(gg) * kScoresHeadDim + c]
                              : __float2bfloat16(0.0f);
    }
    for (std::int32_t idx = static_cast<std::int32_t>(threadIdx.x);
         idx < heads * kScoresTile * kScoresHeadDim; idx += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t h   = idx / (kScoresTile * kScoresHeadDim);
        const std::int32_t rem = idx % (kScoresTile * kScoresHeadDim);
        const std::int32_t t   = rem / kScoresHeadDim;
        const std::int32_t c   = rem % kScoresHeadDim;
        const std::int32_t tt  = token0 + t;
        sq[idx] = tt < tokens
                      ? q[static_cast<std::int64_t>(tt) * (heads * kScoresHeadDim) +
                          h * kScoresHeadDim + c]
                      : __float2bfloat16(0.0f);
    }
    __syncthreads();
    const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t g   = tid % kScoresTile;
    const std::int32_t gg  = group0 + g;
    if (gg >= groups) { return; }
    for (std::int32_t lane = tid / kScoresTile; lane < kScoresTile; lane += 8) {
        const std::int32_t tt = token0 + lane;
        if (tt >= tokens) { break; }
        float total = 0.0f;
        for (std::int32_t h = 0; h < heads; ++h) {
            const __nv_bfloat16* qp = sq + (h * kScoresTile + lane) * kScoresHeadDim;
            const __nv_bfloat16* kp = sk + g * kScoresHeadDim;
            float2 acc              = {0.0f, 0.0f};
            for (std::int32_t c = 0; c < kScoresHeadDim; c += 2) {
                const float2 qf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp + c));
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kp + c));
                acc.x += qf.x * kf.x;
                acc.y += qf.y * kf.y;
            }
            const float sum = acc.x + acc.y;
            if (sum > 0.0f) { total += sum; }
        }
        scores[static_cast<std::int64_t>(tt) * groups + gg] = total * scale;
    }
}
__global__ void indexer_topk_kernel(const float* __restrict__ scores, std::int32_t groups,
                                    std::int32_t tokens, std::int32_t k, std::int32_t* selection) {
    constexpr std::int32_t kCapacity = 1024;
    const std::int32_t token         = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid           = static_cast<std::int32_t>(threadIdx.x);
    __shared__ float values[kCapacity];
    __shared__ std::int32_t indices[kCapacity];
    for (std::int32_t i = tid; i < kCapacity; i += blockDim.x) {
        values[i]  = -1.0f;
        indices[i] = -1;
    }
    __syncthreads();
    if (tid != 0) { return; }

    const float* row    = scores + static_cast<std::int64_t>(token) * groups;
    std::int32_t filled = 0;
    for (std::int32_t g = 0; g < groups; ++g) {
        const float value = row[g];
        if (filled < k) {
            values[filled]  = value;
            indices[filled] = g;
            ++filled;
            if (filled == k) {
                for (std::int32_t i = 1; i < k; ++i) {
                    const float v      = values[i];
                    const std::int32_t index = indices[i];
                    std::int32_t j     = i;
                    while (j > 0 && values[j - 1] < v) {
                        values[j]  = values[j - 1];
                        indices[j] = indices[j - 1];
                        --j;
                    }
                    values[j]  = v;
                    indices[j] = index;
                }
            }
            continue;
        }
        if (value <= values[k - 1]) { continue; }
        std::int32_t j = k - 1;
        while (j > 0 && values[j - 1] < value) {
            values[j]  = values[j - 1];
            indices[j] = indices[j - 1];
            --j;
        }
        values[j]  = value;
        indices[j] = g;
    }
    for (std::int32_t i = 1; i < filled; ++i) {
        const float v            = values[i];
        const std::int32_t index = indices[i];
        std::int32_t j           = i;
        while (j > 0 && values[j - 1] < v) {
            values[j]  = values[j - 1];
            indices[j] = indices[j - 1];
            --j;
        }
        values[j]  = v;
        indices[j] = index;
    }
    for (std::int32_t i = 0; i < k; ++i) {
        selection[static_cast<std::int64_t>(token) * k + i] = indices[i];
    }
}

__global__ void indexer_group_mean_f32_kernel(const float* __restrict__ x, float* out,
                                              std::int32_t channels, std::int32_t group,
                                              std::int32_t groups) {
    const std::int32_t g       = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t channel = static_cast<std::int32_t>(threadIdx.x);
    if (g >= groups || channel >= channels) { return; }
    float sum = 0.0f;
    for (std::int32_t k = 0; k < group; ++k) {
        sum += x[static_cast<std::int64_t>(g * group + k) * channels + channel];
    }
    out[static_cast<std::int64_t>(g) * channels + channel] = sum / static_cast<float>(group);
}

// First element of every group (reference rope uses the group-start token's cos/sin).
__global__ void indexer_group_first_f32_kernel(const float* __restrict__ x, float* out,
                                              std::int32_t channels, std::int32_t group,
                                              std::int32_t groups) {
    const std::int32_t g       = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t channel = static_cast<std::int32_t>(threadIdx.x);
    if (g >= groups || channel >= channels) { return; }
    out[static_cast<std::int64_t>(g) * channels + channel] =
        x[static_cast<std::int64_t>(g * group) * channels + channel];
}

// Unit-offset RMSNorm per head, then partial rope on the first `rotary` channels of each head.
__global__ void indexer_norm_rope_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ weight,
                                         const float* __restrict__ cos,
                                         const float* __restrict__ sin, __nv_bfloat16* out,
                                         std::int32_t head_dim, std::int32_t rotary,
                                         std::int32_t tokens, float eps) {
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t head  = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t i     = static_cast<std::int32_t>(threadIdx.x);
    if (token >= tokens || i >= head_dim) { return; }

    const std::int64_t base =
        (static_cast<std::int64_t>(token) * static_cast<std::int64_t>(gridDim.y) + head) *
        head_dim;
    __shared__ float squares[1024];
    const float v    = __bfloat162float(x[base + i]);
    squares[i]       = v * v;
    __syncthreads();
    for (std::int32_t stride = static_cast<std::int32_t>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (i < stride) { squares[i] += squares[i + stride]; }
        __syncthreads();
    }
    const float rstd = rsqrtf(squares[0] / static_cast<float>(head_dim) + eps);
    float y          = v * (1.0f + __bfloat162float(weight[i])) * rstd;

    const std::int32_t half = rotary / 2;
    if (i < half) {
        const std::int32_t high = i + half;
        const float yh          = __bfloat162float(x[base + high]) *
                                  (1.0f + __bfloat162float(weight[high])) * rstd;
        const float c = cos[static_cast<std::int64_t>(token) * rotary + i];
        const float s = sin[static_cast<std::int64_t>(token) * rotary + i];
        out[base + i]    = __float2bfloat16(y * c - yh * s);
        out[base + high] = __float2bfloat16(yh * c + y * s);
    } else if (i >= rotary) {
        out[base + i] = __float2bfloat16(y);
    }
}

// Top-k over pools that are complete at the query's absolute position.
__global__ void indexer_topk_masked_kernel(const float* __restrict__ scores,
                                           const std::int32_t* __restrict__ positions,
                                           std::int32_t ratio, std::int32_t groups,
                                           std::int32_t tokens, std::int32_t k,
                                           std::int32_t* selection) {
    constexpr std::int32_t kCapacity = 1024;
    const std::int32_t token         = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid           = static_cast<std::int32_t>(threadIdx.x);
    __shared__ float values[kCapacity];
    __shared__ std::int32_t indices[kCapacity];
    for (std::int32_t i = tid; i < kCapacity; i += blockDim.x) {
        values[i]  = -1.0f;
        indices[i] = -1;
    }
    __syncthreads();
    if (tid != 0) { return; }

    const float* row    = scores + static_cast<std::int64_t>(token) * groups;
    const std::int32_t position = positions[token];
    const std::int32_t last_complete = (position + 1) / ratio;
    std::int32_t filled = 0;
    for (std::int32_t g = 0; g < groups && g < last_complete; ++g) {
        const float value = row[g];
        if (filled < k) {
            std::int32_t j = filled;
            while (j > 0 && values[j - 1] < value) {
                values[j]  = values[j - 1];
                indices[j] = indices[j - 1];
                --j;
            }
            values[j]  = value;
            indices[j] = g;
            ++filled;
            continue;
        }
        if (value <= values[k - 1]) { continue; }
        std::int32_t j = k - 1;
        while (j > 0 && values[j - 1] < value) {
            values[j]  = values[j - 1];
            indices[j] = indices[j - 1];
            --j;
        }
        values[j]  = value;
        indices[j] = g;
    }
    for (std::int32_t i = 1; i < filled; ++i) {
        const float v            = values[i];
        const std::int32_t index = indices[i];
        std::int32_t j           = i;
        while (j > 0 && values[j - 1] < v) {
            values[j]  = values[j - 1];
            indices[j] = indices[j - 1];
            --j;
        }
        values[j]  = v;
        indices[j] = index;
    }
    for (std::int32_t i = 0; i < k; ++i) {
        selection[static_cast<std::int64_t>(token) * k + i] = indices[i];
    }
}


// Radix select over the 32-bit sortable image of the scores.  Four-bit digits keep the
// per-thread histogram in registers while the pass count stays bounded (8 passes); the
// previous insertion kernel was O(capacity * k) per row and dominated the 1M prefill.
__device__ __forceinline__ std::uint32_t indexer_sortable(float value) {
    const std::uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

__global__ void indexer_topk_masked_radix_kernel(const float* __restrict__ scores,
                                                 const std::int32_t* __restrict__ positions,
                                                 std::int32_t ratio, std::int32_t groups,
                                                 std::int32_t tokens, std::int32_t k,
                                                 std::int32_t* selection,
                                                 const std::int32_t* __restrict__ groups_step,
                                                 std::int32_t group_offset = 0,
                                                 std::int32_t column_stride = 0) {
    __shared__ std::int32_t histogram[16];
    __shared__ std::uint32_t prefix;
    __shared__ std::int32_t remaining;
    __shared__ std::int32_t filled;

    const std::int32_t token = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t stride = column_stride > 0 ? column_stride : groups;
    const float* row         = scores + static_cast<std::int64_t>(token) * stride;
    // `scores` may be one slice of the pool: `group_offset` is its first absolute row, `have` is the
    // live count, and the emitted indices are absolute so two slices can be merged.
    const std::int32_t have  = (groups_step != nullptr ? *groups_step : group_offset + groups) - group_offset;
    const std::int32_t last  = min(have, (positions[token] + 1) / ratio - group_offset);
    const std::int32_t want  = min(k, last);
    std::int32_t* out        = selection + static_cast<std::int64_t>(token) * k;
    for (std::int32_t i = tid; i < k; i += blockDim.x) { out[i] = -1; }
    __syncthreads();
    if (want <= 0) { return; }
    if (tid == 0) {
        prefix    = 0u;
        remaining = want;
        filled    = 0;
    }
    __syncthreads();

    for (std::int32_t pass = 0; pass < 8; ++pass) {
        const std::int32_t shift = 28 - 4 * pass;
        const std::uint64_t high_mask =
            pass == 0 ? 0ull : (~0ull << (shift + 4)) & 0xFFFFFFFFull;
        for (std::int32_t b = tid; b < 16; b += blockDim.x) { histogram[b] = 0; }
        __syncthreads();
        std::int32_t local[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (std::int32_t g = tid; g < last; g += blockDim.x) {
            const std::uint32_t bits = indexer_sortable(row[g]);
            if ((static_cast<std::uint64_t>(bits) & high_mask) !=
                (static_cast<std::uint64_t>(prefix) & high_mask)) {
                continue;
            }
            ++local[(bits >> shift) & 0xF];
        }
        for (std::int32_t b = 0; b < 16; ++b) {
            if (local[b] != 0) { atomicAdd(&histogram[b], local[b]); }
        }
        __syncthreads();
        if (tid == 0) {
            std::int32_t above = 0;
            for (std::int32_t digit = 15; digit >= 0; --digit) {
                const std::int32_t count = histogram[digit];
                if (above + count >= remaining) {
                    prefix |= static_cast<std::uint32_t>(digit) << shift;
                    remaining -= above;
                    break;
                }
                above += count;
            }
        }
        __syncthreads();
    }

    // Everything strictly above `prefix` is selected. The remaining slots come from the scores
    // exactly equal to `prefix`, and that fill is where a tie becomes observable: taking whichever
    // rows the threads reach first (an atomic counter) makes the selected *set* depend on thread
    // scheduling, so two identical requests pick different cells wherever a repeated prompt gives
    // many pools the same score. The reference indexer states the rule explicitly - the best blocks
    // with "ties to the lower block index" - so fill ascending: every tied row's rank is the number
    // of tied rows before it, and only ranks below the remaining count are written. That makes the
    // selection a function of the scores alone.
    const std::int32_t strict = want - remaining;
    for (std::int32_t g = tid; g < last; g += blockDim.x) {
        if (indexer_sortable(row[g]) <= prefix) { continue; }
        const std::int32_t slot = atomicAdd(&filled, 1);
        if (slot < strict) { out[slot] = g + group_offset; }
    }
    __syncthreads();

    const std::int32_t needed = remaining;
    if (needed > 0) {
        constexpr std::int32_t kChunk     = 512;
        // 2,048 chunks cover 1,048,576 tied candidates, four times the registered pool capacity.
        constexpr std::int32_t kMaxChunks = 2048;
        const std::int32_t chunks         = (last + kChunk - 1) / kChunk;
        if (chunks > kMaxChunks) { return; }
        __shared__ std::int32_t chunk_base[kMaxChunks];
        for (std::int32_t c = tid; c < chunks; c += blockDim.x) {
            const std::int32_t lo = c * kChunk;
            const std::int32_t hi = min(last, lo + kChunk);
            std::int32_t count    = 0;
            for (std::int32_t g = lo; g < hi; ++g) {
                if (indexer_sortable(row[g]) == prefix) { ++count; }
            }
            chunk_base[c] = count;
        }
        __syncthreads();
        if (tid == 0) {
            std::int32_t running = 0;
            for (std::int32_t c = 0; c < chunks; ++c) {
                const std::int32_t count = chunk_base[c];
                chunk_base[c]            = running;
                running += count;
            }
        }
        __syncthreads();
        for (std::int32_t c = tid; c < chunks; c += blockDim.x) {
            std::int32_t rank = chunk_base[c];
            if (rank >= needed) { continue; }
            const std::int32_t lo = c * kChunk;
            const std::int32_t hi = min(last, lo + kChunk);
            for (std::int32_t g = lo; g < hi && rank < needed; ++g) {
                if (indexer_sortable(row[g]) != prefix) { continue; }
                out[strict + rank] = g + group_offset;
                ++rank;
            }
        }
        __syncthreads();
    }

    // Downstream ranks are part of the engine contract (the masked path asserts sorted
    // order), so finish with a bitonic sort: descending by score, ties by ascending index.
    std::int32_t width = 1;
    while (width < k) { width <<= 1; }
    __shared__ float sort_values[1024];
    __shared__ std::int32_t sort_indices[1024];
    for (std::int32_t i = tid; i < width; i += blockDim.x) {
        if (i < want) {
            sort_indices[i] = out[i];
            sort_values[i]  = sort_indices[i] >= 0 ? row[sort_indices[i] - group_offset] : -1.0f;
        } else {
            sort_indices[i] = -1;
            sort_values[i]  = -1.0f;
        }
    }
    __syncthreads();
    for (std::int32_t merge = 2; merge <= width; merge <<= 1) {
        for (std::int32_t stride = merge >> 1; stride > 0; stride >>= 1) {
            for (std::int32_t i = tid; i < width; i += blockDim.x) {
                const std::int32_t partner = i ^ stride;
                if (partner <= i) { continue; }
                const bool descending = (i & merge) == 0;
                const float vi        = sort_values[i];
                const float vp        = sort_values[partner];
                const std::int32_t ii = sort_indices[i];
                const std::int32_t ip = sort_indices[partner];
                const bool i_after_p  = vi < vp || (vi == vp && ii > ip);
                const bool p_after_i  = vp < vi || (vp == vi && ip > ii);
                if ((descending && i_after_p) || (!descending && p_after_i)) {
                    sort_values[i]        = vp;
                    sort_indices[i]       = ip;
                    sort_values[partner]  = vi;
                    sort_indices[partner] = ii;
                }
            }
            __syncthreads();
        }
    }
    for (std::int32_t i = tid; i < k; i += blockDim.x) { out[i] = sort_indices[i]; }
}

// values[r, t] = scores[selection[r, t] - group_offset, t], or -inf where the selection is empty or
// outside the slice. Recovers a slice's candidate scores so two selections can be merged.
__global__ void indexer_gather_selected_kernel(const float* __restrict__ scores,
                                               const std::int32_t* __restrict__ selection,
                                               std::int32_t rows, std::int32_t k,
                                               std::int32_t group_offset,
                                               float* __restrict__ values,
                                               std::int32_t column_stride) {
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t stride = column_stride > 0 ? column_stride : rows;
    const float* row         = scores + static_cast<std::int64_t>(token) * stride;
    const std::int32_t* sel  = selection + static_cast<std::int64_t>(token) * k;
    float* out               = values + static_cast<std::int64_t>(token) * k;
    for (std::int32_t r = tid; r < k; r += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t index = sel[r];
        const std::int32_t local = index - group_offset;
        const bool inside        = index >= 0 && local >= 0 && local < rows;
        out[r]                   = inside ? row[local] : -INFINITY;
    }
}

// Merges two descending candidate lists per column into the best `k` of their union, ties to the
// lower pool index - the order indexer_topk_masked emits. Both inputs are already sorted, so one
// thread per column walks the two heads.
__global__ void indexer_topk_merge_kernel(const std::int32_t* __restrict__ a_indices,
                                          const float* __restrict__ a_values,
                                          const std::int32_t* __restrict__ b_indices,
                                          const float* __restrict__ b_values, std::int32_t k,
                                          std::int32_t* __restrict__ out_indices,
                                          float* __restrict__ out_values) {
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.x);
    if (threadIdx.x != 0) { return; }
    const std::int64_t base = static_cast<std::int64_t>(token) * k;
    const std::int32_t* ai  = a_indices + base;
    const float* av         = a_values + base;
    const std::int32_t* bi  = b_indices + base;
    const float* bv         = b_values + base;
    std::int32_t* oi        = out_indices + base;
    float* ov               = out_values + base;
    std::int32_t i = 0;
    std::int32_t j = 0;
    for (std::int32_t r = 0; r < k; ++r) {
        const bool have_a = i < k && ai[i] >= 0;
        const bool have_b = j < k && bi[j] >= 0;
        if (!have_a && !have_b) {
            oi[r] = -1;
            ov[r] = -INFINITY;
            continue;
        }
        const bool take_a = have_a && (!have_b || av[i] > bv[j] || (av[i] == bv[j] && ai[i] < bi[j]));
        if (take_a) {
            oi[r] = ai[i];
            ov[r] = av[i];
            ++i;
        } else {
            oi[r] = bi[j];
            ov[r] = bv[j];
            ++j;
        }
    }
}

} // namespace ninfer::ops

__global__ void indexer_selection_kernel(const std::int32_t* __restrict__ pools,
                                         const std::int32_t* __restrict__ positions,
                                         std::int32_t ratio, std::int32_t budget,
                                         std::int32_t capacity, std::int32_t* __restrict__ out) {
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t tid   = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t position      = positions[token];
    const std::int32_t last_complete = (position + 1) / ratio;
    const std::int32_t* row_pools    = pools + static_cast<std::int64_t>(token) * budget;
    std::int32_t* row_out            = out + static_cast<std::int64_t>(token) * capacity;
    // The rank of the first unfilled pick: the tail starts there, and everything after it is -1.
    // One thread scans because only a handful of picks can be empty and the rest of this kernel is
    // now parallel - it used to run the whole expansion on thread 0 alone, which cost 0.102 ms of a
    // 0.284 ms indexer for 2,048 stores.
    __shared__ std::int32_t filled;
    if (tid == 0) {
        std::int32_t used = 0;
        while (used < budget && row_pools[used] >= 0) { ++used; }
        filled = used;
    }
    __syncthreads();
    const std::int32_t used = filled;
    // Each rank expands into its own ratio-sized slice, so the order the picks were ranked in is
    // preserved without any serialisation.
    for (std::int32_t rank = tid; rank < used; rank += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t pool = row_pools[rank];
        const std::int32_t base = rank * ratio;
        for (std::int32_t j = 0; j < ratio; ++j) {
            const std::int32_t slot = base + j;
            if (slot < capacity) { row_out[slot] = pool * ratio + j; }
        }
    }
    // The tail is at most ratio-1 cells and must follow the picks, so it stays on one thread.
    if (tid == 0) {
        std::int32_t row = used * ratio;
        for (std::int32_t t = last_complete * ratio; t <= position && row < capacity; ++t) {
            row_out[row++] = t;
        }
        while (row < capacity) { row_out[row++] = -1; }
    }
}
