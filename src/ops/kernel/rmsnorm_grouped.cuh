#pragma once

// Implements: include/ninfer/ops/rmsnorm_grouped.h
// Match: contiguous BF16 storage, `group`-wide contiguous runs, statement-order arithmetic.

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void rmsnorm_grouped_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                       __nv_bfloat16* out, std::int64_t group,
                                       std::int64_t weight_span, std::int64_t groups, float eps,
                                       bool unit_offset) {
    constexpr int kWarpsPerBlock = 8;
    const int lane               = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp               = static_cast<int>(threadIdx.x) / kWarpSize;
    const std::int64_t g         = static_cast<std::int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
    if (g >= groups) { return; }

    const std::int64_t base    = g * group;
    const std::int64_t wbase   = base % weight_span;
    const std::int64_t stride  = static_cast<std::int64_t>(kWarpSize);
    float sum                  = 0.0f;
    // Batch eight strided loads so the memory pipeline stays busy: a single
    // dependent chain of one-element steps leaves the warp latency-bound.
    std::int64_t h = lane;
    for (; h + 7 * stride < group; h += 8 * stride) {
        const float v0 = __bfloat162float(x[base + h]);
        const float v1 = __bfloat162float(x[base + h + stride]);
        const float v2 = __bfloat162float(x[base + h + 2 * stride]);
        const float v3 = __bfloat162float(x[base + h + 3 * stride]);
        const float v4 = __bfloat162float(x[base + h + 4 * stride]);
        const float v5 = __bfloat162float(x[base + h + 5 * stride]);
        const float v6 = __bfloat162float(x[base + h + 6 * stride]);
        const float v7 = __bfloat162float(x[base + h + 7 * stride]);
        sum = fmaf(v0, v0, sum);
        sum = fmaf(v1, v1, sum);
        sum = fmaf(v2, v2, sum);
        sum = fmaf(v3, v3, sum);
        sum = fmaf(v4, v4, sum);
        sum = fmaf(v5, v5, sum);
        sum = fmaf(v6, v6, sum);
        sum = fmaf(v7, v7, sum);
    }
    for (; h < group; h += stride) {
        const float v = __bfloat162float(x[base + h]);
        sum += v * v;
    }
    sum                = warp_reduce_sum(sum);
    sum                = __shfl_sync(kFullWarpMask, sum, 0);
    const float inv    = rsqrtf(sum / static_cast<float>(group) + eps);
    const float offset = unit_offset ? 1.0f : 0.0f;
    std::int64_t k = lane;
    for (; k + 3 * stride < group; k += 4 * stride) {
        const float x0 = __bfloat162float(x[base + k]);
        const float x1 = __bfloat162float(x[base + k + stride]);
        const float x2 = __bfloat162float(x[base + k + 2 * stride]);
        const float x3 = __bfloat162float(x[base + k + 3 * stride]);
        const float w0 = __bfloat162float(weight[wbase + k]) + offset;
        const float w1 = __bfloat162float(weight[wbase + k + stride]) + offset;
        const float w2 = __bfloat162float(weight[wbase + k + 2 * stride]) + offset;
        const float w3 = __bfloat162float(weight[wbase + k + 3 * stride]) + offset;
        out[base + k]                  = __float2bfloat16_rn(x0 * inv * w0);
        out[base + k + stride]         = __float2bfloat16_rn(x1 * inv * w1);
        out[base + k + 2 * stride]     = __float2bfloat16_rn(x2 * inv * w2);
        out[base + k + 3 * stride]     = __float2bfloat16_rn(x3 * inv * w3);
    }
    for (; k < group; k += stride) {
        const float w = __bfloat162float(weight[wbase + k]) + offset;
        out[base + k] = __float2bfloat16_rn(__bfloat162float(x[base + k]) * inv * w);
    }
}

} // namespace ninfer::ops