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
    float sum                  = 0.0f;
    for (std::int64_t h = lane; h < group; h += kWarpSize) {
        const float v = __bfloat162float(x[base + h]);
        sum += v * v;
    }
    sum                = warp_reduce_sum(sum);
    sum                = __shfl_sync(kFullWarpMask, sum, 0);
    const float inv    = rsqrtf(sum / static_cast<float>(group) + eps);
    const float offset = unit_offset ? 1.0f : 0.0f;
    for (std::int64_t h = lane; h < group; h += kWarpSize) {
        const float w = __bfloat162float(weight[wbase + h]) + offset;
        out[base + h] =
            __float2bfloat16_rn(__bfloat162float(x[base + h]) * inv * w);
    }
}

} // namespace ninfer::ops