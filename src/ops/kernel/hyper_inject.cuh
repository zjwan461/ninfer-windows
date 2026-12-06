#pragma once

// Implements: include/ninfer/ops/hyper_inject.h
// Match: contiguous BF16 [streams_count * D, T] residual and gate output, [D, T] mixed input.

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace ninfer::ops {

__global__ void hyper_inject_kernel(const __nv_bfloat16* residual, const __nv_bfloat16* mixed,
                                    const __nv_bfloat16* weights, __nv_bfloat16* out,
                                    std::int64_t hidden, std::int64_t streams_count,
                                    std::int64_t total) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t width  = streams_count * hidden;
    const float scale         = 1.0f / static_cast<float>(streams_count);
    for (std::int64_t idx = start; idx < total; idx += stride) {
        const std::int64_t f = idx % width;
        const std::int64_t t = idx / width;
        const std::int64_t i = f / hidden;
        const std::int64_t d = f % hidden;
        const float gate =
            2.0f / (1.0f + expf(-__bfloat162float(weights[i + t * streams_count]) * scale));
        out[idx] = __float2bfloat16_rn(__bfloat162float(residual[idx]) +
                                       __bfloat162float(mixed[d + t * hidden]) * gate);
    }
}

} // namespace ninfer::ops