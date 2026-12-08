#pragma once

// Implements: include/ninfer/ops/hyper_mix_gated.h
// Match: same-shaped contiguous BF16 [streams_count * D, T] gate logits and streams, [D, T]
// output; sigmoid stays FP32 expf.

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void hyper_mix_gated_kernel(const __nv_bfloat16* weights, const __nv_bfloat16* streams,
                                       __nv_bfloat16* mixed, std::int64_t hidden,
                                       std::int64_t streams_count, std::int64_t total_mixed) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t width  = streams_count * hidden;
    const float scale         = 1.0F / static_cast<float>(streams_count);
    for (std::int64_t idx = start; idx < total_mixed; idx += stride) {
        const std::int64_t d = idx % hidden;
        const std::int64_t t = idx / hidden;
        float sum            = 0.0F;
        for (std::int64_t i = 0; i < streams_count; ++i) {
            const std::int64_t offset = i * hidden + d + t * width;
            const float gate = sigmoid(__bfloat162float(weights[offset]));
            sum += gate * __bfloat162float(streams[offset]);
        }
        mixed[idx] = __float2bfloat16_rn(sum * scale);
    }
}

} // namespace ninfer::ops