#pragma once

// Implements: include/ninfer/ops/scaled_sigmoid.h
// Match: contiguous BF16 storage, in-place; sigmoid stays FP32 expf.

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void scaled_sigmoid_kernel(__nv_bfloat16* x, float scale, std::int64_t n) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        x[i] = __float2bfloat16_rn(sigmoid(__bfloat162float(x[i]) * scale));
    }
}

} // namespace ninfer::ops