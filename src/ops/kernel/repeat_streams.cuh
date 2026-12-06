#pragma once

// Implements: include/ninfer/ops/repeat_streams.h
// Match: contiguous BF16 storage, shape [hidden, tokens] in and [streams*hidden, tokens] out.

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__global__ void repeat_streams_kernel(const __nv_bfloat16* x, __nv_bfloat16* streams,
                                      std::int64_t hidden, std::int64_t tokens,
                                      std::int64_t stream_count, std::int64_t total) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t wide   = stream_count * hidden;
    for (std::int64_t i = start; i < total; i += stride) {
        const std::int64_t t = i / wide;
        const std::int64_t h = i % hidden;
        streams[i]         = x[t * hidden + h];
    }
}

} // namespace ninfer::ops