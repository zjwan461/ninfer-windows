// Implements: include/ninfer/ops/repeat_streams.h
#include "ops/launcher/repeat_streams.h"

#include "ops/common/math.h"
#include "ops/kernel/repeat_streams.cuh"
#include "core/device.h" // CUDA_CHECK

#include <algorithm>

namespace ninfer::ops::detail {

void repeat_streams_launch(const Tensor& x, Tensor& streams, cudaStream_t stream) {
    const std::int64_t hidden       = x.ne[0];
    const std::int64_t tokens       = x.ne[1];
    const std::int64_t stream_count = streams.numel() / (hidden * tokens);
    const std::int64_t total        = streams.numel();
    constexpr int kBlock = 256;
    constexpr int kMaxGrid = 4096;
    const int grid = static_cast<int>(std::min<std::int64_t>(
        kMaxGrid, std::max<std::int64_t>(1, div_up(total, static_cast<std::int64_t>(kBlock)))));
    repeat_streams_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(streams.data),
        hidden, tokens, stream_count, total);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail