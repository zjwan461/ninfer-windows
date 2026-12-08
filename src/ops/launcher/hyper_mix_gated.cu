// Implements: include/ninfer/ops/hyper_mix_gated.h
#include "ops/launcher/hyper_mix_gated.h"

#include "ops/common/math.h"
#include "ops/kernel/hyper_mix_gated.cuh"
#include "core/device.h" // CUDA_CHECK

#include <algorithm>

namespace ninfer::ops::detail {

void hyper_mix_gated_launch(const Tensor& weights, const Tensor& streams, Tensor& mixed,
                            std::int32_t streams_count, cudaStream_t stream) {
    const std::int64_t hidden = mixed.ne[0];
    const std::int64_t total  = mixed.numel();
    constexpr int kBlock      = 128;
    constexpr int kMaxGrid    = 4096;
    const int grid            = static_cast<int>(std::min<std::int64_t>(
        kMaxGrid, std::max<std::int64_t>(1, div_up(total, static_cast<std::int64_t>(kBlock)))));
    hyper_mix_gated_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(weights.data),
        static_cast<const __nv_bfloat16*>(streams.data), static_cast<__nv_bfloat16*>(mixed.data),
        hidden, streams_count, total);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail