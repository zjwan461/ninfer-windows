// Implements: include/ninfer/ops/rmsnorm_grouped.h
#include "ops/launcher/rmsnorm_grouped.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/math.h"
#include "ops/kernel/rmsnorm_grouped.cuh"

#include <algorithm>

namespace ninfer::ops::detail {

void rmsnorm_grouped_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                            Tensor& out, std::int32_t group, cudaStream_t stream) {
    const std::int64_t rows   = x.ne[0];
    const std::int64_t tokens = x.ne[1];
    const std::int64_t total  = rows * tokens;
    const std::int64_t groups = total / group;
    constexpr int kThreads    = 256;
    constexpr int kWarps      = kThreads / kWarpSize;
    const int blocks = static_cast<int>((groups + kWarps - 1) / kWarps);
    rmsnorm_grouped_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(out.data), group, weight.numel(), groups, eps, unit_offset);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail