// Implements: include/ninfer/ops/mul_scalar.h
#include "ops/launcher/mul_scalar.h"

#include "ops/common/math.h"
#include "ops/kernel/mul_scalar.cuh"
#include "core/device.h" // CUDA_CHECK

#include <algorithm>

namespace ninfer::ops::detail {

void mul_scalar_launch(Tensor& x, float scale, cudaStream_t stream) {
    const std::int64_t n = x.numel();
    constexpr int kBlock = 256;
    constexpr int kMaxGrid = 4096;
    const int grid = static_cast<int>(std::min<std::int64_t>(
        kMaxGrid, std::max<std::int64_t>(1, div_up(n, static_cast<std::int64_t>(kBlock)))));
    mul_scalar_kernel<<<grid, kBlock, 0, stream>>>(static_cast<__nv_bfloat16*>(x.data), scale, n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail