#include "ops/linear/bf16/bf16_launch.h"
#include <cuda_bf16.h>
#include <stdexcept>
#include "core/device.h"

namespace ninfer::ops::detail {
namespace {

// Generic extent-driven BF16 GEMM used by geometry that has no tuned schedule yet (Qwen4's
// hyper-connection and indexer projections). One output element per thread with BF16x2 inner
// loads; correctness first, the shape files replace it with MMA schedules as tuning lands.
__global__ void bf16_linear_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ weight,
                                           __nv_bfloat16* __restrict__ out, int n, int k,
                                           int tokens) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= tokens) { return; }
    const __nv_bfloat16* input  = x + static_cast<std::int64_t>(col) * k;
    const __nv_bfloat16* filter = weight + static_cast<std::int64_t>(row) * k;
    float acc                   = 0.0F;
    int i                       = 0;
    for (; i + 1 < k; i += 2) {
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(input + i);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(filter + i);
        acc = __fmaf_rn(__bfloat162float(a.x), __bfloat162float(b.x), acc);
        acc = __fmaf_rn(__bfloat162float(a.y), __bfloat162float(b.y), acc);
    }
    if (i < k) { acc = __fmaf_rn(__bfloat162float(input[i]), __bfloat162float(filter[i]), acc); }
    out[static_cast<std::int64_t>(col) * n + row] = __float2bfloat16(acc);
}

} // namespace

void launch_bf16_generic(const Tensor& x, const Weight& weight, Tensor& out,
                         cudaStream_t stream) {
    constexpr int kThreads = 16;
    if (weight.n <= 0 || weight.k <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("bf16 linear: generic launch requires positive extents");
    }
    const dim3 block(kThreads, kThreads);
    const dim3 grid((x.ne[1] + kThreads - 1) / kThreads, (weight.n + kThreads - 1) / kThreads);
    bf16_linear_generic_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weight.qdata), static_cast<__nv_bfloat16*>(out.data),
        weight.n, weight.k, x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail