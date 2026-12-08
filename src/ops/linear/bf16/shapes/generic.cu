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

// Shared-memory tiled GEMM for the shapes the naive kernel reads with a per-row x reset (Qwen4's
// PLE projections: 8192x2048, 2048x2048, ... at prefill widths).  One block stages 64 output rows
// and 64 tokens per K step of 32, each thread accumulating a 4x4 patch.
constexpr int kTiledThreads = 256;
constexpr int kTileM        = 64;
constexpr int kTileN        = 64;
constexpr int kTileK        = 32;

__global__ void bf16_linear_tiled_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ weight,
                                         __nv_bfloat16* __restrict__ out, int n, int k,
                                         int tokens) {
    __shared__ __nv_bfloat16 xs[kTileN][kTileK + 1];
    __shared__ __nv_bfloat16 ws[kTileM][kTileK + 1];
    const int tid = static_cast<int>(threadIdx.x);
    const int tx  = tid % 16;
    const int ty  = tid / 16;
    const int m0  = static_cast<int>(blockIdx.y) * kTileM;
    const int n0  = static_cast<int>(blockIdx.x) * kTileN;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < k; k0 += kTileK) {
        for (int i = tid; i < kTileN * kTileK; i += kTiledThreads) {
            const int c   = i / kTileK;
            const int kk  = i % kTileK;
            const int col = n0 + c;
            xs[c][kk]     = col < tokens && k0 + kk < k
                                ? x[static_cast<std::int64_t>(col) * k + k0 + kk]
                                : __float2bfloat16(0.0f);
        }
        for (int i = tid; i < kTileM * kTileK; i += kTiledThreads) {
            const int r   = i / kTileK;
            const int kk  = i % kTileK;
            const int row = m0 + r;
            ws[r][kk]     = row < n && k0 + kk < k
                                ? weight[static_cast<std::int64_t>(row) * k + k0 + kk]
                                : __float2bfloat16(0.0f);
        }
        __syncthreads();
        const int kend = kTileK < k - k0 ? kTileK : k - k0;
        for (int kk = 0; kk < kend; ++kk) {
            float b[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) { b[j] = __bfloat162float(ws[ty * 4 + j][kk]); }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = __bfloat162float(xs[tx * 4 + i][kk]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) { acc[j][i] = __fmaf_rn(a, b[j], acc[j][i]); }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = m0 + ty * 4 + j;
        if (row >= n) { continue; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = n0 + tx * 4 + i;
            if (col < tokens) {
                out[static_cast<std::int64_t>(col) * n + row] = __float2bfloat16(acc[j][i]);
            }
        }
    }
}

} // namespace

void launch_bf16_generic(const Tensor& x, const Weight& weight, Tensor& out,
                         cudaStream_t stream) {
    constexpr int kThreads = 16;
    if (weight.n <= 0 || weight.k <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("bf16 linear: generic launch requires positive extents");
    }
    const int tokens = x.ne[1];
    if (tokens >= 16 && weight.k >= kTileK) {
        const dim3 block(kTiledThreads);
        const dim3 grid((tokens + kTileN - 1) / kTileN, (weight.n + kTileM - 1) / kTileM);
        bf16_linear_tiled_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata),
            static_cast<__nv_bfloat16*>(out.data), weight.n, weight.k, tokens);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 block(kThreads, kThreads);
    const dim3 grid((tokens + kThreads - 1) / kThreads, (weight.n + kThreads - 1) / kThreads);
    bf16_linear_generic_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(weight.qdata), static_cast<__nv_bfloat16*>(out.data),
        weight.n, weight.k, tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail