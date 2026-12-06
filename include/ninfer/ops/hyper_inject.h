#pragma once

#include "core/tensor.h"

#include <cstdint>
#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Hyper-connection write-back (Qwen4 gated residual):
 *
 *   gate_i,t  = 2 * sigmoid(float(weights[i, t]) / streams_count)
 *   ideal[i * D + d, t] = float(residual[i * D + d, t]) + float(mixed[d, t]) * gate_i,t,
 *
 * with D = `mixed.ne[0]`. `residual` is a contiguous BF16 tensor [streams_count * D, T], `mixed` is
 * contiguous BF16 [D, T], `weights` is the per-stream gate logit, contiguous BF16 [streams_count, T],
 * and `out` receives the contiguous BF16 result [streams_count * D, T]. None of the inputs may
 * alias `out`. The oracle evaluates `ideal` in FP64 from the represented inputs; the BF16 output is
 * promoted and compared directly with that result, so only one storage rounding applies. The Op
 * uses no workspace or persistent state.
 */
void hyper_inject(const Tensor& residual, const Tensor& mixed, const Tensor& weights, Tensor& out,
                  std::int32_t streams_count, cudaStream_t stream);

} // namespace ninfer::ops