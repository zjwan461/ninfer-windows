#pragma once

#include "core/tensor.h"

#include <cstdint>
#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Hyper-connection stream mixing (Qwen4 gated residual):
 *
 *   ideal[d, t] = (1 / streams_count) * sum_i float(weights[i * D + d, t]) * float(streams[i * D + d, t]),
 *
 * with D = `mixed.ne[0]` (hidden width) and i in [0, streams_count). `weights` and `streams` are
 * same-shaped contiguous BF16 tensors [streams_count * D, T]; `mixed` is a contiguous BF16 tensor
 * [D, T]; none may alias another. The oracle evaluates `ideal` in FP64 from the represented
 * inputs; the BF16 output is promoted and compared directly with that result, so accumulation
 * precision is an implementation choice and only one storage rounding applies. No workspace or
 * persistent state is used.
 */
void hyper_mix(const Tensor& weights, const Tensor& streams, Tensor& mixed,
               std::int32_t streams_count, cudaStream_t stream);

} // namespace ninfer::ops