#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Replicate a hidden state into a wide residual stream:
 *
 *   ideal[i, d, t] = x[d, t]              for every stream i < streams,
 *   ideal has shape [streams * d, t] and x has shape [d, t].
 *
 * Qwen4 starts its trunk with `hidden_states.repeat(1, 1, hc_count)`, so every hyper-connection
 * stream begins from the same token embedding. Both tensors are contiguous BF16; the copy is a
 * pure data movement with no arithmetic, and the oracle is the exact repeated value.
 */
void repeat_streams(const Tensor& x, Tensor& streams, std::int32_t stream_count,
                    cudaStream_t stream);

} // namespace ninfer::ops