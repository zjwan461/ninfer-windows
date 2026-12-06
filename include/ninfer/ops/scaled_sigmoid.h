#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Elementwise scaled sigmoid:
 *
 *   ideal[i] = sigmoid(scale * x[i]),  sigmoid(z) = 1 / (1 + exp(-z)).
 *
 * `x` is a contiguous BF16 tensor updated in place; `scale` is finite. This is the activation
 * that turns the Qwen4 hyper-connection mixing logits into per-stream weights
 * (`sigmoid(up(silu(down(normed))) / hc_count)`), so it is evaluated in FP32 and rounded once to
 * BF16. The oracle evaluates `ideal` in FP64 from the represented input.
 */
void scaled_sigmoid(Tensor& x, float scale, cudaStream_t stream);

} // namespace ninfer::ops