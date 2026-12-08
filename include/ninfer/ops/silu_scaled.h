#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Elementwise scaled SiLU:
 *
 *   ideal[i] = (scale * x[i]) * sigmoid(scale * x[i]),  sigmoid(z) = 1 / (1 + exp(-z)).
 *
 * `x` is a contiguous BF16 tensor updated in place; `scale` is finite. This fuses the Qwen4
 * hyper-connection down-projection scaling (`x / hc_count`) with the SiLU activation, so the
 * activation is evaluated once in FP32 and rounded once to BF16. The oracle evaluates `ideal` in
 * FP64 from the represented input. The Op uses no workspace or other persistent state.
 */
void silu_scaled(Tensor& x, float scale, cudaStream_t stream);

} // namespace ninfer::ops