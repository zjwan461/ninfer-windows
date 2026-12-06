#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Elementwise scaling:
 *
 *   ideal[i] = scale * x[i].
 *
 * `x` is a contiguous BF16 tensor updated in place; `scale` is finite. The oracle evaluates
 * `ideal` in FP64 from the represented input. The updated BF16 x is promoted and compared
 * directly with that result; storage rounding belongs to the Op's numerical criterion. The Op
 * uses no workspace or other persistent state.
 */
void mul_scalar(Tensor& x, float scale, cudaStream_t stream);

} // namespace ninfer::ops