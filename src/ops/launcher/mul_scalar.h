#pragma once

// Implements: include/ninfer/ops/mul_scalar.h
// Scalar-only route; performance tuning is out of scope until the Qwen4 path is numerically
// qualified.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void mul_scalar_launch(Tensor& x, float scale, cudaStream_t stream);

} // namespace ninfer::ops::detail