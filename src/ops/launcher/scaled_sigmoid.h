#pragma once

// Implements: include/ninfer/ops/scaled_sigmoid.h

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void scaled_sigmoid_launch(Tensor& x, float scale, cudaStream_t stream);

} // namespace ninfer::ops::detail