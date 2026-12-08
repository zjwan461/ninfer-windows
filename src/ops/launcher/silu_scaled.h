#pragma once

// Implements: include/ninfer/ops/silu_scaled.h

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void silu_scaled_launch(Tensor& x, float scale, cudaStream_t stream);

} // namespace ninfer::ops::detail