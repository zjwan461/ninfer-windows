#pragma once

// Implements: include/ninfer/ops/hyper_inject.h
// Scalar-only route; the reference shape is 4 streams x 2048 hidden.

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::detail {

void hyper_inject_launch(const Tensor& residual, const Tensor& mixed, const Tensor& weights,
                         Tensor& out, std::int32_t streams_count, cudaStream_t stream);

} // namespace ninfer::ops::detail