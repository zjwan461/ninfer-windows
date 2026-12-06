#pragma once

// Implements: include/ninfer/ops/hyper_mix.h
// Scalar-only route; the reference width is 4 streams x 2048 hidden, so a per-token loop over the
// streams is cheap relative to the surrounding projections.

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace ninfer::ops::detail {

void hyper_mix_launch(const Tensor& weights, const Tensor& streams, Tensor& mixed,
                      std::int32_t streams_count, cudaStream_t stream);

} // namespace ninfer::ops::detail