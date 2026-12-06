#pragma once

// Implements: include/ninfer/ops/repeat_streams.h

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void repeat_streams_launch(const Tensor& x, Tensor& streams, cudaStream_t stream);

} // namespace ninfer::ops::detail