#pragma once

// Implements: include/ninfer/ops/hyper_mix_gated.h

#include "core/tensor.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void hyper_mix_gated_launch(const Tensor& weights, const Tensor& streams, Tensor& mixed,
                            std::int32_t streams_count, cudaStream_t stream);

} // namespace ninfer::ops::detail