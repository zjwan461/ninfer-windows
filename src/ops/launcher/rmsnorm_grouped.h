#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void rmsnorm_grouped_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                            Tensor& out, std::int32_t group, cudaStream_t stream);

} // namespace ninfer::ops::detail