#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Grouped RMSNorm for Qwen4's wide (hyper-connection) tensors:
 *
 *   out[g * group + h] = x[...] * rsqrt(mean(x[g * group .. g * group + group]^2) + eps)
 *                        * (1 + weight[(g * group) % weight_span + h])
 *
 * `x` and `out` are contiguous BF16 [R, T] with R = streams * group; storage is token-major, so
 * group `g = t * streams + s` is one contiguous `group`-wide run and the weight slice for that run
 * starts at `(g * group) % R` (i.e. stream `s`'s slice of `weight[R]`).
 *
 * Qwen4 uses this for `hc_norm` of the hyper-connection input and the three PLE norms: the
 * reference normalizes each stream independently while every stream keeps its own weight slice.
 */
void rmsnorm_grouped(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                     Tensor& out, std::int32_t group, cudaStream_t stream);

} // namespace ninfer::ops