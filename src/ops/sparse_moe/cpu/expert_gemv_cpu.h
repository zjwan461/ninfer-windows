#pragma once

// P7 CPU expert kernel: y[row] = sum_k decode(weight[row, k]) * x[k] with
// M = 1 (single token) on the host. The weight storage mirrors the artifact's
// RowSplit planes byte for byte, so the same bytes can be streamed to either
// the GPU kernels or this one.

#include <cstdint>

namespace ninfer::ops::detail {

// `x` is BF16 (one token), `y` is FP32. `weight` must reference host memory
// (qdata/qhigh/scales) and describe a RowSplit Q4_G64 / Q6_G64 / Q8_G32 weight.
void expert_gemv_cpu_q4_g64(const std::uint8_t* codes, const std::uint8_t* scales,
                            const std::uint16_t* x, float* y, std::int32_t rows,
                            std::int32_t k);

void expert_gemv_cpu_q6_g64(const std::uint8_t* codes, const std::uint8_t* high,
                            const std::uint8_t* scales, const std::uint16_t* x, float* y,
                            std::int32_t rows, std::int32_t k);

void expert_gemv_cpu_q8_g32(const std::uint8_t* codes, const std::uint8_t* scales,
                            const std::uint16_t* x, float* y, std::int32_t rows,
                            std::int32_t k);

} // namespace ninfer::ops::detail