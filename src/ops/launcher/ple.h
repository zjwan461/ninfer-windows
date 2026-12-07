#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void ple_gate_launch(const Tensor& key, const Tensor& query, Tensor& gate, std::int32_t hidden,
                     cudaStream_t stream);

void ple_scale_launch(const Tensor& value, const Tensor& gate, Tensor& gated,
                      std::int32_t hidden, std::int32_t tokens, cudaStream_t stream);

void ple_conv_launch(const Tensor& gated, const Tensor& normed, const Tensor& weight, Tensor& state,
                     Tensor& out, std::int32_t dilation, std::int32_t channels,
                     std::int32_t tokens, std::int32_t state_length, cudaStream_t stream);

void ple_conv_state_update_launch(const Tensor& normed, Tensor& state, std::int32_t channels,
                                  std::int32_t tokens, std::int32_t state_length,
                                  cudaStream_t stream);

// Appends the last min(tokens, history_columns) columns to the rewind ring by device position.
void ple_history_record_launch(const Tensor& normed, const Tensor& positions, Tensor& history,
                               std::int32_t channels, std::int32_t tokens,
                               std::int32_t history_columns, cudaStream_t stream);

// Restores the pre-round conv state and folds the licensed columns (1..count-1) of the round.
void ple_conv_state_commit_launch(const Tensor& snapshot, const Tensor& record,
                                  const Tensor& counts, Tensor& state, std::int32_t channels,
                                  std::int32_t state_length, cudaStream_t stream);

} // namespace ninfer::ops::detail