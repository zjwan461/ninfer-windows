#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// PLE (per-layer embedding) n-gram injection, Qwen4.
//
// The reference layer normalizes each hyper-connection stream independently and gates the shared
// n-gram value with one scalar per stream:
//
//   gate[c,t]  = sqrt(|sum_d key[cH+d,t] * query[cH+d,t] / H| clamped to 1e-6) * sign(sum)
//   gated      = sigmoid(gate[c,t]) * value[d,t]
//   out[c,t]   = gated[c,t] + silu(sum_k w[k,c] * normed[c,t - k*D])
//
// Layouts: key/query [S*H, T], value [H, T], gate [S, T], gated/out [S*H, T], conv weight [K, S*H],
// conv state [S*H, (K-1)*D].
void ple_gate(const Tensor& key, const Tensor& query, Tensor& gate, std::int32_t hidden,
              cudaStream_t stream);

void ple_scale(const Tensor& value, const Tensor& gate, Tensor& gated, std::int32_t streams,
               std::int32_t hidden, cudaStream_t stream);

void ple_conv(const Tensor& gated, const Tensor& normed, const Tensor& weight, Tensor& state,
              Tensor& out, std::int32_t dilation, std::int32_t streams, std::int32_t hidden,
              cudaStream_t stream);

// Slides the conv state to the tail of the normalized chunk so the next call is causal.
void ple_conv_state_update(const Tensor& normed, Tensor& state, std::int32_t streams,
                           std::int32_t hidden, cudaStream_t stream);

// Rebuilds the conv state after speculative verification: restores `snapshot` (the state before
// the round) and folds the licensed tokens (record columns 1..counts[0]-1). Column 0 repeats the
// pending anchor that the previous round already folded; folding it again would duplicate a token.
void ple_conv_state_commit(const Tensor& snapshot, const Tensor& record, const Tensor& counts,
                           Tensor& state, std::int32_t streams, std::int32_t hidden,
                           cudaStream_t stream);

} // namespace ninfer::ops