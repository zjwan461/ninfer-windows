#include "ops/launcher/ple.h"

#include "ops/common/math.cuh"
#include "ops/kernel/ple.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}

} // namespace

void ple_gate_launch(const Tensor& key, const Tensor& query, Tensor& gate, std::int32_t hidden,
                     cudaStream_t stream) {
    require(key.ne[0] % hidden == 0, "ple_gate: hidden does not divide the stream extent");
    require(query.ne[0] == key.ne[0] && query.ne[1] == key.ne[1], "ple_gate: input shape mismatch");
    const std::int32_t streams = key.ne[0] / hidden;
    const std::int32_t tokens  = key.ne[1];
    require(gate.dtype == DType::FP32 && gate.ne[0] == streams && gate.ne[1] == tokens,
            "ple_gate: gate must be f32 [streams, tokens]");
    constexpr int kBlock = 256;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(streams));
    ple_gate_kernel<kBlock><<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(key.data), static_cast<const __nv_bfloat16*>(query.data),
        static_cast<float*>(gate.data), hidden, streams * hidden, tokens);
}

void ple_scale_launch(const Tensor& value, const Tensor& gate, Tensor& gated,
                      std::int32_t hidden, std::int32_t tokens, cudaStream_t stream) {
    const std::int32_t streams = gate.ne[0];
    require(value.ne[0] == hidden && value.ne[1] == tokens, "ple_scale: value shape mismatch");
    require(gated.ne[0] == streams * hidden && gated.ne[1] == tokens,
            "ple_scale: gated shape mismatch");
    const std::int64_t elements = static_cast<std::int64_t>(streams) * hidden * tokens;
    constexpr int kBlock        = 256;
    const int blocks = static_cast<int>((elements + kBlock - 1) / kBlock);
    ple_scale_kernel<<<blocks, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(value.data), static_cast<const float*>(gate.data),
        static_cast<__nv_bfloat16*>(gated.data), hidden, streams * hidden, tokens, elements);
}

void ple_conv_launch(const Tensor& gated, const Tensor& normed, const Tensor& weight, Tensor& state,
                     Tensor& out, std::int32_t dilation, std::int32_t channels,
                     std::int32_t tokens, std::int32_t state_length, cudaStream_t stream) {
    require(weight.dtype == DType::BF16 && weight.numel() == static_cast<std::int64_t>(4) * channels,
            "ple_conv: weight must hold 4 coefficients per channel");
    require(state.dtype == DType::BF16 && state.ne[0] == channels && state.ne[1] == state_length,
            "ple_conv: state shape mismatch");
    constexpr int kBlock = 256;
    const dim3 grid(static_cast<unsigned>(tokens),
                    static_cast<unsigned>((channels + kBlock - 1) / kBlock));
    ple_conv_kernel<kBlock><<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gated.data), static_cast<const __nv_bfloat16*>(normed.data),
        static_cast<const __nv_bfloat16*>(weight.data), static_cast<const __nv_bfloat16*>(state.data),
        static_cast<__nv_bfloat16*>(out.data), dilation, channels, tokens, state_length);
}

void ple_conv_state_update_launch(const Tensor& normed, Tensor& state, std::int32_t channels,
                                  std::int32_t tokens, std::int32_t state_length,
                                  cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int blocks     = (channels + kBlock - 1) / kBlock;
    ple_conv_state_update_kernel<<<blocks, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(normed.data), static_cast<__nv_bfloat16*>(state.data),
        channels, tokens, state_length);
}

void ple_history_record_launch(const Tensor& normed, const Tensor& positions, Tensor& history,
                               std::int32_t channels, std::int32_t tokens,
                               std::int32_t history_columns, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const std::int32_t kept = tokens < history_columns ? tokens : history_columns;
    if (kept <= 0) { return; }
    const dim3 grid(static_cast<unsigned>((channels + kBlock - 1) / kBlock),
                    static_cast<unsigned>(kept));
    ple_history_record_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(normed.data),
        static_cast<const std::int32_t*>(positions.data), static_cast<__nv_bfloat16*>(history.data),
        channels, tokens, history_columns);
}

void ple_conv_state_commit_launch(const Tensor& snapshot, const Tensor& record,
                                  const Tensor& counts, Tensor& state, std::int32_t channels,
                                  std::int32_t state_length, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int blocks     = (channels + kBlock - 1) / kBlock;
    ple_conv_state_commit_kernel<<<blocks, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(snapshot.data),
        static_cast<const __nv_bfloat16*>(record.data), static_cast<const std::int32_t*>(counts.data),
        static_cast<__nv_bfloat16*>(state.data), channels, state_length);
}

} // namespace ninfer::ops::detail
