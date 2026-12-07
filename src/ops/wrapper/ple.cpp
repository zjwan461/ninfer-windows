#include "ninfer/ops/ple.h"

#include "ops/launcher/ple.h"

#include <stdexcept>

namespace ninfer::ops {
namespace {

void require_bf16(const Tensor& tensor, const char* label) {
    if (tensor.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(label) + " must be bf16");
    }
}

} // namespace

void ple_gate(const Tensor& key, const Tensor& query, Tensor& gate, std::int32_t hidden,
              cudaStream_t stream) {
    require_bf16(key, "ple_gate key");
    require_bf16(query, "ple_gate query");
    if (hidden <= 0 || key.ne[0] % hidden != 0) {
        throw std::invalid_argument("ple_gate: hidden does not divide the stream extent");
    }
    if (query.ne[0] != key.ne[0] || query.ne[1] != key.ne[1]) {
        throw std::invalid_argument("ple_gate: input shape mismatch");
    }
    const std::int32_t streams = key.ne[0] / hidden;
    if (gate.dtype != DType::FP32 || gate.ne[0] != streams || gate.ne[1] != key.ne[1]) {
        throw std::invalid_argument("ple_gate: gate must be f32 [streams, tokens]");
    }
    detail::ple_gate_launch(key, query, gate, hidden, stream);
}

void ple_scale(const Tensor& value, const Tensor& gate, Tensor& gated, std::int32_t streams,
               std::int32_t hidden, cudaStream_t stream) {
    require_bf16(value, "ple_scale value");
    require_bf16(gated, "ple_scale gated");
    if (gate.dtype != DType::FP32) { throw std::invalid_argument("ple_scale: gate must be f32"); }
    const std::int32_t tokens = value.ne[1];
    if (value.ne[0] != hidden || gated.ne[0] != streams * hidden || gated.ne[1] != tokens ||
        gate.ne[0] != streams || gate.ne[1] != tokens) {
        throw std::invalid_argument("ple_scale: shape mismatch");
    }
    detail::ple_scale_launch(value, gate, gated, hidden, tokens, stream);
}

void ple_conv(const Tensor& gated, const Tensor& normed, const Tensor& weight, Tensor& state,
              Tensor& out, std::int32_t dilation, std::int32_t streams, std::int32_t hidden,
              cudaStream_t stream) {
    require_bf16(gated, "ple_conv gated");
    require_bf16(normed, "ple_conv normed");
    require_bf16(weight, "ple_conv weight");
    require_bf16(state, "ple_conv state");
    require_bf16(out, "ple_conv out");
    const std::int32_t channels   = streams * hidden;
    const std::int32_t tokens     = gated.ne[1];
    const std::int32_t state_size = state.ne[1];
    if (weight.numel() != static_cast<std::int64_t>(4) * channels) {
        throw std::invalid_argument("ple_conv: weight must hold 4 coefficients per channel");
    }
    if (gated.ne[0] != channels || normed.ne[0] != channels || out.ne[0] != channels ||
        normed.ne[1] != tokens || out.ne[1] != tokens || state.ne[0] != channels) {
        throw std::invalid_argument("ple_conv: shape mismatch");
    }
    detail::ple_conv_launch(gated, normed, weight, state, out, dilation, channels, tokens,
                            state_size, stream);
}

void ple_history_record(const Tensor& normed, const Tensor& positions, Tensor& history,
                        cudaStream_t stream) {
    if (normed.dtype != DType::BF16 || history.dtype != DType::BF16) {
        throw std::invalid_argument("ple_history_record: normed/history must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument("ple_history_record: positions must be I32");
    }
    const std::int32_t channels = normed.ne[0];
    const std::int32_t tokens   = normed.ne[1];
    const std::int32_t columns  = history.ne[1];
    if (channels <= 0 || tokens <= 0 || columns <= 0 || history.ne[0] != channels) {
        throw std::invalid_argument("ple_history_record: shape mismatch");
    }
    if (positions.ne[0] != tokens) {
        throw std::invalid_argument("ple_history_record: positions length does not match the round");
    }
    detail::ple_history_record_launch(normed, positions, history, channels, tokens, columns, stream);
}

void ple_conv_state_update(const Tensor& normed, Tensor& state, std::int32_t streams,
                           std::int32_t hidden, cudaStream_t stream) {
    require_bf16(normed, "ple_conv_state normed");
    require_bf16(state, "ple_conv_state state");
    const std::int32_t channels = streams * hidden;
    if (normed.ne[0] != channels || state.ne[0] != channels) {
        throw std::invalid_argument("ple_conv_state: shape mismatch");
    }
    detail::ple_conv_state_update_launch(normed, state, channels, normed.ne[1], state.ne[1], stream);
}

void ple_conv_state_commit(const Tensor& snapshot, const Tensor& record, const Tensor& counts,
                           Tensor& state, std::int32_t streams, std::int32_t hidden,
                           cudaStream_t stream) {
    require_bf16(snapshot, "ple_conv_state_commit snapshot");
    require_bf16(record, "ple_conv_state_commit record");
    require_bf16(state, "ple_conv_state_commit state");
    if (counts.dtype != DType::I32 || counts.ne[0] < 1) {
        throw std::invalid_argument("ple_conv_state_commit: counts must be I32");
    }
    const std::int32_t channels = streams * hidden;
    if (snapshot.ne[0] != channels || record.ne[0] != channels || state.ne[0] != channels ||
        snapshot.ne[1] != state.ne[1] || record.ne[1] < 1) {
        throw std::invalid_argument("ple_conv_state_commit: shape mismatch");
    }
    if (counts.ne[0] > 1) {
        throw std::invalid_argument("ple_conv_state_commit: only a single row is supported");
    }
    detail::ple_conv_state_commit_launch(snapshot, record, counts, state, channels, state.ne[1],
                                         stream);
}

} // namespace ninfer::ops
