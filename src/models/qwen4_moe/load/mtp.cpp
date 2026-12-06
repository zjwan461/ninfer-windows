#include "models/qwen4_moe/load/bindings.h"

namespace ninfer::models::qwen4_moe::loading {

MtpWeights bind_mtp(Bindings& b, const TextConfig& config, const TextWeights& target) {
    const auto h = config.hidden_size;
    MtpWeights out;
    if (b.binder.contains("mtp/fc_embedding")) {
        // Qwen4: separate embedding/hidden projections over the wide residual, no final norm.
        const auto stream = config.residual_width();
        const auto& hc    = config.hyper_connection.value();
        out.fc_embedding = b.parameter("mtp/fc_embedding", {h, h}, {"mtp/embedding_normed"});
        out.fc_hidden    = b.parameter("mtp/fc_hidden", {h, h}, {"mtp/mixed_hidden"});
        out.embedding_norm = b.direct("mtp/embedding_norm", {h});
        out.hidden_norm    = b.direct("mtp/hidden_norm", {stream});
        out.hyper.norm     = b.direct("mtp/hyper/mixer/norm", {stream});
        out.hyper.in_down  = b.parameter("mtp/hyper/mixer/in_down", {hc.lowrank, stream}, {"mtp/hyper/mixer/residual"});
        out.hyper.in_up    = b.parameter("mtp/hyper/mixer/in_up", {stream, hc.lowrank}, {"mtp/hyper/mixer/hyper_lowrank"});
        out.layer = bind_block(b, config, "mtp/layers/0/", MixerKind::FullAttention);
    } else {
        out.input_projection = b.parameter("mtp/input_projection", {h, 2ULL * h}, {"mtp/stem_input"});
        out.embedding_norm   = b.direct("mtp/embedding_norm", {h});
        out.hidden_norm      = b.direct("mtp/hidden_norm", {h});
        out.final_norm       = b.direct("mtp/final_norm", {h});
        out.layer            = bind_block(b, config, "mtp/layers/0/", MixerKind::FullAttention);
    }
    out.token_embedding  = target.token_embedding;
    out.output_head      = target.output_head;
    return out;
}

} // namespace ninfer::models::qwen4_moe::loading
