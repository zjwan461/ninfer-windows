#include "models/qwen4_moe/load/bindings.h"

#include "artifact/formats.h"
#include "ninfer/ops/linear.h"

#include <limits>
#include <set>

namespace ninfer::models::qwen4_moe::loading {

AttentionWeights bind_attention(Bindings& b, const TextConfig& config, const std::string& p) {
    const auto& a = config.attention.value();
    const auto h  = config.hidden_size;
    const auto q  = a.query_width();
    const auto k  = a.key_width();
    AttentionWeights out;
    out.query      = b.parameter(p + "attention/query", {q, h}, {p + "mixer_input"});
    out.key        = b.parameter(p + "attention/key", {k, h}, {p + "mixer_input"});
    out.gate       = b.parameter(p + "attention/gate", {q, h}, {p + "mixer_input"});
    out.value      = b.parameter(p + "attention/value", {k, h}, {p + "mixer_input"});
    out.query_norm = b.direct(p + "attention/query_norm", {a.head_dim});
    out.key_norm   = b.direct(p + "attention/key_norm", {a.head_dim});
    out.output     = b.parameter(p + "attention/output", {h, q}, {p + "attention/gated_output"});
    if (config.qsa) {
        const auto& indexer = config.qsa.value();
        const auto indexer_prefix = p + "attention/indexer/";
        out.indexer_query = b.parameter(indexer_prefix + "query",
                                       {indexer.query_heads * indexer.head_dim, h},
                                       {p + "mixer_input"});
        out.indexer_key = b.parameter(indexer_prefix + "key",
                                  {indexer.kv_heads * indexer.head_dim, h}, {p + "mixer_input"});
        out.indexer_query_norm = b.direct(indexer_prefix + "query_norm", {indexer.head_dim});
        out.indexer_key_norm   = b.direct(indexer_prefix + "key_norm", {indexer.head_dim});
    }
    return out;
}

DenseWeights bind_dense(Bindings& b, std::uint64_t h, std::uint64_t intermediate,
                        const std::string& p, bool draft) {
    const auto input = p + (draft ? "mlp_input" : "ffn_input");
    return {b.parameter(p + "mlp/gate", {intermediate, h}, {input}),
            b.parameter(p + "mlp/up", {intermediate, h}, {input}),
            b.parameter(p + "mlp/down", {h, intermediate},
                        {p + (draft ? "mlp_product" : "mlp/product")})};
}

namespace {

GdnWeights bind_gdn(Bindings& b, const TextConfig& text, const std::string& p) {
    const auto& g    = text.gdn.value();
    const auto h     = text.hidden_size;
    const auto k     = g.key_width();
    const auto v     = g.value_width();
    const auto heads = g.linear_num_value_heads;
    GdnWeights out;
    out.query        = b.parameter(p + "gdn/query", {k, h}, {p + "mixer_input"});
    out.key          = b.parameter(p + "gdn/key", {k, h}, {p + "mixer_input"});
    out.value        = b.parameter(p + "gdn/value", {v, h}, {p + "mixer_input"});
    out.z            = b.parameter(p + "gdn/z", {v, h}, {p + "mixer_input"});
    out.a_projection = b.parameter(p + "gdn/a_projection", {heads, h}, {p + "mixer_input"});
    out.b_projection = b.parameter(p + "gdn/b_projection", {heads, h}, {p + "mixer_input"});
    out.a_log        = b.direct(p + "gdn/a_log", {heads}, QType::FP32);
    out.dt_bias      = b.direct(p + "gdn/dt_bias", {heads}, QType::FP32);
    out.convolution =
        b.direct(p + "gdn/convolution", {g.linear_conv_kernel_dim, g.conv_channels()});
    out.norm   = b.direct(p + "gdn/norm", {g.linear_value_head_dim});
    out.output = b.parameter(p + "gdn/output", {h, v}, {p + "gdn/gated_output"});
    return out;
}

MoeWeights bind_moe(Bindings& b, const TextConfig& config, const std::string& prefix) {
    const auto& moe   = std::get<MoeConfig>(config.ffn);
    const auto p      = prefix + "moe/";
    const auto input  = prefix + "ffn_input";
    const auto h      = config.hidden_size;
    const auto ir     = moe.moe_intermediate_size;
    const auto shared = moe.shared_expert_intermediate_size;
    MoeWeights out;
    out.router       = b.parameter(p + "router", {moe.num_experts, h}, {input});
    out.shared_score = b.parameter(p + "shared_score", {1, h}, {input});
    out.experts.reserve(moe.num_experts);
    for (std::uint32_t e = 0; e < moe.num_experts; ++e) {
        const auto ep = p + "experts/" + std::to_string(e) + "/";
        out.experts.push_back({b.parameter(ep + "gate", {ir, h}, {input}),
                               b.parameter(ep + "up", {ir, h}, {input}),
                               b.parameter(ep + "down", {h, ir}, {ep + "product"})});
    }
    out.shared = {b.parameter(p + "shared/gate", {shared, h}, {input}),
                  b.parameter(p + "shared/up", {shared, h}, {input}),
                  b.parameter(p + "shared/down", {h, shared}, {p + "shared/product"})};
    return out;
}

} // namespace

BlockWeights bind_block(Bindings& b, const TextConfig& config, const std::string& p,
                        MixerKind mixer) {
    BlockWeights out;
    if (b.binder.contains(p + "input_norm")) {
        out.input_norm = b.direct(p + "input_norm", {config.hidden_size});
    }
    if (b.binder.contains(p + "post_attention_norm")) {
        out.post_attention_norm = b.direct(p + "post_attention_norm", {config.hidden_size});
    }
    const auto stream = config.residual_width();
    const auto& hc    = config.hyper_connection.value();
    const auto hyper  = [&](const std::string& prefix, bool inject) {
        HyperWeights hyper_weights;
        hyper_weights.norm = b.direct(prefix + "norm", {stream});
        hyper_weights.in_down =
            b.parameter(prefix + "in_down", {hc.lowrank, stream}, {prefix + "residual"});
        hyper_weights.in_up =
            b.parameter(prefix + "in_up", {stream, hc.lowrank}, {prefix + "hyper_lowrank"});
        if (inject) {
            hyper_weights.inject =
                b.parameter(prefix + "inject", {hc.count, stream}, {prefix + "hyper_normed"});
        }
        return hyper_weights;
    };
    out.attn_hyper = hyper(p + "attn_hyper/", true);
    out.mlp_hyper  = hyper(p + "mlp_hyper/", true);
    if (b.binder.contains(p + "ple/key")) {
        const auto& ple_config = config.ple.value();
        PleWeights ple;
        ple.key = b.parameter(p + "ple/key", {stream, config.hidden_size}, {p + "ple_input"});
        ple.value = b.parameter(p + "ple/value", {config.hidden_size, config.hidden_size},
                                {p + "ple_input"});
        ple.norm_key   = b.direct(p + "ple/norm_key", {stream});
        ple.norm_query = b.direct(p + "ple/norm_query", {stream});
        ple.norm_conv  = b.direct(p + "ple/norm_conv", {stream});
        ple.convolution =
            b.direct(p + "ple/convolution", {ple_config.conv_kernel_size, stream});
        // The hashed table is 16 heads over ~10M rows each, split into host-resident q8 shards.
        for (std::size_t s = 0;; ++s) {
            const std::string shard = p + "ple/embedding/shard_" + std::to_string(s);
            if (!b.binder.contains(shard)) { break; }
            std::uint64_t bytes = 0;
            ple.shards.push_back(b.host(shard, &bytes));
            ple.shard_bytes.push_back(bytes);
        }
        if (ple.shards.empty()) {
            throw artifact::ArtifactError(p + "ple: artifact has no hashed embedding shards");
        }
        out.ple = ple;
    }
    if (mixer == MixerKind::FullAttention) {
        out.mixer = bind_attention(b, config, p);
    } else {
        out.mixer = bind_gdn(b, config, p);
    }
    if (const auto* dense = std::get_if<DenseConfig>(&config.ffn)) {
        out.ffn = bind_dense(b, config.hidden_size, dense->intermediate_size, p);
    } else {
        out.ffn = bind_moe(b, config, p);
    }
    return out;
}

TextWeights bind_text(Bindings& b, const TextConfig& config, const LoadOptions& options) {
    TextWeights out;
    out.token_embedding =
        b.parameter("text/token_embedding", {config.vocab_size, config.hidden_size});
    std::vector<std::string> head_inputs{"text/final_hidden"};
    if (options.speculative != SpeculativeBackend::None && !options.proposal_enabled()) {
        head_inputs.push_back(std::string(options.speculative_component()) + "/final_hidden");
    }
    out.output_head = b.parameter("text/output_head", {config.vocab_size, config.hidden_size},
                                  std::move(head_inputs));
    out.final_norm  = b.binder.contains("text/final_norm")
                      ? b.direct("text/final_norm", {config.hidden_size})
                      : WeightId{};
    if (config.hyper_connection.has_value()) {
        const auto stream = config.residual_width();
        const auto& hc    = *config.hyper_connection;
        const std::string hyper_prefix = "text/hyper/mixer/";
        out.hyper.norm = b.direct(hyper_prefix + "norm", {stream});
        out.hyper.in_down = b.parameter(hyper_prefix + "in_down", {hc.lowrank, stream},
                                        {hyper_prefix + "residual"});
        out.hyper.in_up =
            b.parameter(hyper_prefix + "in_up", {stream, hc.lowrank}, {hyper_prefix + "hyper_lowrank"});
    }
    out.layers.reserve(config.num_hidden_layers);
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        out.layers.push_back(
            bind_block(b, config, "text/layers/" + std::to_string(i) + "/", config.layer_types[i]));
    }
    if (config.prism_hadamard) {
        for (const auto& [width, name] : config.prism_hadamard->signs) {
            out.hadamard_signs.emplace(width, b.direct(name, {width}));
        }
    }
    return out;
}

namespace {

QType bound_format(const Bindings& b, const PendingWeight& weight) {
    std::optional<QType> format;
    for (const auto& part : weight.reference.binding.parts) {
        const auto& object =
            std::get<artifact::TensorObject>(b.binder.reader().directory().object(part.object));
        const auto parsed = artifact::parse_format(object.format);
        if (format && *format != parsed) {
            throw artifact::ArtifactError(weight.reference.name + ": parts mix numeric formats");
        }
        format = parsed;
    }
    return format.value_or(QType::BF16);
}

} // namespace

void validate_prism_hadamard(const Bindings& b, const TextConfig& config) {
    const auto* prism = config.prism_hadamard ? &*config.prism_hadamard : nullptr;
    for (const auto& weight : b.weights) {
        const auto& name  = weight.reference.name;
        const QType format = bound_format(b, weight);
        const bool ternary = format == QType::T5_G128_FP16;
        if (ternary) {
            for (const auto& use : weight.uses) {
                if (!ops::allows_a8(use.policy)) {
                    throw artifact::ArtifactError(name + "@" + use.input +
                                                  ": t5_g128_fp16 requires an AllowA8 use");
                }
            }
        }
        std::string_view role;
        if (name.starts_with("text/layers/")) {
            const auto slash = name.find('/', std::string_view("text/layers/").size());
            role             = std::string_view(name).substr(slash + 1);
        } else if (name == "text/output_head") {
            role = "output_head";
        }
        const bool rotated = prism && (name == "text/token_embedding"
                                           ? prism->embedding_inverse
                                           : !role.empty() && prism->rotated_inputs.contains(role));
        if (ternary != rotated) {
            throw artifact::ArtifactError(
                name + (ternary ? ": ternary weight is not a prism_hadamard rotated weight"
                                : ": prism_hadamard lists this weight but it is not ternary"));
        }
        if (rotated) {
            const auto width = weight.reference.shape.at(1);
            if (!prism->signs.contains(width)) {
                throw artifact::ArtifactError(name + ": no Hadamard sign vector of width " +
                                              std::to_string(width));
            }
        }
    }
}

ProposalWeights bind_proposal(Bindings& b, const artifact::Proposal& proposal,
                              const TextConfig& target, const LoadOptions& options,
                              std::uint32_t public_tokens) {
    const auto rows = proposal.indexed ? proposal.rows : target.vocab_size;
    if (rows > std::numeric_limits<std::uint32_t>::max() ||
        (proposal.indexed && rows > public_tokens)) {
        throw artifact::ArtifactError("proposal rows exceed the output domain");
    }
    ProposalWeights out;
    out.rows = static_cast<std::uint32_t>(rows);
    out.head = b.parameter("proposal/head", {rows, target.hidden_size},
                           {std::string(options.speculative_component()) + "/final_hidden"});
    if (proposal.indexed) {
        out.token_ids = b.direct("proposal/token_ids", {rows}, QType::INT32);
        out.global_token_ids =
            b.binder.values(b.at(*out.token_ids).reference.binding, QType::INT32).integers();
        std::set<std::int32_t> unique;
        for (const auto id : out.global_token_ids) {
            if (id < 0 || std::uint32_t(id) >= public_tokens || !unique.insert(id).second) {
                throw artifact::ArtifactError(
                    "proposal token IDs must be unique and in the public domain");
            }
        }
    }
    return out;
}

} // namespace ninfer::models::qwen4_moe::loading
