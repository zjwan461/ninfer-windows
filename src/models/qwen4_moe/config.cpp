#include "models/qwen4_moe/config.h"

#include "artifact/schema.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <string>

namespace ninfer::models::qwen4_moe {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

std::string architecture(const Json& config) {
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw ArtifactError("architectures must name one implementation");
    }
    return artifact::require_id(names[0], "architecture");
}

const artifact::Component& companion(const artifact::Directory& directory, std::string_view name) {
    const auto& component = directory.component(name);
    if (component.target != "text") {
        throw ArtifactError(std::string(name) + ": target must be text");
    }
    return component;
}

AttentionConfig attention(const Json& value) {
    AttentionConfig out{dimension(value, "num_attention_heads"),
                        dimension(value, "num_key_value_heads"), dimension(value, "head_dim")};
    if (out.num_attention_heads % out.num_key_value_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    return out;
}

RopeConfig rope(const Json& value, std::uint32_t head_dim) {
    require_members(value, {"rope_theta", "partial_rotary_factor", "mrope_section"}, {},
                    "text RoPE");
    RopeConfig out;
    out.rope_theta            = positive_float(value, "rope_theta");
    out.partial_rotary_factor = positive_float(value, "partial_rotary_factor");
    if (out.partial_rotary_factor > 1) { throw ArtifactError("partial_rotary_factor exceeds one"); }
    out.rotary_dim = static_cast<std::uint32_t>(double(head_dim) * out.partial_rotary_factor);
    if (!out.rotary_dim || out.rotary_dim % 2) {
        throw ArtifactError("rotary dimension must be positive and even");
    }
    const auto& sections = value.at("mrope_section");
    if (!sections.is_array() || sections.size() != 3) {
        throw ArtifactError("MRoPE requires three sections");
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        out.mrope_section[i] = integer(sections[i], "MRoPE section", false);
        sum += out.mrope_section[i];
    }
    if (sum != out.rotary_dim / 2) {
        throw ArtifactError("MRoPE sections differ from the rotary width");
    }
    std::array<std::uint32_t, 3> counts{};
    for (std::uint32_t pair = 0; pair < out.rotary_dim / 2; ++pair) {
        const std::uint8_t axis = pair % 3 == 1 && pair < 3ULL * out.mrope_section[1]   ? 1
                                  : pair % 3 == 2 && pair < 3ULL * out.mrope_section[2] ? 2
                                                                                        : 0;
        out.pair_axes.push_back(axis);
        ++counts[axis];
    }
    if (counts != out.mrope_section) {
        throw ArtifactError("MRoPE sections exceed interleaved axis ranges");
    }
    return out;
}

PrismHadamardConfig prism_hadamard(const Json& value) {
    require_members(value,
                    {"version", "transform", "block_size", "sign_mode", "sign_widths", "signs",
                     "rotated_inputs", "embedding_inverse"},
                    {}, "prism_hadamard");
    if (value.at("version") != 1 || value.at("transform") != "normalized-sylvester-walsh-hadamard" ||
        value.at("sign_mode") != "explicit" ||
        value.at("block_size") != PrismHadamardConfig::kBlockSize) {
        throw ArtifactError("prism_hadamard: unsupported version, transform, sign mode or block");
    }
    if (!value.at("embedding_inverse").is_boolean()) {
        throw ArtifactError("prism_hadamard: embedding_inverse must be boolean");
    }
    PrismHadamardConfig out;
    out.embedding_inverse = value.at("embedding_inverse").get<bool>();
    const auto& widths = value.at("sign_widths");
    const auto& signs  = value.at("signs");
    if (!widths.is_array() || widths.empty() || !signs.is_object() ||
        signs.size() != widths.size()) {
        throw ArtifactError("prism_hadamard: every sign width needs one sign parameter");
    }
    for (const auto& item : widths) {
        const auto width = artifact::require_u64(item, "prism_hadamard sign width", true);
        const auto key   = std::to_string(width);
        if (width % PrismHadamardConfig::kBlockSize || !signs.contains(key) ||
            !signs.at(key).is_string() ||
            !out.signs.emplace(width, signs.at(key).get<std::string>()).second) {
            throw ArtifactError("prism_hadamard: invalid or duplicate sign width " + key);
        }
    }
    static const std::set<std::string_view> kProjections = {
        "attention/query", "attention/key",  "attention/gate", "attention/value",
        "attention/output", "gdn/query",     "gdn/key",        "gdn/value",
        "gdn/z",            "gdn/output",    "mlp/gate",       "mlp/up",
        "mlp/down",         "output_head"};
    const auto& rotated = value.at("rotated_inputs");
    if (!rotated.is_array() || rotated.empty()) {
        throw ArtifactError("prism_hadamard: rotated_inputs must list projections");
    }
    for (const auto& item : rotated) {
        if (!item.is_string() || !kProjections.contains(item.get<std::string>()) ||
            !out.rotated_inputs.insert(item.get<std::string>()).second) {
            throw ArtifactError("prism_hadamard: unknown or repeated rotated input");
        }
    }
    return out;
}

OutputGate output_gate(const Json& value) {
    const auto name = artifact::require_id(value, "output_gate_type");
    if (name == "sigmoid") { return OutputGate::Sigmoid; }
    if (name == "silu") { return OutputGate::Silu; }
    throw ArtifactError("unknown GDN output gate");
}

// Multipliers exceed the exact integer range of a JSON number reader on some platforms, so the
// converter stores them as "0x..." strings. Everything else fits comfortably in 64 bits.
[[nodiscard]] std::uint64_t hex_word(const Json& value, std::string_view label) {
    if (!value.is_string()) { throw ArtifactError(std::string(label) + " must be a hex string"); }
    const auto& text = value.get_ref<const std::string&>();
    if (text.size() < 3 || text[0] != '0' || (text[1] != 'x' && text[1] != 'X')) {
        throw ArtifactError(std::string(label) + " must be a 0x-prefixed hex string");
    }
    std::uint64_t out = 0;
    for (std::size_t i = 2; i < text.size(); ++i) {
        const char c = text[i];
        int dig      = -1;
        if (c >= '0' && c <= '9') {
            dig = c - '0';
        } else if (c >= 'a' && c <= 'f') {
            dig = c - 'a' + 10;
        } else if (c >= 'A' && c <= 'F') {
            dig = c - 'A' + 10;
        }
        if (dig < 0) { throw ArtifactError(std::string(label) + " is not hexadecimal"); }
        out = out * 16 + static_cast<std::uint64_t>(dig);
    }
    return out;
}

PleConfig ple(const Json& value, std::uint32_t num_hidden_layers,
              const std::vector<MixerKind>& layer_types) {
    require_members(value,
                    {"layers", "ngram_size", "heads_per_ngram", "vocab_size_base",
                     "vocab_divisible_by", "split_parts", "conv_kernel_size", "embed_dim",
                     "eos_token_id", "hashing"},
                    {}, "PLE config");
    PleConfig out;
    out.ngram_size         = dimension(value, "ngram_size");
    out.heads_per_ngram    = dimension(value, "heads_per_ngram");
    out.vocab_size_base    = artifact::require_u64(value.at("vocab_size_base"), "PLE vocab base", true);
    out.vocab_divisible_by = dimension(value, "vocab_divisible_by");
    out.split_parts        = dimension(value, "split_parts");
    out.conv_kernel_size   = dimension(value, "conv_kernel_size");
    out.embed_dim          = dimension(value, "embed_dim");
    out.eos_token_id       = dimension(value, "eos_token_id");
    if (out.ngram_size < 2 || out.heads_per_ngram == 0 || out.vocab_size_base == 0 ||
        out.conv_kernel_size == 0 || out.split_parts == 0 || out.vocab_divisible_by == 0) {
        throw ArtifactError("PLE geometry must be positive");
    }
    if (out.heads() == 0 || out.embed_dim % out.heads()) {
        throw ArtifactError("PLE embed width must split into whole n-gram heads");
    }
    const auto& layers = value.at("layers");
    if (!layers.is_array() || layers.empty()) {
        throw ArtifactError("PLE must run on at least one text layer");
    }
    for (const auto& item : layers) {
        if (!item.is_number_unsigned()) { throw ArtifactError("PLE layer ids must be unsigned"); }
        const std::uint64_t layer = item.get<std::uint64_t>();
        if (layer >= num_hidden_layers || layer_types.at(layer) != MixerKind::LinearAttention) {
            throw ArtifactError("PLE layer must be a linear-attention layer");
        }
        out.layers.push_back(static_cast<std::uint32_t>(layer));
    }
    const auto& hashing = value.at("hashing");
    require_members(hashing, {"multipliers", "offsets", "vocab_sizes"}, {}, "PLE hashing");
    const auto& multipliers = hashing.at("multipliers");
    if (!multipliers.is_array() || multipliers.size() != out.ngram_size) {
        throw ArtifactError("PLE hashing needs one multiplier per n-gram order");
    }
    for (const auto& item : multipliers) {
        out.multipliers.push_back(hex_word(item, "PLE multiplier"));
    }
    const auto& offsets = hashing.at("offsets");
    const auto& sizes   = hashing.at("vocab_sizes");
    if (!offsets.is_array() || !sizes.is_array() || offsets.size() != out.heads() ||
        sizes.size() != out.heads()) {
        throw ArtifactError("PLE hashing needs one offset and one vocabulary per head");
    }
    std::uint64_t previous = 0;
    for (std::size_t head = 0; head < sizes.size(); ++head) {
        if (!offsets.at(head).is_number_unsigned() || !sizes.at(head).is_number_unsigned()) {
            throw ArtifactError("PLE head tables must be unsigned");
        }
        const auto offset = offsets.at(head).get<std::uint64_t>();
        const auto size   = sizes.at(head).get<std::uint64_t>();
        if (size == 0 || (head != 0 && offset < previous)) {
            throw ArtifactError("PLE head tables must be non-empty and ordered");
        }
        previous = offset + size;
        out.head_offsets.push_back(offset);
        out.head_vocab_sizes.push_back(size);
    }
    const std::uint64_t rows    = artifact::checked_add(previous, 0, "PLE table rows");
    const std::uint64_t padded  = (rows + out.vocab_divisible_by - 1) / out.vocab_divisible_by *
                                 out.vocab_divisible_by;
    if (padded % out.split_parts != 0) {
        throw ArtifactError("PLE table does not split into whole shards");
    }
    return out;
}

TextConfig text(const Json& value, bool mtp) {
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types",
         "hc_count", "hc_lowrank", "indexer_budget", "indexer_compress_ratio", "indexer_head_dim",
         "indexer_kv_heads", "indexer_n_heads", "output_gate_type", "ple"},
        {"num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters",
         "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
         "linear_value_head_dim", "linear_conv_kernel_dim", "intermediate_size", "num_experts",
         "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
         "prism_hadamard", "mtp"},
        "text config");
    TextConfig out;
    out.architecture = resolve_architecture(
        architecture(value), artifact::require_id(value.at("model_type"), "model_type"));
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (!value.at("tie_word_embeddings").is_boolean()) {
        throw ArtifactError("tie_word_embeddings must be boolean");
    }
    out.tie_word_embeddings = value.at("tie_word_embeddings").get<bool>();
    const auto& layers      = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(MixerKind::FullAttention);
            out.compact_layer_indices.push_back(out.full_attention_layers++);
        } else if (layer == "linear_attention") {
            out.layer_types.push_back(MixerKind::LinearAttention);
            out.compact_layer_indices.push_back(out.linear_attention_layers++);
        } else {
            throw ArtifactError("unknown text layer_type");
        }
    }
    if (out.full_attention_layers || mtp || value.contains("head_dim") ||
        value.contains("rope_parameters") || value.contains("num_attention_heads") ||
        value.contains("num_key_value_heads")) {
        out.attention       = attention(value);
        out.rope_parameters = rope(value.at("rope_parameters"), out.attention->head_dim);
    }
    if (out.linear_attention_layers || value.contains("linear_num_key_heads") ||
        value.contains("linear_key_head_dim") || value.contains("linear_num_value_heads") ||
        value.contains("linear_value_head_dim") || value.contains("linear_conv_kernel_dim")) {
        GdnConfig gdn{
            dimension(value, "linear_num_key_heads"), dimension(value, "linear_key_head_dim"),
            dimension(value, "linear_num_value_heads"), dimension(value, "linear_value_head_dim"),
            dimension(value, "linear_conv_kernel_dim")};
        if (gdn.linear_num_value_heads % gdn.linear_num_key_heads) {
            throw ArtifactError("GDN value heads must be divisible by key heads");
        }
        (void)gdn.conv_channels();
        out.gdn = gdn;
    }
    if (out.architecture != Architecture::Qwen4Moe) {
        throw ArtifactError("Qwen4 model tree requires the Qwen4Moe architecture");
    }
    if (value.contains("intermediate_size")) {
        throw ArtifactError("MoE config carries Dense FFN width");
    }
    MoeConfig moe{dimension(value, "num_experts"), dimension(value, "num_experts_per_tok"),
                  dimension(value, "moe_intermediate_size"),
                  dimension(value, "shared_expert_intermediate_size")};
    if (moe.num_experts_per_tok > moe.num_experts) {
        throw ArtifactError("selected experts exceed expert count");
    }
    out.ffn = moe;
    if (value.contains("prism_hadamard")) {
        out.prism_hadamard = prism_hadamard(value.at("prism_hadamard"));
    }
    out.hyper_connection =
        HyperConnectionConfig{dimension(value, "hc_count"), dimension(value, "hc_lowrank")};
    if (out.hyper_connection->count < 1 || out.hyper_connection->lowrank == 0 ||
        out.hyper_connection->stream_width(out.hidden_size) > 1U << 20) {
        throw ArtifactError("hyper connection geometry is invalid");
    }
    if (out.full_attention_layers == 0) {
        throw ArtifactError("Qwen4 requires full-attention layers for the sparse indexer");
    }
    out.qsa = QsaConfig{dimension(value, "indexer_budget"),
                        dimension(value, "indexer_compress_ratio"),
                        dimension(value, "indexer_head_dim"),
                        dimension(value, "indexer_kv_heads"),
                        dimension(value, "indexer_n_heads")};
    if (out.qsa->group_size == 0 || out.qsa->budget < out.qsa->group_size ||
        out.qsa->budget % out.qsa->group_size || out.qsa->head_dim % 2 == 1 ||
        out.qsa->kv_heads == 0 || out.qsa->query_heads == 0) {
        throw ArtifactError("sparse indexer geometry is invalid");
    }
    if (!out.attention) { throw ArtifactError("Qwen4 sparse indexer needs the attention config"); }
    out.gdn_output_gate = output_gate(value.at("output_gate_type"));
    out.ple             = ple(value.at("ple"), out.num_hidden_layers, out.layer_types);
    return out;
}

VisionConfig vision(const Json& value) {
    require_members(value,
                    {"model_type", "depth", "hidden_size", "intermediate_size", "num_heads",
                     "patch_size", "temporal_patch_size", "spatial_merge_size",
                     "num_position_embeddings"},
                    {}, "vision config");
    if (value.at("model_type") != "qwen4_moe_vision" &&
        value.at("model_type") != "qwen4_moe_moe_vision") {
        throw ArtifactError("unknown Vision model_type");
    }
    VisionConfig out;
    out.depth                   = dimension(value, "depth");
    out.hidden_size             = dimension(value, "hidden_size");
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_heads               = dimension(value, "num_heads");
    out.patch_size              = dimension(value, "patch_size");
    out.temporal_patch_size     = dimension(value, "temporal_patch_size");
    out.spatial_merge_size      = dimension(value, "spatial_merge_size");
    out.num_position_embeddings = dimension(value, "num_position_embeddings");
    out.position_grid_side =
        static_cast<std::uint32_t>(std::sqrt(double(out.num_position_embeddings)));
    if (out.hidden_size % out.num_heads || (out.hidden_size / out.num_heads) % 4 ||
        std::uint64_t(out.position_grid_side) * out.position_grid_side !=
            out.num_position_embeddings) {
        throw ArtifactError("invalid Vision head or square position geometry");
    }
    (void)out.patch_width();
    (void)out.merger_width();
    return out;
}

DraftConfig draft(const Json& value, const TextConfig& target, DraftBackend backend) {
    require_members(value,
                    {"architectures", "model_type", "intermediate_size", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "num_hidden_layers",
                     "max_position_embeddings", "rms_norm_eps", "rope_parameters", "layer_types",
                     "dflash_config"},
                    {"sliding_window"}, "draft config");
    const char* expected_architecture = backend == DraftBackend::DFlash2 ? "DFlash2DraftModel"
                                        : "DFlashDraftModel";
    if (architecture(value) != expected_architecture || value.at("model_type") != "qwen3") {
        throw ArtifactError("draft architecture/model_type mismatch");
    }
    DraftConfig out;
    out.attention = attention(value);
    if (out.attention.head_dim % 2) { throw ArtifactError("draft head dimension must be even"); }
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    require_members(value.at("rope_parameters"), {"rope_theta"}, {}, "draft RoPE");
    out.rope_theta     = positive_float(value.at("rope_parameters"), "rope_theta");
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("draft layer_types length mismatch");
    }
    bool sliding = false;
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(DraftAttentionKind::FullAttention);
        } else if (layer == "sliding_attention") {
            out.layer_types.push_back(DraftAttentionKind::SlidingAttention);
            sliding = true;
        } else {
            throw ArtifactError("unknown draft layer_type");
        }
    }
    if (sliding || value.contains("sliding_window")) {
        out.sliding_window = dimension(value, "sliding_window");
    }
    const auto& config = value.at("dflash_config");
    if (backend == DraftBackend::DFlash2) {
        require_members(config,
                        {"target_layer_ids", "mask_token_id", "conv_kernel_size", "conv_group_size",
                         "selector_rank", "selector_top_k"},
                        {}, "DFlash2 config");
    } else if (backend == DraftBackend::DSpine) {
        require_members(config,
                        {"target_layer_ids", "mask_token_id", "draft_block_causal", "block_size",
                         "code_bridge"},
                        {}, "DSpine config");
        // DSpine serves the causal draft-block forward; the sglang contract keeps every draft
        // layer on the native sliding window, and the attention Op registers 2048/4096/8192.
        if (config.at("draft_block_causal") != true) {
            throw ArtifactError("DSpine requires draft_block_causal");
        }
        if (out.layer_types.size() != out.num_hidden_layers ||
            out.local_layer_count() != out.num_hidden_layers) {
            throw ArtifactError("DSpine requires every draft layer to be sliding_attention");
        }
        if (!out.sliding_window ||
            (*out.sliding_window != 2048 && *out.sliding_window != 4096 &&
             *out.sliding_window != 8192)) {
            throw ArtifactError("DSpine sliding window must be 2048, 4096 or 8192");
        }
        DSpineConfig dspine;
        dspine.block_size = dimension(config, "block_size");
        if (dspine.block_size < 2 || dspine.block_size > 16) {
            // The decode frame and the proposal geometry carry at most fifteen drafts.
            throw ArtifactError("DSpine block size must be in [2,16]");
        }
        const auto& bridge = config.at("code_bridge");
        require_members(bridge, {"code_size", "rank", "eps", "feature_layers", "head_topk"},
                        {"kappa"}, "DSpine code bridge");
        dspine.bridge.code_size = dimension(bridge, "code_size");
        dspine.bridge.rank      = dimension(bridge, "rank");
        dspine.bridge.eps       = positive_float(bridge, "eps");
        if (dspine.bridge.eps >= 1) {
            throw ArtifactError("DSpine code bridge epsilon must be in (0,1)");
        }
        if (bridge.contains("kappa")) {
            dspine.bridge.kappa     = positive_float(bridge, "kappa");
            dspine.bridge.has_kappa = true;
        }
        dspine.bridge.head_topk = dimension(bridge, "head_topk");
        // The sparse acceptance Op and the candidate ring are sixteen wide; a narrower or wider
        // refinement width would need its own acceptance profile.
        if (dspine.bridge.head_topk != 16) {
            throw ArtifactError("DSpine head_topk must be 16");
        }
        const auto& writes = bridge.at("feature_layers");
        if (!writes.is_array() || writes.size() != out.num_hidden_layers) {
            throw ArtifactError("DSpine feature_layers must cover every draft layer");
        }
        for (std::size_t i = 0; i < writes.size(); ++i) {
            if (integer(writes[i], "DSpine feature layer", false) != i) {
                throw ArtifactError("DSpine feature_layers must be 0..layers-1");
            }
        }
        out.dspine = dspine;
    } else {
        require_members(config, {"target_layer_ids", "mask_token_id"}, {}, "DFlash config");
    }
    const auto& taps = config.at("target_layer_ids");
    if (!taps.is_array() || taps.empty()) {
        throw ArtifactError("target_layer_ids must be nonempty");
    }
    std::set<std::uint32_t> unique;
    for (const auto& tap : taps) {
        const auto index = integer(tap, "target layer index", false);
        if (index >= target.num_hidden_layers || !unique.insert(index).second) {
            throw ArtifactError("invalid target layer index");
        }
        out.target_layer_ids.push_back(index);
    }
    out.mask_token_id = integer(config.at("mask_token_id"), "mask token", false);
    if (out.mask_token_id >= target.vocab_size) {
        throw ArtifactError("mask token exceeds target embedding rows");
    }
    if (backend == DraftBackend::DFlash2) {
        DFlash2Config extra{
            dimension(config, "conv_kernel_size"), dimension(config, "conv_group_size"),
            dimension(config, "selector_rank"), dimension(config, "selector_top_k")};
        if (target.hidden_size % extra.conv_group_size) {
            throw ArtifactError("DFlash2 conv group does not divide hidden width");
        }
        out.dflash2 = extra;
    }
    return out;
}

} // namespace

std::uint64_t GdnConfig::conv_channels() const {
    return artifact::checked_add(artifact::checked_mul(2, key_width(), "GDN key width"),
                                 value_width(), "GDN convolution channels");
}

std::uint64_t VisionConfig::patch_width() const {
    return artifact::checked_mul(artifact::checked_mul(3, temporal_patch_size, "patch channels"),
                                 std::uint64_t(patch_size) * patch_size, "patch width");
}

std::uint64_t VisionConfig::merger_width() const {
    return artifact::checked_mul(std::uint64_t(spatial_merge_size) * spatial_merge_size,
                                 hidden_size, "merger width");
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.purpose == EnginePurpose::CausalScoring &&
            (options.vision || options.speculative != SpeculativeBackend::None)) {
            throw ArtifactError("CausalScoring loads the Text backbone only");
        }
        if (options.speculative != SpeculativeBackend::None &&
            options.speculative_component().empty()) {
            throw ArtifactError("unknown speculative backend");
        }
        if (options.proposal_head != ProposalHead::Full &&
            options.proposal_head != ProposalHead::Optimized) {
            throw ArtifactError("unknown proposal head selection");
        }
        Config out;
        out.mtp  = options.speculative == SpeculativeBackend::Mtp;
        out.text = text(directory.component("text").config, out.mtp);
        if (options.vision) { out.vision = vision(companion(directory, "vision").config); }
        if (out.mtp) {
            const auto& config = companion(directory, "mtp").config;
            require_members(config, {"architectures"}, {}, "MTP config");
            const char* expected_mtp =
                out.text.architecture == Architecture::Qwen3_5Moe   ? "Qwen3_5MoeMTP"
                : out.text.architecture == Architecture::Qwen4Moe ? "Qwen4MoeMTP"
                                                                  : "Qwen3_5MTP";
            if (architecture(config) != expected_mtp) {
                throw ArtifactError("MTP architecture differs from target mathematics");
            }
        }
        if (options.speculative == SpeculativeBackend::DFlash ||
            options.speculative == SpeculativeBackend::DFlash2 ||
            options.speculative == SpeculativeBackend::DSpine) {
            const DraftBackend backend = options.speculative == SpeculativeBackend::DFlash2
                                             ? DraftBackend::DFlash2
                                         : options.speculative == SpeculativeBackend::DSpine
                                             ? DraftBackend::DSpine
                                             : DraftBackend::DFlash;
            out.draft = draft(companion(directory, options.speculative_component()).config,
                              out.text, backend);
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Qwen4 config: ") + error.what());
    }
}

} // namespace ninfer::models::qwen4_moe
