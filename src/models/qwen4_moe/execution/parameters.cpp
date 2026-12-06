#include "models/qwen4_moe/execution/parameters.h"

#include "core/weight_view.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen4_moe::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

class Prepare {
public:
    explicit Prepare(const Model& model) : model_(model) {}

    LinearParameters linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    LinearParameters linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) {
                throw std::invalid_argument("direct parameter exceeds Tensor rank");
            }
            std::array<std::int32_t, 4> axes{1, 1, 1, 1};
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                const auto extent = view.shape[view.shape.size() - 1 - i];
                if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
                    throw std::invalid_argument("direct parameter exceeds Tensor extent");
                }
                axes[i] = static_cast<std::int32_t>(extent);
            }
            return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
        });
    }

    // A t5 projection is stored in the Prism-rotated basis: attach the sign vector of its input
    // width so the projection rotates its (primal) input itself.
    void rotate(Weight& weight) const {
        if (weight.qtype != QType::T5_G128_FP16) { return; }
        const auto& signs = model_.weights().text.hadamard_signs;
        const auto found  = signs.find(static_cast<std::uint64_t>(weight.k));
        if (found == signs.end()) {
            throw std::invalid_argument("t5 projection has no Hadamard sign vector of its width");
        }
        weight.input_signs = tensor(found->second).data;
    }

    void rotate(ops::ProjectionWeights& projection) const {
        if (auto* single = std::get_if<LinearParameters>(&projection)) { rotate(single->weight); }
    }

    DenseParameters dense(const DenseWeights& w) const {
        DenseParameters out;
        auto gate_up = with_context(model_.weight(w.gate).name, [&] {
            return ops::prepare_linear_swiglu_weight(model_.input(w.gate), model_.input(w.up));
        });
        if (auto* single = std::get_if<ops::SingleProjectionWeight>(&gate_up)) {
            out.gate_up = *single;
        } else {
            out.gate_up_parts = std::get<ops::PartProjectionWeights>(gate_up);
        }
        out.down = linear(w.down);
        rotate(out.gate_up.weight);
        rotate(out.down.weight);
        return out;
    }

    FfnParameters ffn(const BlockWeights& w) const {
        if (const auto* d = std::get_if<DenseWeights>(&w.ffn)) { return dense(*d); }
        const auto& moe = std::get<MoeWeights>(w.ffn);
        if (std::get<MoeConfig>(model_.config().text.ffn).num_experts_per_tok != 8) {
            throw std::invalid_argument("SparseMoe implements top-8 routing");
        }
        std::vector<ops::WeightInput> gate_up, down;
        gate_up.reserve(2 * moe.experts.size());
        down.reserve(moe.experts.size());
        for (const auto& expert : moe.experts) {
            gate_up.push_back(model_.input(expert.gate));
            gate_up.push_back(model_.input(expert.up));
            down.push_back(model_.input(expert.down));
        }
        return with_context(model_.weight(moe.router).name, [&] {
            return ops::prepare_sparse_moe_weights(
                model_.input(moe.router), model_.input(moe.shared_score), gate_up, down,
                model_.input(moe.shared.gate), model_.input(moe.shared.up),
                model_.input(moe.shared.down));
        });
    }

    HyperConnectionParameters hyper(const HyperWeights& w) const {
        HyperConnectionParameters out;
        out.norm    = tensor(w.norm);
        out.in_down = linear(w.in_down);
        out.in_up   = linear(w.in_up);
        if (w.inject != WeightId{}) { out.inject = linear(w.inject); }
        return out;
    }

    PleParameters ple(const PleWeights& w) const {
        PleParameters out;
        out.key         = linear(w.key);
        out.value       = linear(w.value);
        out.norm_key    = tensor(w.norm_key);
        out.norm_query  = tensor(w.norm_query);
        out.norm_conv   = tensor(w.norm_conv);
        out.convolution = tensor(w.convolution);
        out.shards.reserve(w.shards.size());
        out.head_offsets = model_.config().text.ple->head_offsets;
        out.shard_bytes  = w.shard_bytes;
        if (out.shard_bytes.size() != w.shards.size()) {
            throw std::invalid_argument("ple: host shard byte sizes are inconsistent");
        }
        for (const WeightId shard : w.shards) {
            const auto& bound = model_.weight(shard);
            out.shards.push_back(with_context(bound.name, [&] { return native_weight(bound.view); }));
            const Weight& table = out.shards.back();
            const bool q8   = table.qtype == QType::Q8_G32_FP16 &&
                            table.layout == QuantLayout::RowSplit;
            const bool bf16 = table.qtype == QType::BF16;
            if (!q8 && !bf16) {
                throw std::invalid_argument(bound.name + ": host shard must be q8 RowSplit or bf16");
            }
            if (out.shards.back().n <= 0 || out.shards.back().k <= 0) {
                throw std::invalid_argument(bound.name + ": host shard has no rows");
            }
            if (out.shard_rows == 0) {
                out.shard_rows  = out.shards.back().n;
                out.shard_width = out.shards.back().k;
            } else if (out.shards.back().n != out.shard_rows ||
                       out.shards.back().k != out.shard_width) {
                throw std::invalid_argument(bound.name + ": host shards must share one shape");
            }
        }
        return out;
    }

    BlockParameters block(const BlockWeights& w) const {
        BlockParameters out;
        if (w.input_norm != WeightId{}) { out.input_norm = tensor(w.input_norm); }
        if (w.post_attention_norm != WeightId{}) {
            out.post_attention_norm = tensor(w.post_attention_norm);
        }
        out.attn_hyper = hyper(w.attn_hyper);
        out.mlp_hyper  = hyper(w.mlp_hyper);
        if (w.ple) { out.ple = ple(*w.ple); }
        out.ffn                 = ffn(w);
        if (const auto* a = std::get_if<AttentionWeights>(&w.mixer)) {
            AttentionParameters attention{
                ops::prepare_attn_input_proj_weights(model_.input(a->query), model_.input(a->key),
                                                     model_.input(a->gate), model_.input(a->value)),
                tensor(a->query_norm), tensor(a->key_norm), linear(a->output), std::nullopt};
            if (a->indexer_query != WeightId{}) {
                attention.indexer =
                    IndexerParameters{linear(a->indexer_query), linear(a->indexer_key),
                                      tensor(a->indexer_query_norm),
                                      tensor(a->indexer_key_norm)};
            }
            out.mixer                     = std::move(attention);
            auto& prepared                = std::get<AttentionParameters>(out.mixer);
            rotate(prepared.projection);
            rotate(prepared.output.weight);
            out.projection_prefetch       = prefetch(prepared.projection, a->query);
        } else {
            const auto& g = std::get<GdnWeights>(w.mixer);
            out.mixer     = GdnParameters{
                ops::prepare_gdn_input_proj_weights(model_.input(g.query), model_.input(g.key),
                                                        model_.input(g.value), model_.input(g.z)),
                ops::prepare_gdn_gating_proj_weights(model_.input(g.a_projection),
                                                         model_.input(g.b_projection)),
                tensor(g.a_log),
                tensor(g.dt_bias),
                tensor(g.convolution),
                tensor(g.norm),
                linear(g.output)};
            auto& gdn               = std::get<GdnParameters>(out.mixer);
            rotate(gdn.projection);
            rotate(gdn.output.weight);
            out.projection_prefetch = prefetch(gdn.projection, g.query);
        }
        return out;
    }

    ops::SparseMoeHints prefetch(const ops::ProjectionWeights& projection, WeightId query) const {
        const Weight* weight = nullptr;
        if (const auto* single = std::get_if<LinearParameters>(&projection)) {
            weight = &single->weight;
        } else if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&projection)) {
            weight = &pair->first;
        } else {
            // Mixed-format parts: hint the first part's rows; the rest are read by their own
            // products, and a prefetch hint only decides what the runtime warms first.
            const auto& parts = std::get<ops::PartProjectionWeights>(projection);
            if (parts.parts.empty()) { return {}; }
            weight = &parts.parts.front().weight;
        }
        const auto& geometry = model_.weight(query).view.parts.front().parent->geometry;
        const auto row_bytes = geometry.layout == QuantLayout::Contiguous
                                   ? std::uint64_t(weight->k) * dtype_size(DType::BF16)
                                   : geometry.code_bytes_per_row;
        return {weight->qdata, static_cast<std::size_t>(row_bytes * weight->n)};
    }

    MtpParameters mtp(const MtpWeights& w) const {
        const auto& a = std::get<AttentionWeights>(w.layer.mixer);
        const std::array inputs{model_.input(a.query), model_.input(a.key), model_.input(a.gate),
                                model_.input(a.value)};
        MtpParameters out;
        if (w.fc_embedding != WeightId{}) {
            out.fc_embedding   = linear(w.fc_embedding);
            out.fc_hidden      = linear(w.fc_hidden);
            out.hyper          = hyper(w.hyper);
            out.attn_hyper     = hyper(w.layer.attn_hyper);
            out.mlp_hyper      = hyper(w.layer.mlp_hyper);
            out.embedding_norm = tensor(w.embedding_norm);
            out.hidden_norm    = tensor(w.hidden_norm);
        } else {
            out.input_projection = linear(w.input_projection);
            out.embedding_norm   = tensor(w.embedding_norm);
            out.hidden_norm      = tensor(w.hidden_norm);
            out.input_norm       = tensor(w.layer.input_norm);
            out.post_attention_norm = tensor(w.layer.post_attention_norm);
            out.final_norm          = tensor(w.final_norm);
        }
        // The recipe stores the four row banks in one parent or, in the mixed Q4/Q5 form, in a
        // query/key parent and a gate/value parent.
        const auto* parent = model_.weight(a.query).view.parts.front().parent;
        const bool one_parent = std::ranges::all_of(inputs, [&](const ops::WeightInput& input) {
            return std::ranges::all_of(input.weight.parts,
                                       [&](const auto& part) { return part.parent == parent; });
        });
        if (one_parent) {
            out.projection.complete = ops::prepare_linear_weight(inputs);
        } else {
            out.projection.complete = ops::prepare_attn_input_proj_weights(
                inputs[0], inputs[1], inputs[2], inputs[3]);
        }
        if (a.gate != WeightId{}) {
            out.projection.rows = {linear(a.query), linear(a.key), linear(a.gate), linear(a.value)};
        }
        out.query_norm  = tensor(a.query_norm);
        out.key_norm    = tensor(a.key_norm);
        out.output      = linear(a.output);
        out.ffn         = ffn(w.layer);
        out.output_head = linear(w.output_head_use);
        rotate(out.output_head.weight);
        return out;
    }

    NormParameters norm(const NormWeights& w) const { return {tensor(w.weight), tensor(w.bias)}; }

    std::optional<Tensor> joined_bias(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const auto id : ids) {
            const auto& input = model_.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    return std::nullopt;
                }
                view.parts.push_back(part);
            }
        }
        if (count > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Vision bias exceeds Tensor extent");
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    }

    VisionParameters vision(const VisionWeights& w) const {
        VisionParameters out;
        out.patch_embedding      = linear(w.patch_embedding);
        out.patch_embedding_bias = tensor(w.patch_embedding_bias);
        out.position_embedding   = tensor(w.position_embedding);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("vision/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const std::array qkv{model_.input(layer.query), model_.input(layer.key),
                                     model_.input(layer.value)};
                const std::array ids{layer.query_bias, layer.key_bias, layer.value_bias};
                const auto bias = joined_bias(ids);
                if (!bias) {
                    throw std::invalid_argument(
                        "Vision QKV bias: this fixed call requires a contiguous bias bank");
                }
                return VisionBlockParameters{norm(layer.norm1),
                                             norm(layer.norm2),
                                             ops::prepare_linear_weight(qkv),
                                             *bias,
                                             linear(layer.output),
                                             linear(layer.fc1),
                                             linear(layer.fc2),
                                             tensor(layer.output_bias),
                                             tensor(layer.fc1_bias),
                                             tensor(layer.fc2_bias)};
            }));
        }
        out.merger_norm     = norm(w.merger_norm);
        out.merger_fc1      = linear(w.merger_fc1);
        out.merger_fc2      = linear(w.merger_fc2);
        out.merger_fc1_bias = tensor(w.merger_fc1_bias);
        out.merger_fc2_bias = tensor(w.merger_fc2_bias);
        return out;
    }

    DynamicConvParameters convolution(const DynamicConvWeights& w) const {
        return {tensor(w.base_kernel), linear(w.kernel_projection)};
    }

    DraftParameters draft(const DraftWeights& w) const {
        DraftParameters out;
        out.feature_projection = linear(w.feature_projection);
        out.context_norm       = tensor(w.context_norm);
        out.final_norm         = tensor(w.final_norm);
        out.output_head = linear(w.output_head_use);
        rotate(out.output_head.weight);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context(
                std::string(model_.options().speculative_component()) + "/layers/" +
                    std::to_string(i),
                [&] {
                    const auto& layer = w.layers[i];
                    const auto& a     = layer.attention;
                    DraftBlockParameters result;
                    result.input_norm          = tensor(layer.input_norm);
                    result.post_attention_norm = tensor(layer.post_attention_norm);
                    result.query_key_value     = ops::prepare_attn_input_proj_weights(
                        model_.input(a.query), model_.input(a.key), model_.input(a.value));
                    result.context_key   = linear(a.context_key);
                    result.context_value = linear(a.context_value);
                    result.query_norm    = tensor(a.query_norm);
                    result.key_norm      = tensor(a.key_norm);
                    result.output        = linear(a.output);
                    result.mlp           = dense(layer.mlp);
                    if (layer.attention_conv) {
                        result.attention_conv = convolution(*layer.attention_conv);
                    }
                    if (layer.mlp_conv) { result.mlp_conv = convolution(*layer.mlp_conv); }
                    if (layer.bridge) {
                        result.bridge = DraftBridgeParameters{tensor(layer.bridge->read),
                                                              tensor(layer.bridge->write)};
                    }
                    return result;
                }));
        }
        if (w.selector) {
            out.selector = SelectorParameters{linear(w.selector->hidden_projection),
                                              tensor(w.selector->predecessor_codebook),
                                              tensor(w.selector->successor_codebook)};
        }
        if (w.dspine) {
            const auto& bridge = *w.dspine;
            out.dspine         = DSpineBridgeParameters{
                tensor(bridge.codebook), tensor(bridge.gate), tensor(bridge.gate_bias),
                tensor(bridge.predecessor), tensor(bridge.value), tensor(bridge.final_read)};
        }
        return out;
    }

private:
    const Model& model_;
};

} // namespace

Parameters::Parameters(const Model& source) : model(source) {
    const Prepare prepare(model);
    const auto& w        = model.weights();
    text.token_embedding = native_weight(model.weight(w.text.token_embedding).view);
    prepare.rotate(text.token_embedding);
    text.output_head     = prepare.linear(w.text.output_head_use);
    prepare.rotate(text.output_head.weight);
    if (w.text.final_norm != WeightId{}) {
        text.final_norm = prepare.tensor(w.text.final_norm);
    }
    if (w.text.hyper.norm != WeightId{}) { text.hyper = prepare.hyper(w.text.hyper); }
    text.layers.reserve(w.text.layers.size());
    for (std::size_t i = 0; i < w.text.layers.size(); ++i) {
        text.layers.push_back(with_context("text/layers/" + std::to_string(i),
                                           [&] { return prepare.block(w.text.layers[i]); }));
    }
    if (w.mtp) {
        mtp = with_context("mtp", [&] { return prepare.mtp(*w.mtp); });
    }
    if (w.vision) {
        vision = with_context("vision", [&] { return prepare.vision(*w.vision); });
    }
    if (w.draft) {
        draft = with_context(std::string(model.options().speculative_component()),
                             [&] { return prepare.draft(*w.draft); });
    }
    if (w.proposal) {
        proposal =
            ProposalParameters{prepare.linear(w.proposal->head), std::nullopt, w.proposal->rows};
        if (w.proposal->token_ids) { proposal->token_ids = prepare.tensor(*w.proposal->token_ids); }
    }
}

} // namespace ninfer::models::qwen4_moe::execution
