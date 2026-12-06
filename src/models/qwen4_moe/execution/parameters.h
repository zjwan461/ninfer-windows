#pragma once

#include "models/qwen4_moe/model.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {

using LinearParameters = ops::SingleProjectionWeight;

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

// A Prism sign vector is present exactly when the projection's weight is ternary (T2/T5); the
// caller rotates that projection's (single-consumer) input in place before the Op.
struct DenseParameters {
    LinearParameters gate_up;
    LinearParameters down;
    // Gate and up cannot share one stored parent when their formats differ (GGUF block formats give
    // every tensor its own type); each is then multiplied on its own and combined by silu_mul.
    std::optional<ops::PartProjectionWeights> gate_up_parts;
};

using FfnParameters = std::variant<DenseParameters, ops::SparseMoeWeights>;

struct IndexerParameters {
    LinearParameters query, key;
    Tensor query_norm, key_norm;
};

struct AttentionParameters {
    ops::ProjectionWeights projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    std::optional<IndexerParameters> indexer;
};

// Qwen4 gated residual: the normed 4-stream residual is mixed by a rank-256 gate, and the
// sublayer output is injected back into the same four streams.
struct HyperConnectionParameters {
    Tensor norm;
    LinearParameters in_down, in_up, inject;
};

// Gated N-gram embedding projection; the hashed table itself is host-resident (P2b).
struct PleParameters {
    LinearParameters key, value;
    Tensor norm_key, norm_query, norm_conv, convolution;
    // Host-resident q8 shards of the hashed table, in artifact order. Their payload pointers are
    // host addresses; a row is decoded on the host and staged to the device per round.
    std::vector<Weight> shards;
    std::vector<std::uint64_t> shard_bytes;
    std::int32_t shard_rows  = 0;
    std::int32_t shard_width = 0;
    std::vector<std::uint64_t> head_offsets;
};

struct GdnParameters {
    ops::ProjectionWeights projection;
    ops::ProjectionWeights control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
};

struct BlockParameters {
    Tensor input_norm, post_attention_norm;
    HyperConnectionParameters attn_hyper, mlp_hyper;
    std::optional<PleParameters> ple;
    std::variant<AttentionParameters, GdnParameters> mixer;
    FfnParameters ffn;
    ops::SparseMoeHints projection_prefetch;
};

struct TextParameters {
    Weight token_embedding;
    LinearParameters output_head;
    Tensor final_norm;
    HyperConnectionParameters hyper;
    std::vector<BlockParameters> layers;
};

// The MTP layer's Q/K/gate/V projection. `complete` is the whole projection of the decode
// path: one contiguous parent is a Linear over the parent followed by the split (dense) or the
// single-parent attention-input Op (MoE); a Q4 query/key parent with a Q5 gate/value parent
// (the text layers' mixed form) is the paired attention-input Op. Dense MTP also keeps the
// four row views: its incremental prefill projects K/V and Q/gate independently.
struct MtpProjectionParameters {
    ops::ProjectionWeights complete;
    std::optional<std::array<LinearParameters, 4>> rows;
};

struct MtpParameters {
    LinearParameters input_projection;
    // Qwen4 MTP stem (P5); empty for the Qwen3.5 form.
    LinearParameters fc_embedding, fc_hidden;
    HyperConnectionParameters hyper;
    // Per-sublayer hyper-connections of the MTP transformer layer (Qwen4 keeps them here instead
    // of on a BlockParameters because the MTP layer has no tokenizer-visible block indices).
    HyperConnectionParameters attn_hyper, mlp_hyper;
    Tensor embedding_norm, hidden_norm, input_norm, post_attention_norm, final_norm;
    MtpProjectionParameters projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    FfnParameters ffn;
    LinearParameters output_head;
};

struct NormParameters {
    Tensor weight, bias;
};

struct VisionBlockParameters {
    NormParameters norm1, norm2;
    LinearParameters qkv;
    Tensor qkv_bias;
    LinearParameters output, fc1, fc2;
    Tensor output_bias, fc1_bias, fc2_bias;
};

struct VisionParameters {
    LinearParameters patch_embedding;
    Tensor patch_embedding_bias, position_embedding;
    std::vector<VisionBlockParameters> layers;
    NormParameters merger_norm;
    LinearParameters merger_fc1, merger_fc2;
    Tensor merger_fc1_bias, merger_fc2_bias;
};

struct DynamicConvParameters {
    Tensor base_kernel;
    LinearParameters kernel_projection;
};

// DSpine per-layer bridge operands. Both stay BF16, because the stored rounding defines the
// codes and the refinement reproduces it.
struct DraftBridgeParameters {
    Tensor read, write;
};

struct DraftBlockParameters {
    Tensor input_norm, post_attention_norm;
    LinearParameters query_key_value, context_key, context_value;
    Tensor query_norm, key_norm;
    LinearParameters output;
    DenseParameters mlp;
    std::optional<DynamicConvParameters> attention_conv, mlp_conv;
    std::optional<DraftBridgeParameters> bridge;
};

struct SelectorParameters {
    LinearParameters hidden_projection;
    Tensor predecessor_codebook, successor_codebook;
};

struct DSpineBridgeParameters {
    Tensor codebook;
    Tensor gate, gate_bias, predecessor, value;
    Tensor final_read;
};

struct DraftParameters {
    LinearParameters feature_projection;
    Tensor context_norm, final_norm;
    std::vector<DraftBlockParameters> layers;
    std::optional<SelectorParameters> selector;
    std::optional<DSpineBridgeParameters> dspine;
    LinearParameters output_head;
};

struct ProposalParameters {
    LinearParameters head;
    std::optional<Tensor> token_ids;
    std::uint32_t rows = 0;
};

// Cold native preparation for the fixed model implementation. This owner is stable before
// startup sizing, execution, or Graph capture; all weight addresses borrow the source Model.
// Shape-dependent kernel selection and scratch remain with the calling implementation and Op.
class Parameters {
public:
    explicit Parameters(const Model& source);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const Model& model;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<VisionParameters> vision;
    std::optional<DraftParameters> draft;
    std::optional<ProposalParameters> proposal;
};

} // namespace ninfer::models::qwen4_moe::execution
