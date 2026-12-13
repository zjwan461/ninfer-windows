#include "models/qwen4_moe/program/internal.h"
#include "models/qwen4_moe/execution/text.h"
#include "models/qwen4_moe/execution/attention.h"
#include "models/qwen4_moe/execution/gdn.h"
#include "models/qwen4_moe/execution/ffn.h"
#include "models/qwen4_moe/execution/mtp.h"
#include "models/qwen4_moe/execution/indexer.h"
#include "models/qwen4_moe/execution/ple_gather.h"
#include "models/qwen4_moe/execution/ple_hash.h"
#include "models/qwen4_moe/execution/workspace.h"

#include "core/nvtx.h"
#include "models/qwen4_moe/execution/visual_scatter.h"
#include "models/qwen4_moe/execution/vision.h"
#include "models/qwen4_moe/program/vision_control.h"
#include "ninfer/ops/argmax.h"
#include "models/qwen4_moe/execution/linear.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/hyper_inject.h"
#include "ninfer/ops/hyper_mix.h"
#include "ninfer/ops/hyper_mix_gated.h"
#include "ninfer/ops/mul_scalar.h"
#include "ninfer/ops/repeat_streams.h"
#include "ninfer/ops/scaled_sigmoid.h"
#include "ninfer/ops/silu_scaled.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_pair.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/mtp_pack.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm_grouped.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sparse_moe.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/sparse_attention.h"

#include <cstdio>
#include <cstdlib>

#include <cstdlib>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {

namespace {


} // namespace

namespace {

} // namespace
namespace {

// Decode-stage budget: one cudaEvent per stage boundary, resolved once at the end of the step, so the
// measurement costs a single synchronisation per step instead of one per stage. Enabled by
// NINFER_PROFILE_DECODE; prints the ms/step split every few steps.
enum class DecodeStage : int { Embed = 0, HyperMixer, Indexer, Attn, Gdn, Apply, HyperMlp, Mlp, Head, Sample, Count };

struct DecodeProfile {
    bool on = ::getenv("NINFER_PROFILE_DECODE") != nullptr;
    cudaStream_t stream = nullptr;
    std::vector<cudaEvent_t> events;
    std::vector<DecodeStage> stages;
    std::size_t used  = 0;
    long long steps   = 0;
    double acc[static_cast<int>(DecodeStage::Count)] = {};

    void begin_step(cudaStream_t s) {
        if (!on) { return; }
        stream = s;
        used   = 0;
    }
    void tick(DecodeStage stage) {
        if (!on) { return; }
        if (events.size() <= used) {
            cudaEvent_t created{};
            cudaEventCreate(&created);
            events.push_back(created);
            stages.push_back(stage);
        }
        stages[used] = stage;
        cudaEventRecord(events[used], stream);
        ++used;
    }
    void end_step() {
        if (!on || used < 2) { return; }
        cudaEventSynchronize(events[used - 1]);
        for (std::size_t i = 1; i < used; ++i) {
            float ms = 0.0F;
            cudaEventElapsedTime(&ms, events[i - 1], events[i]);
            acc[static_cast<int>(stages[i])] += static_cast<double>(ms);
        }
        ++steps;
        if (steps % 8 != 0) { return; }
        const double per_step = 1.0 / static_cast<double>(steps);
        double total = 0.0;
        for (int i = 0; i < static_cast<int>(DecodeStage::Count); ++i) { total += acc[i]; }
        const char* names[] = {"embed",  "hyperMx", "indexer", "attn", "gdn",
                              "apply",  "hyperMl", "mlp",     "head", "sample"};
        std::fprintf(stderr, "[dec] %.3f ms/step (%lld steps)\n", total * per_step, steps);
        for (int i = 0; i < static_cast<int>(DecodeStage::Count); ++i) {
            std::fprintf(stderr, "[dec]   %-7s %7.3f ms/step  %5.1f%%\n", names[i],
                         acc[i] * per_step, total > 0.0 ? 100.0 * acc[i] / total : 0.0);
        }
    }
};

DecodeProfile& decode_profile() {
    static DecodeProfile profiler;
    return profiler;
}

// Qwen4 collapses the wide residual through its final hyper mixer inside run_layers, so the
// checkpoint carries no separate final norm; the mixed 2048-wide hidden is already in x.
void collapse_hidden(const TextConfig& config, const Tensor* final_norm, const Tensor& x,
                     Tensor& out, cudaStream_t stream) {
    if (config.hyper_connection.has_value() || final_norm == nullptr ||
        final_norm->data == nullptr) {
        if (out.numel() != x.numel()) {
            throw std::invalid_argument("final hidden width does not match the mixed stream");
        }
        CUDA_CHECK(cudaMemcpyAsync(out.data, x.data,
                                   static_cast<std::size_t>(x.numel()) * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice, stream));
        return;
    }
    ops::rmsnorm(x, *final_norm, config.rms_norm_eps, true, out, stream);
}

void copy_i32(const std::int32_t* source, Tensor& destination, cudaStream_t stream) {
    if (source == nullptr || destination.dtype != DType::I32 || !destination.is_contiguous() ||
        destination.data == nullptr) {
        throw std::invalid_argument("copy_i32: invalid host source or I32 destination");
    }
    CUDA_CHECK(cudaMemcpyAsync(destination.data, source, destination.bytes(),
                               cudaMemcpyHostToDevice, stream));
}


void require_tensor_shape(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                          const char* label) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    int i = 0;
    for (const std::int32_t dim : shape) {
        if (t.ne[i] != dim) {
            // Name both shapes: a mismatch during a batch is otherwise indistinguishable from a
            // layout mistake three frames away.
            throw std::invalid_argument(std::string(label) + " shape mismatch: expected [" +
                                        std::to_string(t.ne[0]) + "," + std::to_string(t.ne[1]) +
                                        "," + std::to_string(t.ne[2]) + "," +
                                        std::to_string(t.ne[3]) + "] at dim " +
                                        std::to_string(i) + " to be " + std::to_string(dim));
        }
        ++i;
    }
    for (; i < 4; ++i) {
        if (t.ne[i] != 1) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

void require_tensor_window(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                           const char* label) {
    if (cols <= 0) { throw std::invalid_argument(std::string(label) + " cols must be positive"); }
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    if (t.ne[0] != rows || t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

Tensor matrix_window(Tensor& t, std::int32_t cols) {
    if (cols <= 0) { throw std::invalid_argument("matrix_window cols must be positive"); }
    if (t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument("matrix_window shape mismatch");
    }
    return t.slice(1, 0, cols);
}

class ScopedPositions {
public:
    ScopedPositions(const Tensor*& slot, const Tensor& positions) : slot_(slot) {
        slot_ = &positions;
    }

    ScopedPositions(const ScopedPositions&)            = delete;
    ScopedPositions& operator=(const ScopedPositions&) = delete;

    ~ScopedPositions() { slot_ = nullptr; }

private:
    const Tensor*& slot_;
};

class ScopedEnvelope {
public:
    ScopedEnvelope(const ops::CausalAttentionExecutionEnvelope*& slot,
                   const ops::CausalAttentionExecutionEnvelope& envelope)
        : slot_(slot) {
        slot_ = &envelope;
    }

    ScopedEnvelope(const ScopedEnvelope&)            = delete;
    ScopedEnvelope& operator=(const ScopedEnvelope&) = delete;

    ~ScopedEnvelope() { slot_ = nullptr; }

private:
    const ops::CausalAttentionExecutionEnvelope*& slot_;
};

template <class T>
class ScopedValue {
public:
    ScopedValue(T& slot, T value) : slot_(slot), previous_(slot) { slot_ = value; }

    ScopedValue(const ScopedValue&)            = delete;
    ScopedValue& operator=(const ScopedValue&) = delete;

    ~ScopedValue() { slot_ = previous_; }

private:
    T& slot_;
    T previous_;
};

} // namespace

void DFlashFeatureSink::begin(const Tensor& value) {
    const bool prefill = features != nullptr && positions != nullptr && batch_features == nullptr;
    const bool batch   = batch_features != nullptr && batch_lanes != nullptr &&
                       batch_valid_columns != nullptr && batch_width > 0 && batch_size > 0;
    if ((!prefill && !batch) || layers.empty()) {
        throw std::logic_error("DFlash feature sink is incomplete");
    }
    captured_mask = 0;
    active_tokens = batch ? batch_width * batch_size : value.ne[1];
    if (value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash batch feature source has an invalid width");
    }
}

void DFlashFeatureSink::capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
    const auto it = std::find(layers.begin(), layers.end(), layer);
    if (it == layers.end()) { return; }
    const std::size_t index = static_cast<std::size_t>(it - layers.begin());
    Tensor* destination     = batch_features != nullptr ? batch_features : features;
    if (layers.size() > 32 || active_tokens <= 0 || value.dtype != DType::BF16 ||
        destination == nullptr ||
        value.ne[0] * static_cast<std::int32_t>(layers.size()) != destination->ne[0] ||
        value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash feature capture shape is invalid");
    }
    if (batch_features != nullptr) {
        Tensor source = value.view({value.ne[0], batch_width, batch_size});
        Tensor target =
            batch_features->slice(0, static_cast<std::int32_t>(index) * value.ne[0], value.ne[0]);
        ops::scatter_bf16_batch(source, *batch_lanes, *batch_valid_columns, target, stream);
        captured_mask |= 1U << index;
        return;
    }
    if (active_tokens > features->ne[1]) {
        throw std::logic_error("DFlash prefill feature capture exceeds its buffer");
    }
    const std::size_t element_bytes = dtype_size(DType::BF16);
    const std::size_t width_bytes   = static_cast<std::size_t>(value.ne[0]) * element_bytes;
    const std::size_t source_pitch  = static_cast<std::size_t>(value.nb[1]);
    const std::size_t target_pitch  = static_cast<std::size_t>(features->nb[1]);
    auto* target                    = static_cast<std::byte*>(features->data) + index * width_bytes;
    CUDA_CHECK(cudaMemcpy2DAsync(target, target_pitch, value.data, source_pitch, width_bytes,
                                 static_cast<std::size_t>(active_tokens), cudaMemcpyDeviceToDevice,
                                 stream));
    captured_mask |= 1U << index;
}

void DFlashFeatureSink::capture_positions(const Tensor& source, cudaStream_t stream) {
    const std::uint32_t complete_mask = layers.size() == 32 ? ~0U : ((1U << layers.size()) - 1U);
    if (captured_mask != complete_mask) {
        throw std::logic_error("DFlash target call did not publish every feature layer");
    }
    if (batch_features != nullptr) {
        if (source.dtype != DType::I32 || source.ne[0] != batch_width ||
            source.ne[1] != batch_size) {
            throw std::logic_error("DFlash batch feature positions are invalid");
        }
        return;
    }
    if (active_tokens <= 0 || source.dtype != DType::I32 || source.ne[0] != active_tokens ||
        positions == nullptr || active_tokens > positions->ne[0]) {
        throw std::logic_error("DFlash feature positions are invalid");
    }
    CUDA_CHECK(cudaMemcpyAsync(positions->data, source.data,
                               static_cast<std::size_t>(active_tokens) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToDevice, stream));
}

void DFlashFeatureSink::consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint) {
    if (!consume_prefill || tokens != active_tokens) {
        throw std::logic_error("DFlash prefill feature consumer is unavailable");
    }
    Tensor feature_window  = features->slice(1, 0, tokens);
    Tensor position_window = positions->slice(0, 0, tokens);
    consume_prefill(feature_window, position_window, rewrite_checkpoint);
}

TextContext::TextContext(DeviceContext& ctx, const execution::Parameters& weights,
                         WorkspaceArena& work, qwen4_moe::PagedKVCacheView kv,
                         LinearAttentionStatePool& state, qwen4_moe::RoundState& io,
                         Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                         std::uint32_t text_kv_base, qwen4_moe::PagedKVCacheView mtp_kv,
                         const qwen4_moe::PagedKVCache* batch_text_kv,
                         const qwen4_moe::PagedKVCache* batch_mtp_kv,
                         const MtpScratch& mtp_scratch)
    : ctx_(ctx), parameters_(weights), config_(weights.model.config().text), work_(work), kv_(kv),
      mtp_kv_(mtp_kv), state_(state), io_(io), prefill_hidden_(prefill_hidden),
      prefill_chunk_(prefill_chunk), text_kv_base_(text_kv_base), batch_text_kv_(batch_text_kv),
      batch_mtp_kv_(batch_mtp_kv), mtp_scratch_(mtp_scratch) {
    if (prefill_chunk_ == 0 ||
        prefill_chunk_ > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("TextContext effective prefill chunk must fit positive int32");
    }
    if (mtp_enabled() && !io_.mtp_decode && !io_.mtp) {
        throw std::invalid_argument("MTP TextContext requires MTP round state");
    }
    set_linear_state_slots(0, 0);
    embed_      = &parameters_.text.token_embedding;
    final_norm_ = &parameters_.text.final_norm;
    lm_head_    = &parameters_.text.output_head;
    mtp_        = parameters_.mtp ? &*parameters_.mtp : nullptr;
    if (mtp_enabled() && mtp_ == nullptr) {
        throw std::invalid_argument("MTP state requires selected MTP parameters");
    }
    if (parameters_.proposal) {
        const auto& p = *parameters_.proposal;
        set_proposal_head(
            &p.head, p.token_ids ? static_cast<const std::int32_t*>(p.token_ids->data) : nullptr,
            dimension(p.rows));
    }
}

TextContext::~TextContext() = default;

void TextContext::ensure_mtp_plane(MtpPlane& plane, DeviceBuffer& owned, void* scratch,
                                   std::size_t scratch_bytes, std::size_t need) {
    if (scratch != nullptr && scratch_bytes >= need) {
        plane = MtpPlane{scratch, scratch_bytes};
        return;
    }
    if (owned.p == nullptr || owned.bytes < need) { owned = DeviceBuffer(need); }
    plane = MtpPlane{owned.p, owned.bytes};
}

void TextContext::set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot) {
    if (source_slot < 0 || source_slot >= state_.slot_count() || destination_slot < 0 ||
        destination_slot >= state_.slot_count()) {
        throw std::invalid_argument("TextContext Linear Attention slots are invalid");
    }
    linear_state_source_slot_      = source_slot;
    linear_state_destination_slot_ = destination_slot;
}

void TextContext::set_gdn_state_action(GdnStateAction action,
                                       const GdnReplayRecords* replay_records) {
    if ((action == GdnStateAction::RecordForReplay) != (replay_records != nullptr)) {
        throw std::invalid_argument("TextContext GDN state action has inconsistent records");
    }
    gdn_state_action_ = action;
    replay_records_   = replay_records;
}

void TextContext::mtp_forward_stem(const Tensor& ids, const Tensor& hidden,
                                   const Tensor* input_embeddings, Tensor& x, Tensor& ah) {
    cudaStream_t s     = ctx_.stream;
    const int T        = ids.ne[0] * ids.ne[1];
    Tensor flat_ids    = ids.view({T});
    Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), T});

    auto roots = workspace::mtp_stem(work_, config_, T, input_embeddings == nullptr);
    Tensor emb;
    if (input_embeddings != nullptr) {
        if (input_embeddings->dtype != DType::BF16 ||
            input_embeddings->ne[0] != dimension(config_.hidden_size) ||
            input_embeddings->numel() !=
                static_cast<std::int64_t>(dimension(config_.hidden_size)) * T ||
            !input_embeddings->is_contiguous() || input_embeddings->data == nullptr) {
            throw std::invalid_argument("MTP input embeddings shape mismatch");
        }
        emb = input_embeddings->view({dimension(config_.hidden_size), T});
    } else {
        emb = roots.embedding;
        ops::embedding(flat_ids, *embed_, emb, s);
    }

    if (mtp_->fc_hidden.weight.qdata != nullptr) {
        // Qwen4 stem: the trunk's wide residual is normalized once (single RMS over all
        // streams), projected per stream by the shared fc_hidden, and combined with the
        // embedded token projected by fc_embedding. The layer below folds that embedding into
        // the wide state; the final mixer then produces the LM-head sample.
        const std::int32_t H = dimension(config_.hidden_size);
        const std::int32_t R = dimension(config_.residual_width());
        const std::int32_t S = static_cast<std::int32_t>(config_.hyper_connection->count);
        const std::size_t state_bytes = static_cast<std::size_t>(R) * T * 2;
        const std::size_t embed_bytes = static_cast<std::size_t>(H) * T * 2;
        ensure_mtp_plane(mtp_state_, mtp_state_owned_, mtp_scratch_.state,
                         mtp_scratch_.state_bytes, state_bytes);
        ensure_mtp_plane(mtp_embed_, mtp_embed_owned_, mtp_scratch_.embed,
                         mtp_scratch_.embed_bytes, embed_bytes);
        void* trunk = mtp_from_trunk_ ? mtp_wide_.p : mtp_state_.p;
        if (trunk == nullptr || (mtp_from_trunk_ && mtp_wide_.bytes < state_bytes)) {
            throw std::runtime_error("MTP stem is missing the wide trunk residual");
        }
        Tensor wide(trunk, DType::BF16, {R, T});
        Tensor state(mtp_state_.p, DType::BF16, {R, T});
        Tensor e(mtp_embed_.p, DType::BF16, {H, T});
        Tensor normed = work_.alloc(DType::BF16, {R, T});
        ops::rmsnorm(wide, mtp_->hidden_norm, config_.rms_norm_eps, true, normed, s);
        // The wide state is [stream][token][channel]; the per-stream block is contiguous.
        const std::size_t block_bytes = static_cast<std::size_t>(H) * T * 2;
        for (std::int32_t stream = 0; stream < S; ++stream) {
            Tensor in(static_cast<char*>(normed.data) + stream * block_bytes, DType::BF16, {H, T});
            Tensor out(static_cast<char*>(state.data) + stream * block_bytes, DType::BF16, {H, T});
            project(in, mtp_->fc_hidden, out, work_, s);
        }
        Tensor e_normed = work_.alloc(DType::BF16, {H, T});
        ops::rmsnorm(emb, mtp_->embedding_norm, config_.rms_norm_eps, true, e_normed, s);
        project(e_normed, mtp_->fc_embedding, e, work_, s);
        x                = e;
        ah               = e;
        mtp_from_trunk_  = false;
        return;
    }

    Tensor e = roots.normalized_embedding;
    Tensor h = roots.normalized_hidden;
    ops::rmsnorm(emb, mtp_->embedding_norm, config_.rms_norm_eps, true, e, s);
    ops::rmsnorm(flat_hidden, mtp_->hidden_norm, config_.rms_norm_eps, true, h, s);

    Tensor fc_in = roots.packed_input;
    ops::mtp_pack_fc_input(e, h, fc_in, s);

    x = roots.residual;
    project(fc_in, mtp_->input_projection, x, work_, s);

    ah = roots.attention_hidden;
    ops::rmsnorm(x, mtp_->input_norm, config_.rms_norm_eps, true, ah, s);
}

Tensor TextContext::mtp_attention(const Tensor& ah, const Tensor& positions,
                                  const Tensor& rope_positions,
                                  ops::CausalAttentionExecutionEnvelope envelope) {
    cudaStream_t s = ctx_.stream;
    const int T    = ah.ne[1];

    const auto projection = workspace::mtp_attention_projection(work_, config_, T);
    Tensor q              = projection.query.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_attention_heads), T});
    Tensor k              = projection.key.view({dimension(config_.attention->head_dim),
                                                 dimension(config_.attention->num_key_value_heads), T});
    Tensor gate           = projection.gate.view({dimension(config_.attention->head_dim),
                                                  dimension(config_.attention->num_attention_heads), T});
    Tensor v              = projection.value.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat         = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat      = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat         = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat         = v.view({dimension(config_.attention->key_width()), T});
    mtp_projection(ah, mtp_->projection, *config_.attention, q_flat, gate_flat, k_flat, v_flat,
                   work_, s);

    const auto results = workspace::mtp_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});
    ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, true, qn, s);
    ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, true, kn, s);
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_rope(rope_for_op, *config_.rope_parameters, qn, kn, s);

    Tensor a = results.attention.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T ||
            active_backend_kv_table_rows_ == nullptr || active_valid_columns_ == nullptr) {
            throw std::logic_error("MTP sequence batch binding is incomplete");
        }
        Tensor q_batch        = qn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_attention_heads), width,
                                         active_sequence_batch_});
        Tensor k_batch        = kn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_key_value_heads), width,
                                         active_sequence_batch_});
        Tensor v_batch        = v.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_key_value_heads), width,
                                        active_sequence_batch_});
        Tensor a_batch        = a.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_attention_heads), width,
                                        active_sequence_batch_});
        Tensor position_batch = positions.view({width, active_sequence_batch_});
        ops::causal_softmax_attention(
            q_batch, k_batch, v_batch, position_batch, *active_valid_columns_,
            *active_backend_kv_table_rows_,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_mtp_kv_->batch_layer_view(0), envelope, work_, a_batch, s);
    } else {
        ops::causal_softmax_attention(
            qn, kn, v, positions, Tensor{}, io_.backend_kv_table_row,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_mtp_kv_->batch_layer_view(0), envelope, work_, a, s);
    }
    ops::sigmoid_mul(gate, a, s);

    const auto post = workspace::mtp_post_attention(work_, config_, T);
    Tensor o        = post.output;
    project(a.view({dimension(config_.attention->query_width()), T}), mtp_->output, o, work_, s);
    return o;
}

void TextContext::mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    Tensor o       = mtp_attention(ah, positions, rope_positions, envelope);
    ops::residual_add(o, x, s);

    const auto post = workspace::mtp_post_attention(work_, config_, T);
    Tensor mh       = post.post_mixer_hidden;
    ops::rmsnorm(x, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);

    {
        auto post_mixer_scope = work_.scope();
        ffn(mh, mtp_->ffn, x, {}, work_, s, true);
    }

    Tensor flat_mtp_hidden = mtp_hidden.view({dimension(config_.hidden_size), T});
    ops::rmsnorm(x, mtp_->final_norm, config_.rms_norm_eps, true, flat_mtp_hidden, s);
}

void TextContext::mtp_forward_hyper(const Tensor& wide, const Tensor& embedding,
                                    const Tensor& positions, const Tensor& rope_positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    Tensor& mtp_hidden) {
    cudaStream_t s             = ctx_.stream;
    const int T                = wide.ne[1];
    const std::int32_t H       = dimension(config_.hidden_size);
    const std::int32_t R       = dimension(config_.residual_width());
    const std::int32_t streams = static_cast<std::int32_t>(config_.hyper_connection->count);
    require_tensor_shape(wide, DType::BF16, {R, T}, "MTP wide state");
    require_tensor_shape(embedding, DType::BF16, {H, T}, "MTP embedding state");
    require_tensor_shape(mtp_hidden, DType::BF16, {H, T}, "MTP output hidden");

    // Reference order: the layer combines the projected trunk wide state with the embedded
    // draft token, runs attention, then the MLP, each through its own hyper-connection.
    Tensor e_rep = work_.alloc(DType::BF16, {R, T});
    ops::repeat_streams(embedding, e_rep, streams, s);
    Tensor combined = work_.alloc(DType::BF16, {R, T});
    cudaMemcpyAsync(combined.data, wide.data, static_cast<std::size_t>(combined.numel()) * 2,
                    cudaMemcpyDeviceToDevice, s);
    ops::residual_add(e_rep, combined, s);

    Tensor after_attn = work_.alloc(DType::BF16, {R, T});
    Tensor sublayer   = work_.alloc(DType::BF16, {H, T});
    Tensor after_mlp  = work_.alloc(DType::BF16, {R, T});
    auto scratch      = workspace::hyper_scratch(work_, config_, T);

    hyper_input(mtp_->attn_hyper, combined, scratch.normed, scratch.weight_logits, scratch.low,
                scratch.mixed, scratch.inject, Phase::Verify);
    Tensor o = mtp_attention(scratch.mixed, positions, rope_positions, envelope);
    hyper_apply(combined, after_attn, o, scratch.inject, streams);

    hyper_input(mtp_->mlp_hyper, after_attn, scratch.normed, scratch.weight_logits, scratch.low,
                scratch.mixed, scratch.inject, Phase::Verify);
    cudaMemsetAsync(sublayer.data, 0, static_cast<std::size_t>(sublayer.numel()) * 2, s);
    ffn(scratch.mixed, mtp_->ffn, sublayer, {}, work_, s, true);
    hyper_apply(after_attn, after_mlp, sublayer, scratch.inject, streams);

    // The final mixer only produces the LM-head sample; the wide stream it consumed becomes the
    // recurrent state of the next draft step.
    hyper_input(mtp_->hyper, after_mlp, scratch.normed, scratch.weight_logits, scratch.low,
                scratch.mixed, scratch.inject, Phase::Verify, /*with_inject=*/false);
    cudaMemcpyAsync(mtp_hidden.data, scratch.mixed.data,
                    static_cast<std::size_t>(mtp_hidden.numel()) * 2,
                    cudaMemcpyDeviceToDevice, s);

    const std::size_t state_bytes = static_cast<std::size_t>(R) * T * 2;
    ensure_mtp_plane(mtp_state_, mtp_state_owned_, mtp_scratch_.state,
                     mtp_scratch_.state_bytes, state_bytes);
    cudaMemcpyAsync(mtp_state_.p, after_mlp.data, state_bytes, cudaMemcpyDeviceToDevice, s);
}

void TextContext::mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden, const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    // Qwen4 binds the fc_embedding/fc_hidden stem; the Qwen3.5 form binds input_projection.
    if (parameters_.mtp->fc_embedding.weight.qdata == nullptr &&
        parameters_.mtp->input_projection.weight.qdata == nullptr) {
        throw std::runtime_error("MTP parameters are not materialized");
    }
    nvtx::ScopedRange forward_range(nvtx::Name::MtpForward, nvtx::Category::Mtp,
                                    static_cast<std::uint64_t>(ids.numel()));
    auto scratch_scope = work_.scope();
    Tensor x;
    Tensor ah;
    mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
    if (parameters_.mtp->fc_hidden.weight.qdata != nullptr) {
        const int T          = hidden.ne[1];
        const std::int32_t H = dimension(config_.hidden_size);
        const std::int32_t R = dimension(config_.residual_width());
        Tensor state(mtp_state_.p, DType::BF16, {R, T});
        Tensor embed(mtp_embed_.p, DType::BF16, {H, T});
        mtp_forward_hyper(state, embed, positions, rope_positions, envelope, mtp_hidden);
    } else {
        mtp_forward_tail(x, ah, positions, rope_positions, envelope, mtp_hidden);
    }
}

void TextContext::mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden,
                                    const Tensor* input_embeddings, const Tensor& positions,
                                    const Tensor& rope_positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    bool final_chunk, Tensor* final_hidden, Tensor* logits,
                                    Tensor* draft_token) {
    if (!mtp_kv_.valid()) { throw std::runtime_error("MTP prefill is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP prefill chunk T must be in [1,prefill_chunk]");
    }
    nvtx::ScopedRange mtp_prefill_range(nvtx::Name::PrefillMtpChunk, nvtx::Category::Mtp,
                                        static_cast<std::uint64_t>(T));
    require_tensor_shape(ids, DType::I32, {T}, "MTP prefill ids");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "MTP prefill hidden");
    require_tensor_shape(positions, DType::I32, {T}, "MTP prefill positions");
    if (rope_positions.dtype != DType::I32 || rope_positions.ne[0] != T ||
        (rope_positions.ne[1] != 1 && rope_positions.ne[1] != 3) || rope_positions.ne[2] != 1 ||
        rope_positions.ne[3] != 1 || !rope_positions.is_contiguous() ||
        rope_positions.data == nullptr) {
        throw std::invalid_argument("MTP prefill rope positions must be [T] or [T,3]");
    }
    if (final_chunk) {
        if (final_hidden == nullptr || logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP final prefill outputs are required");
        }
        require_tensor_shape(*final_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                             "MTP final prefill hidden");
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP final prefill logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP final prefill draft token");
    }

    cudaStream_t s     = ctx_.stream;
    auto scratch_scope = work_.scope();
    if (parameters_.mtp->fc_hidden.weight.qdata != nullptr) {
        // Qwen4 MTP prefill: the layer consumes the wide state end to end. K/V are projected from
        // the attention-hyper mixer output for the whole chunk, and the final column produces the
        // proposal through the same mixer -> attention -> mixer -> MLP -> final-mixer chain.
        Tensor x;
        Tensor ah;
        mtp_from_trunk_ = true;
        mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
        const std::int32_t H = dimension(config_.hidden_size);
        const std::int32_t R = dimension(config_.residual_width());
        const std::int32_t S = static_cast<std::int32_t>(config_.hyper_connection->count);
        Tensor state(mtp_state_.p, DType::BF16, {R, T});
        Tensor embed(mtp_embed_.p, DType::BF16, {H, T});
        Tensor expanded = work_.alloc(DType::BF16, {R, T});
        ops::repeat_streams(embed, expanded, S, s);
        Tensor combined = work_.alloc(DType::BF16, {R, T});
        cudaMemcpyAsync(combined.data, state.data, static_cast<std::size_t>(combined.numel()) * 2,
                        cudaMemcpyDeviceToDevice, s);
        ops::residual_add(expanded, combined, s);

        Tensor mixed  = work_.alloc(DType::BF16, {H, T});
        Tensor inject = work_.alloc(DType::BF16, {S, T});
        auto attn_scratch = workspace::hyper_scratch(work_, config_, T);
        hyper_input(mtp_->attn_hyper, combined, attn_scratch.normed, attn_scratch.weight_logits,
                    attn_scratch.low, mixed, inject, Phase::Prefill);

        Tensor k_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        Tensor v_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        mtp_kv_projection(mixed, mtp_->projection, *config_.attention, k_flat, v_flat, work_, s);
        Tensor k = k_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor v = v_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor kn = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_key_value_heads), T});
        ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, true, kn, s);
        text_rope(rope_positions, *config_.rope_parameters, kn, s);
        ops::kv_cache_append(kn, v, positions, mtp_kv_.layer_view(0), s);
        if (!final_chunk) { return; }

        Tensor mixed_last  = work_.alloc(DType::BF16, {H, 1});
        Tensor state_last  = work_.alloc(DType::BF16, {R, 1});
        Tensor inject_last = work_.alloc(DType::BF16, {S, 1});
        CUDA_CHECK(cudaMemcpy2DAsync(mixed_last.data, 2,
                                     static_cast<const char*>(mixed.data) +
                                         static_cast<std::size_t>(T - 1) * 2,
                                     2 * static_cast<std::size_t>(T), 2,
                                     static_cast<std::size_t>(H), cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpy2DAsync(state_last.data, 2,
                                     static_cast<const char*>(combined.data) +
                                         static_cast<std::size_t>(T - 1) * 2,
                                     2 * static_cast<std::size_t>(T), 2,
                                     static_cast<std::size_t>(R), cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpy2DAsync(inject_last.data, 4,
                                     static_cast<const char*>(inject.data) +
                                         static_cast<std::size_t>(T - 1) * 4,
                                     4 * static_cast<std::size_t>(T), 4,
                                     static_cast<std::size_t>(S), cudaMemcpyDeviceToDevice, s));
        Tensor q_flat = work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        Tensor gate_flat =
            work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        mtp_query_gate_projection(mixed_last, mtp_->projection, *config_.attention, q_flat, gate_flat,
                                  work_, s);
        Tensor q = q_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_attention_heads), 1});
        Tensor gate = gate_flat.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        Tensor qn = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_attention_heads), 1});
        ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, true, qn, s);
        Tensor last_position = positions.slice(0, T - 1, 1);
        Tensor last_rope_position;
        if (rope_positions.ne[1] == 1) {
            last_rope_position = rope_positions.slice(0, T - 1, 1);
        } else {
            last_rope_position = work_.alloc(DType::I32, {1, 3});
            for (int axis = 0; axis < 3; ++axis) {
                const auto* src = static_cast<const std::int32_t*>(rope_positions.data) +
                                  static_cast<std::size_t>(axis) * T + (T - 1);
                auto* dst = static_cast<std::int32_t*>(last_rope_position.data) + axis;
                CUDA_CHECK(
                    cudaMemcpyAsync(dst, src, sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
            }
        }
        text_rope(last_rope_position, *config_.rope_parameters, qn, s);

        Tensor a = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), 1});
        ops::causal_softmax_attention_cached(
            qn, last_position,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            mtp_kv_.layer_view(0), envelope, work_, a, s);
        ops::sigmoid_mul(gate, a, s);

        Tensor o = work_.alloc(DType::BF16, {H, 1});
        project(a.view({dimension(config_.attention->query_width()), 1}), mtp_->output, o, work_,
                s);
        Tensor after_attn = work_.alloc(DType::BF16, {R, 1});
        hyper_apply(state_last, after_attn, o, inject_last, S);

        auto tail_scratch = workspace::hyper_scratch(work_, config_, 1);
        hyper_input(mtp_->mlp_hyper, after_attn, tail_scratch.normed, tail_scratch.weight_logits,
                    tail_scratch.low, tail_scratch.mixed, tail_scratch.inject, Phase::Prefill);
        Tensor sublayer = work_.alloc(DType::BF16, {H, 1});
        cudaMemsetAsync(sublayer.data, 0, static_cast<std::size_t>(sublayer.numel()) * 2, s);
        ffn(tail_scratch.mixed, mtp_->ffn, sublayer, {}, work_, s, true);
        Tensor after_mlp = work_.alloc(DType::BF16, {R, 1});
        hyper_apply(after_attn, after_mlp, sublayer, tail_scratch.inject, S);

        hyper_input(mtp_->hyper, after_mlp, tail_scratch.normed, tail_scratch.weight_logits,
                    tail_scratch.low, tail_scratch.mixed, tail_scratch.inject, Phase::Prefill,
                    /*with_inject=*/false);
        cudaMemcpyAsync(final_hidden->data, tail_scratch.mixed.data,
                        static_cast<std::size_t>(final_hidden->numel()) * 2,
                        cudaMemcpyDeviceToDevice, s);
        proposal_argmax(*final_hidden, *logits, *draft_token);
        return;
    }

    Tensor x_last;
    Tensor ah_last;
    if (final_chunk) {
        x_last  = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        ah_last = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
    }

    {
        auto bulk_scope = work_.scope();
        Tensor x;
        Tensor ah;
        mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
        if (final_chunk) {
            const std::size_t column = static_cast<std::size_t>(dimension(config_.hidden_size)) * 2;
            CUDA_CHECK(cudaMemcpy2DAsync(
                x_last.data, column,
                static_cast<const char*>(x.data) + static_cast<std::size_t>(T - 1) * column, column,
                column, 1, cudaMemcpyDeviceToDevice, s));
        }

        Tensor k_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        Tensor v_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        mtp_kv_projection(ah, mtp_->projection, *config_.attention, k_flat, v_flat, work_, s);
        Tensor k = k_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor v = v_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor kn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_key_value_heads), T});
        ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, true, kn, s);
        text_rope(rope_positions, *config_.rope_parameters, kn, s);
        ops::kv_cache_append(kn, v, positions, mtp_kv_.layer_view(0), s);

        if (final_chunk) {
            const std::size_t column_bytes =
                static_cast<std::size_t>(dimension(config_.hidden_size)) * dtype_size(DType::BF16);
            const auto* x_src = static_cast<const unsigned char*>(x.data) +
                                static_cast<std::size_t>(T - 1) * column_bytes;
            const auto* ah_src = static_cast<const unsigned char*>(ah.data) +
                                 static_cast<std::size_t>(T - 1) * column_bytes;
            CUDA_CHECK(
                cudaMemcpyAsync(x_last.data, x_src, column_bytes, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(
                cudaMemcpyAsync(ah_last.data, ah_src, column_bytes, cudaMemcpyDeviceToDevice, s));
        }
    }

    if (final_chunk) {
        Tensor q_flat = work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        Tensor gate_flat =
            work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        mtp_query_gate_projection(ah_last, mtp_->projection, *config_.attention, q_flat, gate_flat,
                                  work_, s);
        Tensor q    = q_flat.view({dimension(config_.attention->head_dim),
                                   dimension(config_.attention->num_attention_heads), 1});
        Tensor gate = gate_flat.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        Tensor qn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, true, qn, s);
        Tensor last_position = positions.slice(0, T - 1, 1);
        Tensor last_rope_position;
        if (rope_positions.ne[1] == 1) {
            last_rope_position = rope_positions.slice(0, T - 1, 1);
        } else {
            last_rope_position = work_.alloc(DType::I32, {1, 3});
            for (int axis = 0; axis < 3; ++axis) {
                const auto* src = static_cast<const std::int32_t*>(rope_positions.data) +
                                  static_cast<std::size_t>(axis) * T + (T - 1);
                auto* dst = static_cast<std::int32_t*>(last_rope_position.data) + axis;
                CUDA_CHECK(
                    cudaMemcpyAsync(dst, src, sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
            }
        }
        text_rope(last_rope_position, *config_.rope_parameters, qn, s);

        Tensor a = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), 1});
        ops::causal_softmax_attention_cached(
            qn, last_position,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            mtp_kv_.layer_view(0), envelope, work_, a, s);
        ops::sigmoid_mul(gate, a, s);

        Tensor o = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        project(a.view({dimension(config_.attention->query_width()), 1}), mtp_->output, o, work_,
                s);
        ops::residual_add(o, x_last, s);

        Tensor mh = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        ops::rmsnorm(x_last, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);
        {
            auto post_mixer_scope = work_.scope();
            ffn(mh, mtp_->ffn, x_last, {}, work_, s, true);
        }
        ops::rmsnorm(x_last, mtp_->final_norm, config_.rms_norm_eps, true, *final_hidden, s);
        proposal_argmax(*final_hidden, *logits, *draft_token);
    }
}

void TextContext::proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens) {
    auto proposal_scope = work_.scope();
    const int T         = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "proposal hidden");
    require_tensor_shape(proposal_tokens, DType::I32, {T}, "proposal tokens");
    require_tensor_window(logits, DType::BF16, dimension(config_.vocab_size), T, "proposal logits");
    nvtx::ScopedRange proposal_range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                                     static_cast<std::uint64_t>(T));
    if (proposal_head_ != nullptr) {
        Tensor proposal_logits = work_.alloc(DType::BF16, {proposal_head_n_, T});
        project(hidden, *proposal_head_, proposal_logits, work_, ctx_.stream);
        ops::argmax(proposal_logits, proposal_tokens,
                    proposal_head_ids_
                        ? proposal_head_n_
                        : dimension(parameters_.model.resources().public_token_count),
                    ctx_.stream);
        if (proposal_head_ids_ != nullptr) {
            ops::proposal_remap_token_ids(proposal_tokens, proposal_head_ids_, proposal_head_n_,
                                          ctx_.stream);
        }
    } else {
        Tensor output_logits = matrix_window(logits, T);
        project(hidden, mtp_->output_head, output_logits, work_,
                     ctx_.stream);
        ops::argmax(output_logits, proposal_tokens,
                    dimension(parameters_.model.resources().public_token_count), ctx_.stream);
    }
}

void TextContext::mtp_forward_batch(const Tensor& ids, const Tensor& hidden,
                                    const Tensor& positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    Tensor& mtp_hidden, int logits_column, Tensor* logits,
                                    Tensor* draft_token, const Tensor* explicit_rope_positions,
                                    const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP batch T must be in [1,prefill_chunk]");
    }
    if (mtp_hidden.ne[1] != T || ids.numel() != static_cast<std::size_t>(T)) {
        std::fprintf(stderr, "[diag] mtp_forward_batch ids={%d,%d} hidden={%d,%d} mtp_hidden={%d,%d} T=%d\n",
                     ids.ne[0], ids.ne[1], hidden.ne[0], hidden.ne[1], mtp_hidden.ne[0],
                     mtp_hidden.ne[1], static_cast<int>(T));
    }
    require_tensor_shape(ids, DType::I32, {T}, "MTP ids");
    require_tensor_shape(positions, DType::I32, {T}, "MTP positions");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T}, "MTP hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "MTP output hidden");
    if (logits_column >= T) { throw std::invalid_argument("MTP logits column out of range"); }
    if (logits_column >= 0) {
        if (logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP logits and draft_token outputs are required");
        }
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP draft token");
    }

    auto position_scope = work_.scope();
    Tensor generated_rope_positions;
    const Tensor* rope_positions = explicit_rope_positions;
    if (rope_positions == nullptr) {
        generated_rope_positions = work_.alloc(DType::I32, {T});
        ops::offset_i32_positions(positions, io_.rope_delta, generated_rope_positions, ctx_.stream);
        rope_positions = &generated_rope_positions;
    } else if (rope_positions->dtype != DType::I32 || rope_positions->ne[0] != T ||
               (rope_positions->ne[1] != 1 && rope_positions->ne[1] != 3) ||
               rope_positions->ne[2] != 1 || rope_positions->ne[3] != 1 ||
               !rope_positions->is_contiguous() || rope_positions->data == nullptr) {
        throw std::invalid_argument("MTP explicit rope positions must be [T] or [T,3]");
    }
    mtp_from_trunk_ = true;
    mtp_forward_core(ids, hidden, positions, *rope_positions, envelope, mtp_hidden,
                     input_embeddings);

    if (logits_column >= 0) {
        auto logits_scope = work_.scope();
        Tensor col        = mtp_hidden.slice(1, logits_column, 1);
        proposal_argmax(col, *logits, *draft_token);
    }
}

void TextContext::mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                                      const Tensor& position,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    require_tensor_shape(token, DType::I32, {1}, "MTP AR token");
    require_tensor_shape(position, DType::I32, {1}, "MTP AR position");
    require_tensor_shape(previous_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                         "MTP AR previous hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                         "MTP AR output hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), 1}, "MTP AR logits");
    require_tensor_shape(draft_token, DType::I32, {1}, "MTP AR draft token");

    auto position_scope  = work_.scope();
    Tensor rope_position = work_.alloc(DType::I32, {1});
    ops::offset_i32_positions(position, io_.rope_delta, rope_position, ctx_.stream);
    mtp_from_trunk_ = false;
    mtp_forward_core(token, previous_hidden, position, rope_position, envelope, mtp_hidden,
                     nullptr);
    auto logits_scope = work_.scope();
    proposal_argmax(mtp_hidden, logits, draft_token);
}

void TextContext::ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                                        const Tensor& rope_positions, const Tensor& kv_table_rows,
                                        const Tensor& linear_state_source_slots,
                                        const Tensor& linear_state_destination_slots,
                                        ops::CausalAttentionExecutionEnvelope envelope,
                                        Tensor& hidden, Tensor& logits) {
    const std::int32_t batch = ids.ne[0];
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("ordinary decode batch size must be in [1,8]");
    }
    require_tensor_shape(ids, DType::I32, {batch}, "ordinary decode ids");
    require_tensor_shape(cache_positions, DType::I32, {batch}, "ordinary decode cache positions");
    require_tensor_shape(rope_positions, DType::I32, {batch}, "ordinary decode RoPE positions");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "ordinary decode KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention source slots");
    require_tensor_shape(linear_state_destination_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention destination slots");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "ordinary decode hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "ordinary decode logits");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> source_binding(active_linear_state_source_slots_,
                                                  &linear_state_source_slots);
        ScopedValue<const Tensor*> destination_binding(active_linear_state_destination_slots_,
                                                       &linear_state_destination_slots);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, 1);

        Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
        decode_profile().begin_step(stream);
        ops::embedding(ids, *embed_, x, stream);
        decode_profile().tick(DecodeStage::Embed);
        NullTap tap;
        run_layers(x, Phase::Verify, tap);
        collapse_hidden(config_, final_norm_, x, hidden, stream);
        project(hidden, *lm_head_, logits, work_, stream);
        decode_profile().tick(DecodeStage::Head);
        decode_profile().end_step();
    }
    work_.reset();
}

template <class Tap>
void TextContext::target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           const Tensor& linear_state_source_slots,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                           Tap& tap) {
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kDFlashDecodeMaximumWidth) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("target verify batch shape is outside the supported domain");
    }
    const std::int32_t columns = width * batch;
    require_tensor_shape(ids, DType::I32, {width, batch}, "target verify batch ids");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "target verify batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "target verify batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "target verify batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "target verify batch KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "target verify batch Linear Attention slots");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "target verify batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), width, batch},
                         "target verify batch logits");
    require_tensor_shape(target_tokens, DType::I32, {width, batch}, "target verify batch tokens");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_source_slots_,
                                                 &linear_state_source_slots);
        ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);

        Tensor x        = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
        Tensor flat_ids = ids.view({columns});
        ops::embedding(flat_ids, *embed_, x, stream);
        if constexpr (Tap::enabled) { tap.begin(x); }
        run_layers(x, Phase::Verify, tap);
        if constexpr (requires { tap.capture_positions(cache_positions, stream); }) {
            tap.capture_positions(cache_positions, stream);
        }
        Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), columns});
        Tensor flat_logits = logits.view({dimension(config_.vocab_size), columns});
        Tensor flat_tokens = target_tokens.view({columns});
        collapse_hidden(config_, final_norm_, x, flat_hidden, stream);
        project(flat_hidden, *lm_head_, flat_logits, work_, stream);
        ops::argmax(flat_logits, flat_tokens,
                    dimension(parameters_.model.resources().public_token_count), stream);
        // Diagnostic: a verify round disagrees with the same tokens decoded one at a time. Print
        // what each column produced together with the column's position and validity, so the
        // disagreement can be attributed to the attention path or to the MTP head.
        if (::getenv("NINFER_DUMP_VERIFY") != nullptr) {
            std::vector<std::int32_t> tokens(static_cast<std::size_t>(columns));
            std::vector<std::int32_t> pos(static_cast<std::size_t>(columns));
            std::vector<std::int32_t> valid(static_cast<std::size_t>(batch));
            std::vector<std::int32_t> inputs(static_cast<std::size_t>(columns));
            cudaMemcpyAsync(tokens.data(), flat_tokens.data, tokens.size() * 4,
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(pos.data(), cache_positions.data, pos.size() * 4,
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(valid.data(), valid_columns.data, valid.size() * 4,
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(inputs.data(), ids.data, inputs.size() * 4, cudaMemcpyDeviceToHost,
                            stream);
            cudaStreamSynchronize(stream);
            std::fprintf(stderr, "[verify] width=%d batch=%d valid=", width, batch);
            for (std::int32_t b = 0; b < batch; ++b) { std::fprintf(stderr, "%d ", valid[b]); }
            std::fprintf(stderr, "\n[verify] inputs:");
            for (std::int32_t c = 0; c < columns; ++c) { std::fprintf(stderr, " %d", inputs[c]); }
            std::fprintf(stderr, "\n[verify] columns:");
            for (std::int32_t c = 0; c < columns; ++c) {
                std::fprintf(stderr, " (p%d:%d)", pos[c], tokens[c]);
            }
            std::fprintf(stderr, "\n");
        }
    }
    work_.reset();
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens) {
    NullTap tap;
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, envelope, hidden, logits, target_tokens,
                             tap);
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                      DFlashFeatureSink& sink) {
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, envelope, hidden, logits, target_tokens,
                             sink);
}

void TextContext::mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                           const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& mtp_hidden) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    // The alignment batch spans the round's verify width (up to V+1); AR steps use width 1.
    if (width <= 0 || width > static_cast<std::int32_t>(kMaximumMtpVerifyDrafts + 1) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("MTP decode batch shape is outside the supported domain");
    }
    require_tensor_shape(ids, DType::I32, {width, batch}, "MTP decode batch ids");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "MTP decode batch target hidden");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "MTP decode batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "MTP decode batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "MTP decode batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "MTP decode batch KV rows");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "MTP decode batch hidden");

    ScopedValue<const Tensor*> backend_binding(active_backend_kv_table_rows_, &kv_table_rows);
    ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
    ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
    mtp_from_trunk_ = true;
    // The MTP head builds one hidden state per call: T is a single sequence's width, so a batch runs
    // the head once per lane with that lane's slices of ids/hidden/positions and its own output.
    const std::int32_t H = dimension(config_.hidden_size);
    for (std::int32_t lane = 0; lane < batch; ++lane) {
        Tensor lane_ids       = ids.slice(1, lane, 1).view({width});
        Tensor lane_hidden    = hidden.slice(2, lane, 1).view({H, width});
        Tensor lane_positions = cache_positions.slice(1, lane, 1).view({width});
        Tensor lane_rope      = rope_positions.slice(1, lane, 1).view({width});
        Tensor lane_out       = mtp_hidden.slice(2, lane, 1).view({H, width});
        Tensor lane_valid     = valid_columns.slice(0, lane, 1);
        Tensor lane_rows      = kv_table_rows.slice(0, lane, 1);
        ScopedValue<const Tensor*> lane_backend_binding(active_backend_kv_table_rows_, &lane_rows);
        ScopedValue<const Tensor*> lane_valid_binding(active_valid_columns_, &lane_valid);
        ScopedValue<std::int32_t> lane_batch_binding(active_sequence_batch_, 1);
        mtp_forward_core(lane_ids, lane_hidden, lane_positions, lane_rope, envelope, lane_out,
                         nullptr);
    }
}

void TextContext::mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens) {
    const std::int32_t batch = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "MTP proposal batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "MTP proposal batch logits");
    require_tensor_shape(draft_tokens, DType::I32, {batch}, "MTP proposal batch tokens");
    proposal_argmax(hidden, logits, draft_tokens);
}


void TextContext::attn_mix(const BlockParameters& w, Tensor& x, int fidx, Phase ph,
                           Tensor* output) {
    const auto& p  = std::get<AttentionParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    if (active_causal_attention_envelope_ == nullptr) {
        throw std::logic_error("Text GQA execution envelope is not set");
    }

    const auto projection = workspace::text_attention_projection(work_, config_, T);

    Tensor q         = projection.query.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_attention_heads), T});
    Tensor gate      = projection.gate.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), T});
    Tensor k         = projection.key.view({dimension(config_.attention->head_dim),
                                            dimension(config_.attention->num_key_value_heads), T});
    Tensor v         = projection.value.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat    = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat    = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat    = v.view({dimension(config_.attention->key_width()), T});
    if (output != nullptr) {
        // Hyper-connection path: `x` is already the hyper-normalized mixer input.
        attention_projection(x, p, q_flat, gate_flat, k_flat, v_flat, work_, s);
    } else if (attention_projection_fuses_rmsnorm(p)) {
        attention_projection(x, {w.input_norm, config_.rms_norm_eps, true}, p, q_flat, gate_flat,
                             k_flat, v_flat, work_, s);
    } else {
        Tensor h = projection.hidden;
        ops::rmsnorm(x, w.input_norm, config_.rms_norm_eps, true, h, s);
        attention_projection(h, p, q_flat, gate_flat, k_flat, v_flat, work_, s);
    }

    const auto results = workspace::text_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});
    ops::rmsnorm(q, p.query_norm, config_.rms_norm_eps, true, qn, s);
    ops::rmsnorm(k, p.key_norm, config_.rms_norm_eps, true, kn, s);
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_rope(rope_for_op, *config_.rope_parameters, qn, kn, s);

    Tensor a = results.attention.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    const Tensor& kv_table_rows =
        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("Text sequence batch binding does not match aggregate columns");
        }
        Tensor q_batch        = qn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_attention_heads), width,
                                         active_sequence_batch_});
        Tensor k_batch        = kn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_key_value_heads), width,
                                         active_sequence_batch_});
        Tensor v_batch        = v.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_key_value_heads), width,
                                        active_sequence_batch_});
        Tensor a_batch        = a.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_attention_heads), width,
                                        active_sequence_batch_});
        Tensor position_batch = cache_positions.view({width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        static const bool kAttendDenseProbe = ::getenv("NINFER_QWEN4_ATTEND_DENSE") != nullptr;
        if (::getenv("NINFER_DUMP_VERIFY") != nullptr && ph == Phase::Verify) {
            static int attn_dump = 0;
            if (attn_dump < 12) {
                ++attn_dump;
                std::fprintf(stderr, "[attn] verify layer=%d sparse=%d batch=%d width=%d\n", fidx,
                             active_sparse_selection_ != nullptr ? 1 : 0,
                             active_sequence_batch_, active_sequence_width_);
            }
        }
        if (active_sparse_selection_ != nullptr && active_sequence_batch_ == 1 &&
            !kAttendDenseProbe) {
            // Qwen4 runs one sequence per round (PLE), so the gather reads that sequence's KV row
            // and the round's columns are laid out exactly like a prefill chunk.
            ops::sparse_attention(
                qn, kn, v, *active_sparse_selection_, cache_positions.view({T}),
                {dimension(config_.attention->head_dim),
                 dimension(config_.attention->num_attention_heads),
                 dimension(config_.attention->num_key_value_heads)},
                static_cast<float>(
                    1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
                batch_text_kv_->batch_layer_view(fidx), kv_table_rows, work_, a, s,
                sparse_scratch_);
        } else {
            ops::causal_softmax_attention(
                q_batch, k_batch, v_batch, position_batch, valid, kv_table_rows,
                {dimension(config_.attention->head_dim),
                 dimension(config_.attention->num_attention_heads),
                 dimension(config_.attention->num_key_value_heads)},
                static_cast<float>(
                    1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
                batch_text_kv_->batch_layer_view(fidx), *active_causal_attention_envelope_, work_,
                a_batch, s);
        }

        } else if (active_sparse_selection_ != nullptr) {
        const PagedKVBatchLayerView sparse_cache_view = batch_text_kv_->batch_layer_view(fidx);
        ops::sparse_attention(
            qn, kn, v, *active_sparse_selection_, cache_positions,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            sparse_cache_view, kv_table_rows, work_, a, s, sparse_scratch_);
    } else {
        ops::causal_softmax_attention(
            qn, kn, v, cache_positions, Tensor{}, kv_table_rows,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            batch_text_kv_->batch_layer_view(fidx), *active_causal_attention_envelope_, work_, a,
            s);

    }
    ops::sigmoid_mul(gate, a, s);

    Tensor gated = a.view({dimension(config_.attention->query_width()), T});
    if (output != nullptr) {
        ops::linear(gated, p.output.weight, *output, p.output.policy, work_, s);
    } else {
        ops::linear_add(gated, p.output.weight, x, p.output.policy, work_, s);
    }
}

void TextContext::gdn_mix(const BlockParameters& w, Tensor& x, int gidx, Phase ph,
                          Tensor* output) {
    // Diagnostic: per-column hash of a GDN intermediate, so the same column can be compared between a
    // batch of one and a batch of two at the same position.
    const auto gdn_probe = [&](const char* tag, const Tensor& t, std::int32_t columns) {
        if (::getenv("NINFER_PROBE_LAYER") == nullptr) { return; }

        const std::int32_t cols    = std::min(8, columns);
        const std::size_t plane    = t.bytes() / static_cast<std::size_t>(std::max(1, columns));
        std::vector<std::int32_t> col_pos(static_cast<std::size_t>(cols), -1);
        if (active_cache_positions_ != nullptr) {
            cudaMemcpy(col_pos.data(), active_cache_positions_->data,
                       col_pos.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
        }
        std::vector<std::uint8_t> bytes(plane);
        for (std::int32_t c = 0; c < cols; ++c) {
            cudaMemcpy(bytes.data(),
                       static_cast<const std::uint8_t*>(t.data) +
                           static_cast<std::size_t>(c) * plane,
                       plane, cudaMemcpyDeviceToHost);
            std::uint64_t hash = 1469598103934665603ull;
            for (const std::uint8_t byte : bytes) { hash ^= byte; hash *= 1099511628211ull; }
            std::fprintf(stderr, "[%s] L=%d cols=%d c=%d pos=%d h=%016llx\n", tag,
                         static_cast<int>(gidx), cols, c, col_pos[static_cast<std::size_t>(c)],
                         static_cast<unsigned long long>(hash));
        }
    };

    const auto& p  = std::get<GdnParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto control = workspace::gdn_control(work_, config_, T);
    Tensor h           = control.hidden;
    Tensor g           = control.g;
    Tensor beta        = control.beta;
    if (output != nullptr) {
        // Hyper-connection path: `x` is already the hyper-normalized mixer input. Gate and beta
        // live in dedicated arena memory: the shared GDN workspace region is reused by the input
        // projection, which would otherwise clobber them before the delta rule reads them.
        h = x;
        Tensor gate_param = work_.alloc(DType::FP32, {dimension(config_.gdn->linear_num_value_heads), T});
        Tensor beta_param = work_.alloc(DType::FP32, {dimension(config_.gdn->linear_num_value_heads), T});
        g    = gate_param;
        beta = beta_param;
        gdn_control_from_hidden(h, p, g, beta, work_, ctx_.execution_view());
    } else {
        gdn_norm_control(x, w.input_norm, config_.rms_norm_eps, p, h, g, beta, work_,
                         ctx_.execution_view());
    }

    const auto projection = workspace::gdn_projection(work_, config_, T);
    Tensor z  = projection.output_gate.view({dimension(config_.gdn->linear_value_head_dim),
                                             dimension(config_.gdn->linear_num_value_heads), T});
    Tensor qc = projection.query;
    Tensor kc = projection.key;
    Tensor vc = projection.value;
    // Every verify step binds its linear-attention state through the device-side slot selectors,
    // whatever the projection is: mixed-format (GGUF) parts compose their projection inside the
    // snapshot Op, and a captured decode graph must not bake in the slot a sequence owns.
    if (ph == Phase::Verify) {
        if (active_sequence_batch_ == 0 || active_linear_state_source_slots_ == nullptr) {
            throw std::logic_error(
                "Verify GDN requires an explicit sequence batch and state slots");
        }
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("GDN sequence batch binding does not match aggregate columns");
        }
        if (gdn_state_action_ == GdnStateAction::UpdateInPlace && width != 1) {
            throw std::logic_error("In-place batched GDN update requires width one");
        }
        Tensor projection_input =
            h.view({dimension(config_.hidden_size), width, active_sequence_batch_});
        Tensor query_output =
            qc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
        Tensor key_output =
            kc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
        Tensor value_output =
            vc.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
        Tensor gate_output =
            z.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
        Tensor conv_states = state_.layer_view(static_cast<std::uint32_t>(gidx)).conv;
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            if (replay_records_ == nullptr) {
                throw std::logic_error("Replay-record GDN has no record storage");
            }
            GdnReplayRecordLayer records = replay_records_->layer(gidx, active_sequence_batch_);
            gdn_projection_record(projection_input, p, *config_.gdn, conv_states, valid,
                                  *active_linear_state_source_slots_, records.conv, query_output,
                                  key_output, value_output, gate_output, work_, s);
        } else {
            gdn_projection_snapshot(projection_input, p, *config_.gdn, conv_states, valid,
                                    *active_linear_state_source_slots_,
                                    *active_linear_state_destination_slots_, query_output,
                                    key_output, value_output, gate_output, work_, s);
        }
    } else {
        Tensor qkv    = workspace::gdn_prefill_conv(work_, config_, T);
        Tensor z_flat = z.view({dimension(config_.gdn->value_width()), T});
        gdn_projection(h, p, qkv, z_flat, work_, s);
        Tensor conv_state_in =
            state_.conv_slot(static_cast<std::uint32_t>(gidx), linear_state_source_slot_);
        Tensor conv_state_out =
            state_.conv_slot(static_cast<std::uint32_t>(gidx), linear_state_destination_slot_);
        ops::causal_conv1d_silu_split(qkv, p.convolution, conv_state_in, conv_state_out, qc, kc, vc,
                                      s);
    }

    gdn_probe("gq", qc, T);
    Tensor q_recurrent = qc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});
    Tensor k_recurrent = kc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});

    Tensor vv = vc.view({dimension(config_.gdn->linear_value_head_dim),
                         dimension(config_.gdn->linear_num_value_heads), T});
    Tensor o  = workspace::gdn_recurrent_output(work_, config_, T)
                   .view({dimension(config_.gdn->linear_value_head_dim),
                          dimension(config_.gdn->linear_num_value_heads), T});
    if (ph == Phase::Verify) {
        Tensor recurrent_states  = state_.layer_view(static_cast<std::uint32_t>(gidx)).recurrent;
        const std::int32_t width = active_sequence_width_;
        Tensor q_batch           = q_recurrent.view({dimension(config_.gdn->linear_key_head_dim),
                                                     dimension(config_.gdn->linear_num_key_heads), width,
                                                     active_sequence_batch_});
        Tensor k_batch           = k_recurrent.view({dimension(config_.gdn->linear_key_head_dim),
                                                     dimension(config_.gdn->linear_num_key_heads), width,
                                                     active_sequence_batch_});
        Tensor v_batch           = vv.view({dimension(config_.gdn->linear_value_head_dim),
                                            dimension(config_.gdn->linear_num_value_heads), width,
                                            active_sequence_batch_});
        Tensor g_batch =
            g.view({dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        Tensor beta_batch = beta.view(
            {dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        Tensor out_batch =
            o.view({dimension(config_.gdn->linear_value_head_dim),
                    dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            GdnReplayRecordLayer records = replay_records_->layer(gidx, active_sequence_batch_);
            ops::gated_delta_net_replay_record(
                q_batch, k_batch, v_batch, g_batch, beta_batch,
                static_cast<float>(
                    1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
                recurrent_states, valid, *active_linear_state_source_slots_, records.key,
                records.value, records.gate, out_batch, s);
        } else {
            ops::gated_delta_net_batch_update(
                q_batch, k_batch, v_batch, g_batch, beta_batch,
                static_cast<float>(
                    1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
                /*normalize_qk=*/true, recurrent_states, *active_linear_state_source_slots_,
                *active_linear_state_destination_slots_, out_batch, s);
        }
        gdn_probe("go", o, T);
        {
        }
    } else {
        Tensor recurrent_state_in =
            state_.recurrent_slot(static_cast<std::uint32_t>(gidx), linear_state_source_slot_);
        Tensor recurrent_state_out =
            state_.recurrent_slot(static_cast<std::uint32_t>(gidx), linear_state_destination_slot_);
        ops::gated_delta_net(
            q_recurrent, k_recurrent, vv, g, beta,
            static_cast<float>(1.0 /
                               std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
            /*normalize_qk=*/true, work_, recurrent_state_in, recurrent_state_out, o, s);
    }

    Tensor on = workspace::gdn_normalized_output(work_, config_, T)
                    .view({dimension(config_.gdn->linear_value_head_dim),
                           dimension(config_.gdn->linear_num_value_heads), T});
    ops::gated_rmsnorm(o, p.norm, z, config_.rms_norm_eps, on, s,
                          config_.gdn_output_gate == OutputGate::Sigmoid);

    gdn_probe("gn", on, T);
    Tensor normalized = on.view({dimension(config_.gdn->value_width()), T});
    // Grouped value-head order is the order Prism folded into gdn/output: no gather needed.
    if (output != nullptr) {
        ops::linear(normalized, p.output.weight, *output, p.output.policy, work_, s);
    } else {
        ops::linear_add(normalized, p.output.weight, x, p.output.policy, work_, s);
    }
}

ops::SparseMoeHints TextContext::next_projection_hints(int layer) const {
    const auto next = static_cast<std::size_t>(layer) + 1;
    return next < parameters_.text.layers.size() ? parameters_.text.layers[next].projection_prefetch
                                                 : ops::SparseMoeHints{};
}

void TextContext::mlp_tail(const BlockParameters& weights, Tensor& x, Phase,
                           const ops::SparseMoeHints& hints, Tensor* output) {
    if (output != nullptr) {
        // Hyper-connection path: `x` is already the hyper-normalized mixer input, and the FFN
        // output is accumulated into a zeroed buffer instead of the residual.
        cudaMemsetAsync(output->data, 0, static_cast<std::size_t>(output->numel()) * 2,
                        ctx_.stream);
        ffn(x, weights.ffn, *output, hints, work_, ctx_.stream);
        return;
    }
    if (ffn_fuses_rmsnorm(weights.ffn)) {
        normalized_ffn({weights.post_attention_norm, config_.rms_norm_eps, true}, weights.ffn, x,
                       work_, ctx_.stream);
        return;
    }
    Tensor h = workspace::post_mixer_hidden(work_, config_, x.ne[1]);
    ops::rmsnorm(x, weights.post_attention_norm, config_.rms_norm_eps, true, h, ctx_.stream);
    ffn(h, weights.ffn, x, hints, work_, ctx_.stream);
}

void TextContext::hyper_input(const HyperConnectionParameters& hyper, const Tensor& residual,
                              Tensor& normed, Tensor& weight_logits, Tensor& low, Tensor& mixed,
                              Tensor& inject, Phase, bool with_inject) {
    const auto& cfg        = *config_.hyper_connection;
    const std::int32_t H   = dimension(config_.hidden_size);
    const std::int32_t T   = residual.ne[1];
    cudaStream_t s         = ctx_.stream;
    // Qwen4 normalizes every hyper-connection stream independently (group size = hidden size);
    // storage is token-major, so the streams of one token are contiguous runs of `H`.
    ops::rmsnorm_grouped(residual, hyper.norm, config_.rms_norm_eps, true, normed, H, s);
    ops::linear(normed, hyper.in_down.weight, low, hyper.in_down.policy, work_, s);
    // Reference: silu(in_down(normed) / hc_count) — the mean is folded into the silu input, not
    // scaled after the up projection.
    ops::silu_scaled(low, 1.0F / static_cast<float>(cfg.count), s);
    ops::linear(low, hyper.in_up.weight, weight_logits, hyper.in_up.policy, work_, s);
    // The sigmoid gate is applied inside the mixer (one launch instead of scaled_sigmoid+hyper_mix).
    ops::hyper_mix_gated(weight_logits, normed, mixed, cfg.count, s);
    if (with_inject) {
        ops::linear(normed, hyper.inject.weight, inject, hyper.inject.policy, work_, s);
    }
}

void TextContext::hyper_apply(Tensor& residual, Tensor& next, const Tensor& output,
                              const Tensor& inject, std::int32_t streams) {
    ops::hyper_inject(residual, output, inject, next, streams, ctx_.stream);
}


void TextContext::ple_commit_verify(const Tensor& counts) {
    if (!config_.ple.has_value() || ple_plan_ == nullptr || !ple_plan_->valid) { return; }
    const auto& config = *config_.ple;
    const std::int32_t H = dimension(config_.hidden_size);
    const std::int32_t S = config_.hyper_connection->count;
    // Verification keeps one row per sequence, so the block commits lane by lane.
    for (std::int32_t lane = 0; lane < ple_plan_->lanes; ++lane) {
        const std::size_t slot = static_cast<std::size_t>(lane);
        if (ple_plan_->record[slot].data == nullptr || ple_plan_->snapshot[slot].data == nullptr) {
            continue;
        }
        Tensor state = ple_plan_->state[slot];
        // The commit op takes one sequence's count, so each lane hands it its own row.
        Tensor lane_counts = counts.slice(0, lane, 1);
        ops::ple_conv_state_commit(ple_plan_->snapshot[slot], ple_plan_->record[slot], lane_counts,
                                   state, S, H, ctx_.stream);
    }
}

void TextContext::ple_inject(const PleParameters& ple, Tensor& wide, Phase phase) {
    const std::int32_t lanes = std::max<std::int32_t>(1, ple_plan_ != nullptr ? ple_plan_->lanes : 1);
    const std::int32_t width = wide.ne[1] / lanes;
    if (width * lanes != wide.ne[1]) {
        throw std::logic_error("text/layers/ple: the round is not a whole number of lanes");
    }
    for (std::int32_t lane = 0; lane < lanes; ++lane) {
        Tensor lane_wide = wide.slice(1, lane * width, width);
        ple_inject_lane(ple, lane_wide, lane, phase);
    }
}

void TextContext::ple_inject_lane(const PleParameters& ple, Tensor& wide,
                                  std::int32_t lane, Phase phase) {
    const auto& config = config_.ple.value();
    const std::int32_t T = wide.ne[1];
    const std::size_t slot = static_cast<std::size_t>(lane);
    if (ple_plan_ == nullptr || !ple_plan_->valid || ple_plan_->embedding[slot].data == nullptr ||
        ple_plan_->embedding[slot].ne[1] < T) {
        throw std::runtime_error("text/layers/ple: the round has no staged n-gram embedding");
    }
    const std::int32_t H = dimension(config_.hidden_size);
    const std::int32_t S = config_.hyper_connection->count;
    const std::int32_t R = S * H;
    if (wide.ne[0] != R) {
        throw std::logic_error("text/layers/ple: residual is not the hyper-connection width");
    }

    auto workspace_scope = work_.scope();
    Tensor embedding     = ple_plan_->embedding[slot].slice(1, 0, T);

    // Qwen4 normalizes every hyper-connection stream independently (group size = hidden size),
    // so the 8192-wide PLE norms are four 2048-wide normalizations, not one over all streams.
    auto group_rmsnorm = [&](const Tensor& src, const Tensor& weight, Tensor& dst) {
        ops::rmsnorm_grouped(src, weight, config_.rms_norm_eps, /*unit_offset=*/true, dst, H,
                             ctx_.stream);
    };

    Tensor key = workspace::matrix(work_, DType::BF16, R, T);
    ops::linear(embedding, ple.key.weight, key, ple.key.policy, work_, ctx_.stream);
    Tensor key_normed = workspace::matrix(work_, DType::BF16, R, T);
    group_rmsnorm(key, ple.norm_key, key_normed);
    Tensor query_normed = workspace::matrix(work_, DType::BF16, R, T);
    group_rmsnorm(wide, ple.norm_query, query_normed);
    Tensor gate  = workspace::matrix(work_, DType::FP32, S, T);
    Tensor value = workspace::matrix(work_, DType::BF16, H, T);
    ops::ple_gate(key_normed, query_normed, gate, H, ctx_.stream);
    ops::linear(embedding, ple.value.weight, value, ple.value.policy, work_, ctx_.stream);
    Tensor gated = workspace::matrix(work_, DType::BF16, R, T);
    ops::ple_scale(value, gate, gated, S, H, ctx_.stream);
    Tensor normed = workspace::matrix(work_, DType::BF16, R, T);
    group_rmsnorm(gated, ple.norm_conv, normed);

    const std::int32_t state_length =
        (config.conv_kernel_size - 1) * config.ngram_size;
    if (ple_plan_->state[slot].ne[0] != R || ple_plan_->state[slot].ne[1] != state_length) {
        throw std::logic_error("text/layers/ple: staged conv state has the wrong shape");
    }
    Tensor state = ple_plan_->state[slot];
    Tensor output = workspace::matrix(work_, DType::BF16, R, T);
    ops::ple_conv(gated, normed, ple.convolution, state, output, config.ngram_size, S, H,
                  ctx_.stream);
    if (ple_plan_->runtime[slot] != nullptr) {
        // Keep the rewind ring current so a continuation checkpoint that sits a few tokens behind
        // this round's end can still rebuild the convolution history at its own frontier. The
        // slot comes from the device positions, so a captured round body stays valid.
        const Tensor& round_positions =
            active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
        // This lane's own columns: a decode round carries one position per lane, a chunk one per
        // token, so the lane's slice starts at lane * T.
        const Tensor lane_positions = round_positions.ne[0] == T
                                          ? round_positions
                                          : round_positions.slice(0, lane * T, T);
        record_ple_history(*ple_plan_->runtime[slot], normed, lane_positions, ctx_.stream);
    }
    if (phase != Phase::Prefill && ple_plan_->record[slot].data != nullptr &&
        ple_plan_->snapshot[slot].data != nullptr && ple_plan_->record[slot].ne[1] >= T) {
        // Speculative verification folds every column into the state; keep the pre-round copy and
        // the per-column normalized values so the accepted prefix can be rebuilt afterwards.
        const std::size_t state_bytes = static_cast<std::size_t>(R) *
                                        static_cast<std::size_t>(state_length) * 2;
        const std::size_t record_bytes =
            static_cast<std::size_t>(R) * static_cast<std::size_t>(T) * 2;
        cudaMemcpyAsync(ple_plan_->snapshot[slot].data, state.data, state_bytes,
                        cudaMemcpyDeviceToDevice, ctx_.stream);
        cudaMemcpyAsync(ple_plan_->record[slot].data, normed.data, record_bytes,
                        cudaMemcpyDeviceToDevice, ctx_.stream);
    }
    ops::ple_conv_state_update(normed, state, S, H, ctx_.stream);
    ops::residual_add(output, wide, ctx_.stream);
    (void)phase;
}

namespace {

// Sparse-route breakdown: how much of a decode step goes to the indexer (scores, top-k, selection)
// and how much to the attention that consumes it. The events are recorded and resolved at exit
// instead of being synchronised per layer: a per-layer sync would make the host wait, leave the GPU
// idle, and charge that idle time to whichever kernel came next.
struct SparseProfile {
    // Events are created once: creating one per mark costs tens of microseconds and lands inside the
    // very interval being measured, which is how a 0.386 ms layer first read as 1.3 ms.
    static constexpr std::size_t kPool = 16384;
    std::vector<cudaEvent_t> pool;
    std::vector<cudaEvent_t> marks;
    bool on = ::getenv("NINFER_PROFILE_SPARSE") != nullptr;

    SparseProfile() {
        if (!on) { return; }
        pool.resize(kPool, nullptr);
        for (auto& e : pool) { cudaEventCreate(&e); }
    }
    void mark(cudaStream_t stream) {
        if (!on || marks.size() >= pool.size()) { return; }
        cudaEvent_t e = pool[marks.size()];
        cudaEventRecord(e, stream);
        marks.push_back(e);
    }
    ~SparseProfile() {
        if (!on || marks.size() < 4) { return; }
        // Marks alternate: indexer start, indexer end, attention start, attention end, ... so the
        // pairs below are (indexer, attention) per (layer, step).
        double indexer_ms = 0.0;
        double attn_ms = 0.0;
        for (std::size_t i = 0; i + 1 < marks.size(); i += 2) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, marks[i], marks[i + 1]) != cudaSuccess) { continue; }
            if ((i / 2) % 2 == 0) {
                indexer_ms += static_cast<double>(ms);
            } else {
                attn_ms += static_cast<double>(ms);
            }
        }
        const double pairs = static_cast<double>(marks.size()) / 4.0;
        if (pairs <= 0.0) { return; }
        const double per_call_indexer = indexer_ms / pairs;
        const double per_call_attn = attn_ms / pairs;
        std::fprintf(stderr,
                     "[prof] indexer %.3f ms/layer  attn %.3f ms/layer  layers=%zu  "
                     "attn_share=%.0f%%\n",
                     per_call_indexer, per_call_attn, marks.size() / 2,
                     100.0 * per_call_attn / (per_call_attn + per_call_indexer));
    }
};

SparseProfile& sparse_profile() {
    static SparseProfile profiler;
    return profiler;
}

} // namespace

template <class Tap>

void TextContext::run_layers(Tensor& x, Phase ph, Tap& tap) {
    const bool prefill = ph == Phase::Prefill;
    if (!config_.hyper_connection.has_value()) {
        for (std::size_t layer = 0; layer < parameters_.text.layers.size(); ++layer) {
            const auto& block  = parameters_.text.layers[layer];
            const bool full    = config_.layer_types[layer] == MixerKind::FullAttention;
            const auto compact = dimension(config_.compact_layer_indices[layer]);
            nvtx::ScopedRange layer_range(
                full ? (prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull)
                     : (prefill ? nvtx::Name::PrefillLayerGdn : nvtx::Name::VerifyLayerGdn),
                full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
            try {
                {
                    nvtx::ScopedRange mixer_range(
                        full ? (prefill ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
                             : (prefill ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
                        full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
                    auto scope = work_.scope();
                    if (full) {
                        attn_mix(block, x, compact, ph);
                    } else {
                        gdn_mix(block, x, compact, ph);
                    }
                }
                {
                    nvtx::ScopedRange range(prefill ? nvtx::Name::PrefillPostMixer
                                                    : nvtx::Name::VerifyPostMixer,
                                            nvtx::Category::PostMixer, layer);
                    auto scope = work_.scope();
                    mlp_tail(block, x, ph, next_projection_hints(static_cast<int>(layer)));
                }
                if constexpr (Tap::enabled) {
                    tap.capture_layer(static_cast<int>(layer), x, ctx_.stream);
                }
            } catch (const std::exception& error) {
                throw std::runtime_error("text/layers/" + std::to_string(layer) +
                                         (prefill ? " prefill" : " verify") +
                                         " columns=" + std::to_string(x.ne[1]) + ": " +
                                         error.what());
            }
        }
        return;
    }

    // Qwen4: the residual is a wide (hc_count x hidden) stream, every sublayer reads a mixed 2048
    // hidden and writes its output back into the stream through a per-stream gate.
    const auto& hyper   = *config_.hyper_connection;
    const std::int32_t H = dimension(config_.hidden_size);
    const std::int32_t T = x.ne[1];
    auto scratch         = workspace::hyper_scratch(work_, config_, T);
    Tensor wide_a        = workspace::matrix(work_, DType::BF16, H * hyper.count, T);
    Tensor wide_b        = workspace::matrix(work_, DType::BF16, H * hyper.count, T);
    Tensor sublayer      = workspace::matrix(work_, DType::BF16, H, T);
    ops::repeat_streams(x, wide_a, hyper.count, ctx_.stream);
    Tensor* current = &wide_a;
    Tensor* next    = &wide_b;
    std::int32_t full_ordinal = 0;
    for (std::size_t layer = 0; layer < parameters_.text.layers.size(); ++layer) {
                // Diagnostic: per-column hash of one sublayer's tensor, so a batch of two can be
                // compared against a batch of one at the same point in the same block.
                const auto probe_cols = [&](const char* tag, const Tensor& t) {
                    if (::getenv("NINFER_PROBE_LAYER") == nullptr) { return; }
                    // [hidden, width, batch]: a lane's column is in ne[2], so the column count is
                    // width * batch. Using ne[1] alone hashes every lane of a batch into one column.
                    const std::int32_t columns = t.ne[1] * t.ne[2];
                    const std::int32_t cols    = std::min(8, columns);
                    const std::size_t plane =
                        t.bytes() / static_cast<std::size_t>(std::max(1, columns));
                    std::vector<std::int32_t> col_pos(static_cast<std::size_t>(cols), -1);
                    if (active_cache_positions_ != nullptr) {
                        cudaMemcpy(col_pos.data(), active_cache_positions_->data,
                                   col_pos.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
                    }
                    // The probe copies on the default stream while the model runs on ctx_.stream, a
                    // non-blocking stream: without this the copy can execute before the kernels that
                    // produce the tensor have finished, and the hash then describes whatever the
                    // buffer held at an arbitrary point. That is what made two runs of the same binary
                    // on the same comparison disagree.
                    cudaStreamSynchronize(ctx_.stream);
                    std::vector<std::uint8_t> bytes(plane);
                    for (std::int32_t c = 0; c < cols; ++c) {
                        cudaMemcpy(bytes.data(),
                                       static_cast<const std::uint8_t*>(t.data) +
                                           static_cast<std::size_t>(c) * plane,
                                       plane, cudaMemcpyDeviceToHost);
                        std::uint64_t hash = 1469598103934665603ull;
                        for (const std::uint8_t byte : bytes) {
                                hash ^= byte;
                                hash *= 1099511628211ull;
                        }
                        std::fprintf(stderr, "[%s] L=%d cols=%d c=%d pos=%d h=%016llx\n", tag,
                                         static_cast<int>(layer), cols, c,
                                         col_pos[static_cast<std::size_t>(c)],
                                         static_cast<unsigned long long>(hash));
                    }
                };
        const auto& block  = parameters_.text.layers[layer];
        const bool full    = config_.layer_types[layer] == MixerKind::FullAttention;
        const auto compact = dimension(config_.compact_layer_indices[layer]);
        nvtx::ScopedRange layer_range(
            full ? (prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull)
                 : (prefill ? nvtx::Name::PrefillLayerGdn : nvtx::Name::VerifyLayerGdn),
            full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
        try {
            if (block.ple) { ple_inject(*block.ple, *current, ph); }
            {
                nvtx::ScopedRange mixer_range(
                    full ? (prefill ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
                         : (prefill ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
                    full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
                auto scope = work_.scope();
                probe_cols("inp", *current);
                hyper_input(block.attn_hyper, *current, scratch.normed, scratch.weight_logits,
                            scratch.low, scratch.mixed, scratch.inject, ph);
                if (!prefill) { decode_profile().tick(DecodeStage::HyperMixer); }

                if (full && config_.qsa.has_value() && indexer_sequence_ != nullptr &&
                    indexer_sequence_->sparse_allowed) {
                    const auto* attention = std::get_if<AttentionParameters>(&block.mixer);
                    if (attention != nullptr && attention->indexer.has_value()) {
                        const Tensor& index_positions =
                            active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
                        // Sized for the plan's budget, which is constant; how many of those rows a
                        // step fills is decided on the device.
                        Tensor selection = workspace::matrix(
                            work_, DType::I32,
                            static_cast<std::int32_t>(config_.qsa->budget +
                                                      config_.qsa->group_size - 1),
                            T);
                        const RopeConfig& rope = *config_.rope_parameters;
                        SparseProfile& prof = sparse_profile();
                        if (prof.on) { prof.mark(ctx_.stream); }
                        indexer_prefill(
                            *attention->indexer, *config_.qsa, rope.rope_theta,
                            static_cast<std::int32_t>(rope.rotary_dim), config_.rms_norm_eps,
                            scratch.mixed, index_positions, round_start_,
                            indexer_sequence_->layers[static_cast<std::size_t>(full_ordinal)],
                            selection, work_, ctx_.stream,
                            static_cast<const std::int32_t*>(indexer_sequence_->step.p),
                            indexer_sequence_->step_host);
                        if (prof.on) { prof.mark(ctx_.stream); }
                        if (!prefill) { decode_profile().tick(DecodeStage::Indexer); }
                        const auto& indexer_layer =
                            indexer_sequence_->layers[static_cast<std::size_t>(full_ordinal)];
                        if (indexer_layer.groups > static_cast<std::int32_t>(config_.qsa->budget) /
                                                      config_.qsa->group_size) {
                            active_sparse_selection_ = &selection;
                        }
                    }
                }
                if (full) {
                    SparseProfile& prof2 = sparse_profile();
                    if (prof2.on) { prof2.mark(ctx_.stream); }
                    attn_mix(block, scratch.mixed, compact, ph, &sublayer);
                    if (prof2.on) { prof2.mark(ctx_.stream); }
                    active_sparse_selection_ = nullptr;
                } else {
                probe_cols("norm", scratch.normed);
                probe_cols("mixin", scratch.mixed);
                    gdn_mix(block, scratch.mixed, compact, ph, &sublayer);
                }
                if (!prefill) {
                    decode_profile().tick(full ? DecodeStage::Attn : DecodeStage::Gdn);
                }
                probe_cols("sub", sublayer);
                hyper_apply(*current, *next, sublayer, scratch.inject, hyper.count);
                if (!prefill) { decode_profile().tick(DecodeStage::Apply); }
            }
            std::swap(current, next);
            {
                nvtx::ScopedRange range(prefill ? nvtx::Name::PrefillPostMixer
                                                : nvtx::Name::VerifyPostMixer,
                                        nvtx::Category::PostMixer, layer);
                auto scope = work_.scope();
                hyper_input(block.mlp_hyper, *current, scratch.normed, scratch.weight_logits,
                            scratch.low, scratch.mixed, scratch.inject, ph);
                if (!prefill) { decode_profile().tick(DecodeStage::HyperMlp); }
                mlp_tail(block, scratch.mixed, ph, next_projection_hints(static_cast<int>(layer)),
                         &sublayer);
                if (!prefill) { decode_profile().tick(DecodeStage::Mlp); }
                hyper_apply(*current, *next, sublayer, scratch.inject, hyper.count);
                if (!prefill) { decode_profile().tick(DecodeStage::Apply); }
            }
            std::swap(current, next);
            if constexpr (Tap::enabled) {
                tap.capture_layer(static_cast<int>(layer), *current, ctx_.stream);
            }
            // Diagnostic: FNV-1a per column after every block, so a lane's own column in a batched
            // round can be compared against the same column in that lane's solo run. Hashing a fixed
            // prefix of columns is not enough: a batch packs several lanes into those columns.
            if (::getenv("NINFER_PROBE_LAYER") != nullptr) {
                const std::int32_t columns = std::min(8, current->ne[1]);
                const std::size_t plane =
                    current->bytes() / static_cast<std::size_t>(std::max(1, current->ne[1]));
                std::vector<std::uint8_t> bytes(plane);
                // The position of each column, so a batched round can be matched against the solo
                // round that reached the same position instead of being compared blind.
                std::vector<std::int32_t> col_pos(static_cast<std::size_t>(columns), -1);
                if (active_cache_positions_ != nullptr) {
                    cudaMemcpy(col_pos.data(), active_cache_positions_->data,
                               col_pos.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
                }
                for (std::int32_t c = 0; c < columns; ++c) {
                    cudaMemcpy(bytes.data(),
                               static_cast<const std::uint8_t*>(current->data) +
                                   static_cast<std::size_t>(c) * plane,
                               plane, cudaMemcpyDeviceToHost);
                    std::uint64_t hash = 1469598103934665603ull;
                    for (const std::uint8_t byte : bytes) {
                        hash ^= byte;
                        hash *= 1099511628211ull;
                    }
                    std::fprintf(stderr, "[layer] %s L=%d cols=%d c=%d pos=%d h=%016llx\n",
                                 prefill ? "pre" : "dec", static_cast<int>(layer), current->ne[1],
                                 c, col_pos[static_cast<std::size_t>(c)],
                                 static_cast<unsigned long long>(hash));
                }
            }
            if (full) { ++full_ordinal; }
        } catch (const std::exception& error) {
            throw std::runtime_error("text/layers/" + std::to_string(layer) +
                                     (prefill ? " prefill" : " verify") +
                                     " columns=" + std::to_string(x.ne[1]) + ": " + error.what());
        }
    }
    // Qwen4 MTP drafts from the wide residual, which the collapsed output no longer carries.
    if (mtp_ != nullptr && parameters_.mtp->fc_hidden.weight.qdata != nullptr) {
        const std::size_t wide_bytes = static_cast<std::size_t>(current->numel()) * 2;
        ensure_mtp_plane(mtp_wide_, mtp_wide_owned_, mtp_scratch_.wide, mtp_scratch_.wide_bytes,
                         wide_bytes);
        cudaMemcpyAsync(mtp_wide_.p, current->data, wide_bytes, cudaMemcpyDeviceToDevice,
                        ctx_.stream);
    }
    // Final hyper-connection mixer (no injection): the wide stream collapses back to one hidden.
    hyper_input(parameters_.text.hyper, *current, scratch.normed, scratch.weight_logits,
                scratch.low, scratch.mixed, scratch.inject, ph, /*with_inject=*/false);
    cudaMemcpyAsync(x.data, scratch.mixed.data,
                    static_cast<std::size_t>(scratch.mixed.numel()) * 2, cudaMemcpyDeviceToDevice,
                    ctx_.stream);
}

void TextContext::run_layers(Tensor& x, Phase ph) {
    NullTap tap;
    run_layers(x, ph, tap);
}

template <class Tap>
PrefillChunkResult
TextContext::prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                          const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end) {
    runtime::ExecutionTimingRecorder timing;
    if (ids.empty()) { throw std::invalid_argument("TextContext::prefill requires tokens"); }
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill token count exceeds int32");
    }
    cudaStream_t s           = ctx_.stream;
    const int T              = static_cast<int>(ids.size());
    const int chunk          = static_cast<int>(prefill_chunk_);
    const std::uint32_t base = text_kv_base_;

    if (text_prefill != nullptr) {
        if (multimodal != nullptr || base != text_prefill->begin ||
            text_prefill->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("text prefill chunk does not match its full prompt");
        }
    }
    if (multimodal != nullptr) {
        if (base != multimodal->begin ||
            multimodal->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("multimodal prefill suffix does not match its cache base");
        }
        if (multimodal->positions.size() != 3 * multimodal->token_ids.size()) {
            throw std::invalid_argument("multimodal positions must have shape [3,T]");
        }
        if (multimodal->vision == nullptr) {
            throw std::invalid_argument("multimodal prefill requires a Vision session");
        }
        rope_delta_ = multimodal->rope_delta;
    } else if (text_kv_base_ == 0) {
        rope_delta_ = 0;
    }
    ops::set_i32_scalar(io_.rope_delta, rope_delta_, s);

    // Prefix-append prefill continues an existing cache: positions are absolute (start at the
    // resident length) and KV/GDN state is not reset. For a reset prefill base == 0.
    if (static_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(T) >
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill absolute position exceeds int32");
    }
    const int base_i = static_cast<int>(base);

    const std::int64_t base64    = static_cast<std::int64_t>(base);
    const std::int64_t split_abs = prefill_split_frontier_;
    const bool has_split = split_abs > base64 && split_abs <= base64 + static_cast<std::int64_t>(T);
    const int split_rel  = has_split ? static_cast<int>(split_abs - base64) : -1;
    const bool prepare_mtp_prompt = mtp_enabled() && io_.mtp.has_value();
    if (prepare_mtp_prompt &&
        mtp_proposal_extent_ > static_cast<std::uint32_t>(io_.mtp->draft_tokens.ne[0])) {
        throw std::logic_error("MTP proposal extent exceeds the configured draft window");
    }
    int t0 = 0;
    for (; t0 < T;) {
        int len = std::min(chunk, T - t0);
        if (split_rel > 0 && t0 < split_rel && t0 + len > split_rel) { len = split_rel - t0; }
        work_.reset();

        VisionChunk vision_chunk;
        const std::uint32_t prompt_t0 = base + static_cast<std::uint32_t>(t0);
        if (multimodal != nullptr) {
            if (multimodal->vision == nullptr) {
                throw std::logic_error("multimodal prefill has no Vision session");
            }
            vision_chunk =
                multimodal->vision->prepare_chunk(prompt_t0, static_cast<std::uint32_t>(len));
            len = vision_chunk.length;
        }
        const bool is_last = finalize_at_end && (t0 + len == T);
        nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                      static_cast<std::uint64_t>(len));

        {
            std::vector<std::int32_t> local_scatter_indices;
            std::int32_t visual_begin = 0;
            if (vision_chunk.control != nullptr) {
                const auto scatter =
                    std::span<const std::int32_t>(vision_chunk.control->scatter_indices);
                const auto begin = std::lower_bound(scatter.begin(), scatter.end(), prompt_t0);
                const auto end   = std::lower_bound(begin, scatter.end(), prompt_t0 + len);
                const auto count = static_cast<std::int32_t>(end - begin);
                visual_begin     = static_cast<std::int32_t>(begin - scatter.begin());
                local_scatter_indices.resize(static_cast<std::size_t>(count));
                for (std::int32_t i = 0; i < count; ++i) {
                    local_scatter_indices[static_cast<std::size_t>(i)] =
                        begin[i] - static_cast<std::int32_t>(prompt_t0);
                }
            }

            const std::int32_t rope_axes = multimodal != nullptr ? 3 : (rope_delta_ != 0 ? 1 : 0);
            const auto roots             = workspace::text_prefill_roots(
                work_, config_, len, rope_axes,
                static_cast<std::int32_t>(local_scatter_indices.size()));
            Tensor ids_device = roots.ids;
            copy_i32(ids.data() + t0, ids_device, s);

            Tensor positions = roots.positions;
            ops::fill_i32_positions(positions, base_i + t0, s);

            Tensor rope_positions = positions;
            std::vector<std::int32_t> rope_positions_host;
            if (multimodal != nullptr) {
                rope_positions = roots.rope_positions;
                rope_positions_host.resize(static_cast<std::size_t>(3) * len);
                const std::size_t prompt_tokens = multimodal->token_ids.size();
                for (int axis = 0; axis < 3; ++axis) {
                    const auto* src = multimodal->positions.data() +
                                      static_cast<std::size_t>(axis) * prompt_tokens + prompt_t0;
                    std::copy_n(src, len,
                                rope_positions_host.data() + static_cast<std::size_t>(axis) * len);
                }
                copy_i32(rope_positions_host.data(), rope_positions, s);
            } else if (rope_delta_ != 0) {
                rope_positions = roots.rope_positions;
                ops::offset_i32_positions(positions, io_.rope_delta, rope_positions, s);
            }
            ScopedPositions scoped_cache(active_cache_positions_, positions);
            ScopedPositions scoped_rope(active_rope_positions_, rope_positions);
            const auto visible = static_cast<std::uint32_t>(base_i + t0 + len);
            const ops::CausalAttentionExecutionEnvelope chunk_envelope{visible, visible};
            ScopedEnvelope scoped_envelope(active_causal_attention_envelope_, chunk_envelope);

            Tensor x = roots.residual;
            ops::embedding(ids_device, *embed_, x, s);
            if (!local_scatter_indices.empty()) {
                Tensor indices_device = roots.scatter_indices;
                copy_i32(local_scatter_indices.data(), indices_device, s);
                Tensor embeddings = vision_chunk.embeddings.slice(
                    1, visual_begin, static_cast<std::int32_t>(local_scatter_indices.size()));
                ops::scatter(embeddings, indices_device, x, s);
            }
            if constexpr (Tap::enabled) { tap.begin(x); }
            run_layers(x, Phase::Prefill, tap);
            if constexpr (requires { tap.capture_positions(positions, s); }) {
                tap.capture_positions(positions, s);
            }

            Tensor xf = prefill_hidden_.data != nullptr
                            ? matrix_window(prefill_hidden_, len)
                            : work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
            collapse_hidden(config_, final_norm_, x, xf, s);

            if (is_last) {
                Tensor last_xf = xf.slice(1, len - 1, 1);
                Tensor logits  = matrix_window(io_.logits, 1);
                project(last_xf, *lm_head_, logits, work_, s);

                // Set io_.pos to the bonus token's absolute position (base + T) before picking so
                // the sampler RNG is keyed by it (prefill purpose keeps it distinct from the first
                // decode step, which reuses the same io_.pos).
                ops::set_i32_scalar(io_.pos, base_i + T, s);
                ops::set_i32_scalar(io_.rope_pos, base_i + T + rope_delta_, s);
                if (sampling_config_ != nullptr) {
                    ops::sample(logits, io_.token,
                                dimension(parameters_.model.resources().public_token_count),
                                sampling_config_, io_.pos, ops::kSamplePurposePrefill, work_, s);
                } else {
                    ops::argmax(logits, io_.token,
                                dimension(parameters_.model.resources().public_token_count), s);
                }
            }

            if (prepare_mtp_prompt) {
                const std::uint32_t alignment_tokens =
                    multimodal != nullptr ? static_cast<std::uint32_t>(multimodal->token_ids.size())
                    : text_prefill != nullptr
                        ? static_cast<std::uint32_t>(text_prefill->token_ids.size())
                        : static_cast<std::uint32_t>(T);
                const std::uint32_t alignment_begin =
                    multimodal != nullptr || text_prefill != nullptr
                        ? prompt_t0
                        : static_cast<std::uint32_t>(t0);
                const qwen4_moe::MtpAlignmentWindow mtp_window = qwen4_moe::plan_mtp_alignment_window(
                    alignment_tokens, alignment_begin, static_cast<std::uint32_t>(len));
                const std::span<const int> alignment_ids =
                    multimodal != nullptr     ? multimodal->token_ids
                    : text_prefill != nullptr ? text_prefill->token_ids
                                              : ids;
                const int prompt_columns =
                    len - static_cast<int>(mtp_window.final_column_uses_generated_token);
                Tensor mtp_ids = work_.alloc(DType::I32, {len});
                if (prompt_columns != 0) {
                    Tensor prompt_mtp_ids = mtp_ids.slice(0, 0, prompt_columns);
                    copy_i32(alignment_ids.data() + mtp_window.shifted_embedding_begin,
                             prompt_mtp_ids, s);
                }
                if (mtp_window.final_column_uses_generated_token) {
                    Tensor generated_mtp_id = mtp_ids.slice(0, len - 1, 1);
                    CUDA_CHECK(cudaMemcpyAsync(generated_mtp_id.data, io_.token.data,
                                               sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
                }

                Tensor mtp_input_embeddings;
                const Tensor* mtp_input_embeddings_ptr = nullptr;
                if (multimodal != nullptr) {
                    mtp_input_embeddings =
                        work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
                    ops::embedding(mtp_ids, *embed_, mtp_input_embeddings, s);
                    if (vision_chunk.control != nullptr) {
                        const qwen4_moe::MtpVisualOverlap overlap = qwen4_moe::shifted_visual_overlap(
                            vision_chunk.control->scatter_indices, alignment_tokens, mtp_window);
                        if (!overlap.empty()) {
                            Tensor shifted_indices = workspace::visual_scatter_indices(
                                work_, static_cast<std::int32_t>(overlap.size()));
                            qwen4_moe::detail::scatter_shifted_visual_embeddings(
                                mtp_input_embeddings, vision_chunk.embeddings, overlap,
                                shifted_indices, s);
                        }
                    }
                    mtp_input_embeddings_ptr = &mtp_input_embeddings;
                }
                if (is_last && mtp_proposal_extent_ != 0) {
                    Tensor logits = matrix_window(io_.logits, 1);
                    Tensor draft0 = io_.mtp->draft_tokens.slice(0, 0, 1);
                    mtp_prefill_chunk(mtp_ids, xf, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, true, &io_.mtp->ar_hidden,
                                      &logits, &draft0);

                    Tensor ar_position = io_.mtp->position.slice(0, 0, 1);
                    ops::set_i32_scalar(ar_position, base_i + T, s);
                    for (int i = 1; i < static_cast<int>(mtp_proposal_extent_); ++i) {
                        Tensor prev_token = io_.mtp->draft_tokens.slice(0, i - 1, 1);
                        Tensor next_token = io_.mtp->draft_tokens.slice(0, i, 1);
                        Tensor next_hidden =
                            work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
                        const auto ar_visible = static_cast<std::uint32_t>(base_i + T + i);
                        const ops::CausalAttentionExecutionEnvelope ar_envelope{ar_visible,
                                                                                ar_visible};
                        mtp_forward_ar_step(prev_token, io_.mtp->ar_hidden, ar_position,
                                            ar_envelope, next_hidden, logits, next_token);
                        CUDA_CHECK(cudaMemcpyAsync(io_.mtp->ar_hidden.data, next_hidden.data,
                                                   io_.mtp->ar_hidden.bytes(),
                                                   cudaMemcpyDeviceToDevice, s));
                        ops::increment_i32_scalar(ar_position, s);
                    }
                } else {
                    mtp_prefill_chunk(mtp_ids, xf, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, false, nullptr, nullptr,
                                      nullptr);
                }
            }

            if (split_rel > 0 && t0 + len == split_rel &&
                rewrite_checkpoint_hidden_output_ != nullptr) {
                require_tensor_shape(*rewrite_checkpoint_hidden_output_, DType::BF16,
                                     {dimension(config_.hidden_size), 1},
                                     "rewrite checkpoint hidden output");
                const Tensor checkpoint_hidden = xf.slice(1, len - 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(rewrite_checkpoint_hidden_output_->data,
                                           checkpoint_hidden.data, checkpoint_hidden.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
            }
        }

        if constexpr (requires { tap.consume_prefill_chunk(len, false); }) {
            work_.reset();
            tap.consume_prefill_chunk(len, split_rel > 0 && t0 + len == split_rel);
        }

        t0 += len;
        break;
    }

    prefill_split_frontier_ = -1;

    timing.begin_wait();
    ctx_.synchronize();
    timing.end_wait();
    work_.reset();
    return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(t0),
                              .finalized        = finalize_at_end && t0 == T,
                              .timing           = timing.finish()};
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    NullTap tap;
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen4_moe::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    NullTap tap;
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen4_moe::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, sink,
                        finalize_at_end);
}

} // namespace ninfer::models::qwen4_moe::execution



