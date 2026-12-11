#pragma once
#include "models/qwen4_moe/program/internal.h"


#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sparse_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/sparse_moe.h"
#include "models/qwen4_moe/execution/indexer.h"
#include "models/qwen4_moe/execution/ple_stage.h"
#include "models/qwen4_moe/state/decoder_state.h"
#include "models/qwen4_moe/frontend/prepared_prompt.h"
#include "models/qwen4_moe/program/round_buffers.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {

using Phase = qwen4_moe::TextPhase;

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

struct NullTap {
    static constexpr bool enabled = false;
};

struct PrefillChunkResult {
    std::uint32_t processed_tokens = 0;
    bool finalized                 = false;
    runtime::ExecutionTiming timing;
};

struct DFlashFeatureSink {
    static constexpr bool enabled = true;
    using PrefillConsumer         = std::function<void(const Tensor&, const Tensor&, bool)>;

    Tensor* features                  = nullptr;
    Tensor* positions                 = nullptr;
    Tensor* batch_features            = nullptr;
    const Tensor* batch_lanes         = nullptr;
    const Tensor* batch_valid_columns = nullptr;
    std::int32_t batch_width          = 0;
    std::int32_t batch_size           = 0;
    std::span<const std::uint32_t> layers;
    PrefillConsumer consume_prefill;
    std::uint32_t captured_mask = 0;
    std::int32_t active_tokens  = 0;

    void begin(const Tensor& value);
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream);
    void consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint);
};

class VisionPrefillSession;

// Non-owning view of one MTP plane (see MtpScratch).
struct MtpPlane {
    void* p           = nullptr;
    std::size_t bytes = 0;
};

// Fixed MTP planes: wide residual, recurrent state and the embedded draft token. The Program
// allocates them once so a captured round body refers to stable addresses.
struct MtpScratch {
    void* wide        = nullptr;
    std::size_t wide_bytes  = 0;
    void* state       = nullptr;
    std::size_t state_bytes = 0;
    void* embed       = nullptr;
    std::size_t embed_bytes = 0;
};

class TextContext {
public:
    TextContext(DeviceContext& ctx, const execution::Parameters& weights, WorkspaceArena& work,
                qwen4_moe::PagedKVCacheView kv, LinearAttentionStatePool& state,
                qwen4_moe::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base,
                qwen4_moe::PagedKVCacheView mtp_kv           = qwen4_moe::PagedKVCacheView(),
                const qwen4_moe::PagedKVCache* batch_text_kv = nullptr,
                const qwen4_moe::PagedKVCache* batch_mtp_kv  = nullptr,
                const MtpScratch& mtp_scratch                = {});
    ~TextContext();

    TextContext(const TextContext&)            = delete;
    TextContext& operator=(const TextContext&) = delete;

    void set_proposal_head(const LinearParameters* weight, const std::int32_t* ids,
                           int count) noexcept {
        proposal_head_     = weight;
        proposal_head_ids_ = ids;
        proposal_head_n_   = count;
    }

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    // The Program stages the round's hashed n-gram embedding and conv state before the body, so
    // the body never hashes ids or reaches the host-resident table itself.
    void set_ple_plan(const PlePlan* plan) noexcept { ple_plan_ = plan; }
    // Restores the pre-round PLE conv state and folds the licensed verification columns.
    void ple_commit_verify(const Tensor& licensed_counts);

    // P4: the Program owns the compressed-key cache of one sequence; the body compresses the
    // current prefill chunk and selects the pools each query attends to.
    void set_indexer_sequence(IndexerSequence* sequence) noexcept { indexer_sequence_ = sequence; }

    // Absolute cache position of the round's first column. The indexer compresses pools on a grid
    // anchored at position zero, so every round (prefill chunk, decode step, verify window) needs
    // its own origin.
    void set_round_start(std::int32_t position) noexcept { round_start_ = position; }

    void set_prefill_split_frontier(std::int64_t position) noexcept {
        prefill_split_frontier_ = position;
    }

    void set_rewrite_checkpoint_hidden_output(Tensor* output) noexcept {
        rewrite_checkpoint_hidden_output_ = output;
    }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    void set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot);
    // Diagnostic only: labels the per-layer probe, since a state slot identifies the lane.
    void set_probe_lane(std::int32_t slot) noexcept { lane_slot_ = slot; }
    void ensure_mtp_plane(MtpPlane& plane, DeviceBuffer& owned, void* scratch,
                          std::size_t scratch_bytes, std::size_t need);
    // Program-owned MTP planes (see MtpScratch): a captured body must not allocate.
    void set_mtp_scratch(const MtpScratch& scratch) noexcept { mtp_scratch_ = scratch; }
    // Program-owned split-K partials; a captured body must not carve them from the arena.
    void set_sparse_scratch(const ops::SparseAttentionScratch* scratch) noexcept {
        sparse_scratch_ = scratch;
    }
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records);

    [[nodiscard]] const LinearParameters* proposal_head() const noexcept { return proposal_head_; }

    [[nodiscard]] const std::int32_t* proposal_head_ids() const noexcept {
        return proposal_head_ids_;
    }

    [[nodiscard]] int proposal_head_n() const noexcept { return proposal_head_n_; }

    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const qwen4_moe::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession& vision, bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(const qwen4_moe::PreparedPromptData& input,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   VisionPrefillSession& vision,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    void ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                               const Tensor& rope_positions, const Tensor& kv_table_rows,
                               const Tensor& linear_state_source_slots,
                               const Tensor& linear_state_destination_slots,
                               ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                               Tensor& logits);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens, DFlashFeatureSink& sink);
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& rope_positions,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  ops::CausalAttentionExecutionEnvelope envelope,
                                  Tensor& mtp_hidden);
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens);
    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token,
                           const Tensor* explicit_rope_positions = nullptr,
                           const Tensor* input_embeddings        = nullptr);
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::CausalAttentionExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token);
private:
    [[nodiscard]] bool mtp_enabled() const noexcept {
        return mtp_kv_.valid() || batch_mtp_kv_ != nullptr;
    }

    void attn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase,
                  Tensor* output = nullptr);
    void gdn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase,
                 Tensor* output = nullptr);
    void mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                  const ops::SparseMoeHints& hints, Tensor* output = nullptr);
    void hyper_input(const HyperConnectionParameters& hyper, const Tensor& residual,
                     Tensor& normed, Tensor& weight_logits, Tensor& low, Tensor& mixed,
                     Tensor& inject, Phase phase, bool with_inject = true);
    void hyper_apply(Tensor& residual, Tensor& next, const Tensor& output, const Tensor& inject,
                     std::int32_t streams);
    [[nodiscard]] ops::SparseMoeHints next_projection_hints(int layer) const;
    // PLE adds the pre-staged hashed n-gram output into the wide hyper-connection residual. The
    // Program hashes and gathers the round embedding before the round body, because the body may
    // run inside a CUDA Graph where the host cannot read ids or reach the host-resident table.
    void ple_inject(const PleParameters& ple, Tensor& wide, Phase phase);
    // One lane of the round: its columns of the staged embedding and its own conv state.
    void ple_inject_lane(const PleParameters& ple, Tensor& wide, std::int32_t lane, Phase phase);
    void run_layers(Tensor& x, Phase phase);
    template <class Tap>
    void run_layers(Tensor& x, Phase phase, Tap& tap);
    template <class Tap>
    void target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                  const Tensor& rope_positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows,
                                  const Tensor& linear_state_source_slots,
                                  ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                                  Tensor& logits, Tensor& target_tokens, Tap& tap);

    void mtp_forward_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          Tensor& x, Tensor& ah);
    void mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden);
    // Qwen4 MTP layer: the same attention block as the tail, plus hyper-connections and the
    // fan-in/no-final-norm rules of the Qwen4 transformer.
    Tensor mtp_attention(const Tensor& input, const Tensor& positions,
                         const Tensor& rope_positions,
                         ops::CausalAttentionExecutionEnvelope envelope);
    void mtp_forward_hyper(const Tensor& wide, const Tensor& embedding, const Tensor& positions,
                           const Tensor& rope_positions,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden);
    void mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                          const Tensor* input_embeddings);
    void mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           const Tensor& positions, const Tensor& rope_positions,
                           ops::CausalAttentionExecutionEnvelope envelope, bool final_chunk,
                           Tensor* final_hidden, Tensor* logits, Tensor* draft_token);
    void proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens);

    struct MultimodalPrefill {
        std::span<const int> token_ids;
        std::span<const std::int32_t> positions;
        VisionPrefillSession* vision = nullptr;
        std::uint32_t begin          = 0;
        std::int32_t rope_delta      = 0;
    };

    struct TextPrefill {
        std::span<const int> token_ids;
        std::uint32_t begin = 0;
    };

    template <class Tap>
    [[nodiscard]] PrefillChunkResult
    prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                 const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end);
    DeviceContext& ctx_;
    const Parameters& parameters_;
    const TextConfig& config_;
    WorkspaceArena& work_;
    qwen4_moe::PagedKVCacheView kv_;
    qwen4_moe::PagedKVCacheView mtp_kv_;
    const qwen4_moe::PagedKVCache* batch_text_kv_ = nullptr;
    const qwen4_moe::PagedKVCache* batch_mtp_kv_  = nullptr;
    LinearAttentionStatePool& state_;
    qwen4_moe::RoundState& io_;
    Tensor& prefill_hidden_;
    std::uint32_t prefill_chunk_;
    std::uint32_t text_kv_base_;
    const Tensor* active_cache_positions_                                          = nullptr;
    const Tensor* active_rope_positions_                                           = nullptr;
    const Tensor* active_kv_table_rows_                                            = nullptr;
    const Tensor* active_linear_state_source_slots_                                = nullptr;
    const Tensor* active_linear_state_destination_slots_                           = nullptr;
    const Tensor* active_valid_columns_                                            = nullptr;
    const Tensor* active_backend_kv_table_rows_                                    = nullptr;
    const ops::CausalAttentionExecutionEnvelope* active_causal_attention_envelope_ = nullptr;
    /// Selected physical positions of the current full-attention layer, when the round
    /// runs the sparse (indexer) attention path.
    const Tensor* active_sparse_selection_ = nullptr;
    std::int32_t active_sequence_batch_                                            = 0;
    std::int32_t active_sequence_width_                                            = 0;
    std::int32_t rope_delta_                                                       = 0;
    std::int32_t linear_state_source_slot_                                         = 0;
    std::int32_t linear_state_destination_slot_                                    = 0;
    GdnStateAction gdn_state_action_          = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_   = nullptr;
    std::int64_t prefill_split_frontier_      = -1;
    Tensor* rewrite_checkpoint_hidden_output_ = nullptr;
    std::uint32_t mtp_proposal_extent_        = 0;

    const Weight* embed_                        = nullptr;
    const Tensor* final_norm_                   = nullptr;
    const LinearParameters* lm_head_            = nullptr;
    const LinearParameters* proposal_head_      = nullptr;
    const std::int32_t* proposal_head_ids_      = nullptr;
    int proposal_head_n_                        = 0;
    const ops::SamplingConfig* sampling_config_ = nullptr;
    const MtpParameters* mtp_                   = nullptr;
    // Token ids consumed by the current round and the two tokens before it, kept so the PLE
    // n-gram hashing matches the reference segmentation. PLE currently requires one sequence per
    // round (concurrency > 1 raises instead of silently using another request's history).
    std::vector<std::int32_t> ple_ids_;
    std::vector<std::int32_t> ple_history_{0, 0};
    std::int32_t ple_position_ = -1;
    // The PLE embedding is hashed and gathered on the host, so it has to happen between the
    // round input and CUDA Graph capture. The op-level path is implemented and tested
    // (ninfer_ple_math_test); the round-input staging that lets it run on every round is not, so
    // the wiring stays compiled but inactive and the model resolves without PLE for now.
    // The Program hashes and gathers the round embedding between the round input and CUDA Graph
    // capture; the body only consumes the staged plan.
    const PlePlan* ple_plan_ = nullptr;

    IndexerSequence* indexer_sequence_ = nullptr;
    std::int32_t round_start_         = 0;

    // Qwen4 MTP scratch planes. A capture probe runs the round body, so these must already exist
    // when the graph is recorded: the Program owns fixed planes and hands them over, and only a
    // card without them allocates its own (the eager path).
    // The draft stem normalizes the 8192-wide residual of the main model, so the last run_layers
    // call hands it over here (the Program never exposes the wide stream).
    MtpPlane mtp_wide_;
    // Recurrent state: the wide stream after the previous draft step, plus the embedded draft
    // token. Both persist across the AR steps of one round.
    MtpPlane mtp_state_;
    MtpPlane mtp_embed_;
    MtpScratch mtp_scratch_{};
    const ops::SparseAttentionScratch* sparse_scratch_ = nullptr;
    std::int32_t lane_slot_ = -1;
    DeviceBuffer mtp_wide_owned_;
    DeviceBuffer mtp_state_owned_;
    DeviceBuffer mtp_embed_owned_;
    bool mtp_from_trunk_ = false;
};

} // namespace ninfer::models::qwen4_moe::execution

