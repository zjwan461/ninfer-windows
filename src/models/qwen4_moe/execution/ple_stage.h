#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/qwen4_moe/config.h"
#include "models/qwen4_moe/execution/parameters.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>

namespace ninfer::models::qwen4_moe::execution {

struct PleRuntime;

// One round of the hashed n-gram embedding, staged before the round body runs (inside a CUDA
// Graph the host cannot hash or gather).
struct PlePlan {
    // Each lane stages into its own slice of the program's planes.
    std::array<Tensor, kMaximumConcurrency> embedding{}; // per lane [embed_dim, tokens]
    std::array<Tensor, kMaximumConcurrency> state{};    // per lane [residual, conv_state_length]
    std::array<Tensor, kMaximumConcurrency> snapshot{}; // per lane, pre-round copy of state
    std::array<Tensor, kMaximumConcurrency> record{};   // per lane [residual, tokens]
    // Each lane's sequence runtime, so the body can extend the ring that lane owns.
    std::array<PleRuntime*, kMaximumConcurrency> runtime{};
    std::int32_t lanes = 1;
    std::array<std::int32_t, kMaximumConcurrency> start_positions{};
    bool valid = false;
};

// Number of normalized columns kept so a continuation can rewind its PLE history to a resume
// frontier a few tokens behind the sequence's own end (a turn-closure checkpoint sits on the
// user-content boundary, before the control tokens). Must exceed the conv state length.
inline constexpr std::int32_t kPleHistoryColumns = 32;

// Non-owning view of one PLE plane. The Program owns the storage (`PleScratch`) so every round -
// and every captured CUDA Graph - refers to the same addresses.
struct PleBuffer {
    void* p           = nullptr;
    std::size_t bytes = 0;

    [[nodiscard]] explicit operator bool() const noexcept {
        return p != nullptr && bytes != 0;
    }
    template <typename T>
    [[nodiscard]] T* as() const noexcept {
        return static_cast<T*>(p);
    }
};

// The five PLE planes, bound once per program. Capture bakes these addresses, so the Program
// allocates them before `prepare_graphs` and nothing here may be reallocated afterwards.
struct PleScratch {
    // Each plane holds one slice per lane, `lane * stride` bytes apart, so a round that serves
    // several requests stages them side by side and every lane keeps its own convolution state.
    PleBuffer state;     // per lane [channels, conv_length]
    PleBuffer embedding; // per lane [channels, max_round_tokens]
    PleBuffer snapshot;  // per lane [channels, conv_length]
    PleBuffer record;    // per lane [channels, max_round_tokens]
    PleBuffer history;   // per lane [channels, kPleHistoryColumns]
    std::int32_t lanes  = 1;
    std::size_t state_stride     = 0;
    std::size_t embedding_stride = 0;
    std::size_t snapshot_stride  = 0;
    std::size_t record_stride    = 0;
    std::size_t history_stride   = 0;
};

// Per-sequence PLE state: the causal-conv state plus the staging planes for one round. The Program
// owns one instance per sequence; the planes are views into the program's `PleScratch`.
struct PleRuntime {
    // The convolution state and the rewind ring belong to the sequence, so a continuation keeps
    // them while another request runs. The round body writes `state_stage`/`history_stage` instead
    // (the program's planes, whose addresses a captured graph bakes), and the Program copies
    // between the two around every round.
    DeviceBuffer state;
    DeviceBuffer history;
    PleBuffer state_stage;
    PleBuffer history_stage;
    PleBuffer embedding;
    PleBuffer snapshot;
    PleBuffer record;
    std::int32_t embedding_width = 0;
    std::int32_t record_tokens   = 0;
    bool state_ready             = false;
    std::int32_t history_frontier   = 0;
    std::int32_t history_valid_from = 0;
    // Geometry of `state`, needed to rebuild it from the ring.
    std::int32_t state_width = 0;
    std::int32_t conv_length = 0;
};

// Points a sequence at the program's fixed planes. Must run before the first round so the
// addresses a captured graph refers to are the ones the rounds write.
void bind_ple_scratch(PleRuntime& runtime, const PleScratch& scratch,
                      std::int32_t lane = 0) noexcept;

// Copies the sequence's own state and ring into the program's staging planes (before a round) and
// back (after it). The body only ever touches the staging planes.
void stage_ple_state(PleRuntime& runtime, cudaStream_t stream);
void unstage_ple_state(PleRuntime& runtime, cudaStream_t stream);

// Hashes the round's token ids (with the n-gram context of the previous tokens) and materializes
// the per-token embedding from the host-resident shards, staging it into device memory. When
// `start_position` is zero the sequence begins: the context is eos-padded and the conv state is
// zeroed. `context` holds the last `ngram_size-1` tokens before the round (ignored at zero).
[[nodiscard]] PlePlan stage_ple(PleRuntime& runtime, const PleParameters& ple,
                                const PleConfig& config, std::span<const TokenId> ids,
                                std::span<const TokenId> context, std::int32_t start_position,
                                cudaStream_t stream);

// Fills one lane of an existing plan: a decode round with several requests stages each lane's
// tokens into its own columns and keeps each lane's convolution state separate.
void stage_ple_lane(PlePlan& plan, PleRuntime& runtime, const PleParameters& ple,
                    const PleConfig& config, std::span<const TokenId> ids,
                    std::span<const TokenId> context, std::int32_t start_position,
                    std::int32_t lane, std::int32_t lanes, cudaStream_t stream);

// Forgets the carried convolution state: the next round starts as if no token had ever been
// folded. A recycled lane must call this so a previous request cannot leak into the new one.
void reset_ple_state(PleRuntime& runtime) noexcept;

// Carries the convolution state of a retained continuation onto the sequence that forks it.
// Without it the first `conv_state_length` positions of the fork read a zeroed history and the
// PLE contribution of those tokens differs from the continuation it was forked from.
void copy_ple_state(const PleRuntime& source, PleRuntime& destination, cudaStream_t stream);

// Rewinds the convolution state to `positions`, i.e. to the history of a resume frontier that sits
// behind the sequence's own end. Returns false when the ring no longer covers that position; the
// caller then starts from a zeroed history instead of a silently wrong one.
[[nodiscard]] bool rewind_ple_state(PleRuntime& runtime, std::int32_t positions,
                                    cudaStream_t stream);

// Appends one round's normalized columns to the rewind ring. Called by the PLE body; the
// `start_position` comes from the staged plan.
void record_ple_history(PleRuntime& runtime, const Tensor& normed, const Tensor& positions,
                        cudaStream_t stream);

// Advances the ring's usable window to `end_position` after a committed round. The Program owns
// this because a captured round body must not touch host state.
void advance_ple_history(PleRuntime& runtime, std::int32_t end_position) noexcept;


} // namespace ninfer::models::qwen4_moe::execution