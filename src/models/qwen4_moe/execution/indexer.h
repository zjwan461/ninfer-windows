#pragma once
#include "core/arena.h"
#include "core/tensor.h"
#include "models/qwen4_moe/config.h"
#include "models/qwen4_moe/execution/parameters.h"
#include "models/qwen4_moe/execution/workspace.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {

// Tokens kept in the per-layer rewind ring: enough to rebuild the carried partial pool of a
// resume frontier that sits up to `kTokenHistory - ratio` positions behind the sequence's end.
inline constexpr std::int32_t kIndexerHistoryTokens = 32;

// Per full-attention layer compressed-key cache of one sequence. `keys` holds
// `head_dim x capacity_groups` BF16 columns; the last `tail` chunk tokens that
// did not fill a whole pressure pool are carried in the tail buffers.
struct IndexerLayerCache {
    DeviceBuffer keys;
    std::int32_t capacity_groups = 0;
    std::int32_t groups          = 0;
    DeviceBuffer tail_k;
    DeviceBuffer tail_cos;
    DeviceBuffer tail_sin;
    std::int32_t tail = 0;
    // Geometry kept on the cache so a forked sequence can be rebuilt without the config.
    std::int32_t head_dim = 0;
    std::int32_t rotary   = 0;
    std::int32_t ratio    = 0;
    // Ring of the most recent projected token keys (before pooling), addressed by absolute
    // position modulo `kIndexerHistoryTokens`. A resume frontier that does not fall on a pool
    // boundary rebuilds its carried tail from here; without it the pools of the resumed chunk
    // would be anchored to the wrong token positions.
    DeviceBuffer token_k;
    DeviceBuffer token_cos;
    DeviceBuffer token_sin;
    std::int32_t history_frontier   = 0;
    std::int32_t history_valid_from = 0;
    // Pools this cache can ever hold, from the plan's context capacity. `keys` is allocated to this
    // once so a decode step never grows it: an allocation inside a captured body is illegal, and
    // growing it on the first long request would make the topology depend on the request.
    std::int32_t max_groups = 0;
};

// P4 (QSA): one cache per full-attention layer, owned by the Program.
// Per-step values the indexer kernels must not receive as host arguments: a captured graph freezes
// kernel arguments at capture time, so a step count that changes every token has to arrive through
// memory. One buffer per sequence because every full-attention layer of a sequence shares the count.
enum IndexerStep : int {
    kIndexerStepGroups = 0,   // pools that have completed, i.e. what the selection may choose from
    kIndexerStepCount  = 1,
};

struct IndexerSequence {
    std::vector<IndexerLayerCache> layers;
    // device: IndexerStep int32, written by a pinned H2D copy each step. Passing the live pool count
    // through memory is what lets the indexer kernels keep a constant argument list, which is the
    // precondition for capturing this route.
    DeviceBuffer step;
    // Pinned host mirror of `step`. Per sequence, not shared: two lanes that write one process-wide
    // buffer and then each copy it would upload whichever write landed last.
    std::int32_t* step_host = nullptr;
    // False when the sequence continues a prefix whose compressed keys this Program cannot
    // restore (a shared-prefix fork). Every query then reads the dense causal mask instead of
    // the indexer's selection: a reused sequence never attends to a selection derived from pools
    // it does not own.
    bool sparse_allowed = true;
};

[[nodiscard]] IndexerSequence make_indexer_sequence(const QsaConfig& qsa, std::int32_t max_groups,
                                                    std::int32_t full_layers,
                                                    std::int32_t rotary);

// Ensures one cache per full-attention layer without discarding the contents of caches that
// already exist (a consumed continuation keeps its keys across requests).
void prepare_indexer_sequence(IndexerSequence& sequence, const QsaConfig& qsa,
                              std::int32_t full_layers, std::int32_t rotary,
                              std::int32_t max_groups = 0);

// Drops every pool and the carried tail of a sequence that starts at position zero. Buffers stay
// allocated so a recycled lane does not reallocate them; nothing from the previous request may
// survive into the new one.
void reset_indexer_sequence(IndexerSequence& sequence) noexcept;

// Copies the compressed-key state of a retained continuation onto a sequence that forks it.
// Both sequences must already carry the same layer geometry.
void copy_indexer_sequence(const IndexerSequence& source, IndexerSequence& destination,
                           cudaStream_t stream);

// Rewinds the cache to `positions`, the prefix a resumed request actually owns. Pool indices stay
// anchored to absolute token positions and the carried partial pool is rebuilt from the token
// ring, so the next chunk's pools land exactly where the original sequence put them. Returns false
// when the ring no longer covers that position; callers then fall back to dense attention instead
// of selecting from pools anchored to the wrong tokens.
[[nodiscard]] bool rewind_indexer_sequence(IndexerSequence& sequence, std::int32_t positions,
                                           cudaStream_t stream);


// Compresses one chunk of the pre-norm mixer input into the layer cache and writes the selected
// physical token indices [budget + ratio, tokens] (-1 padded) for the attention of this chunk.
// `start_position` is the absolute cache position of the chunk's first column; `positions` carries
// the per-column absolute positions (they differ from `start_position + j` only for multimodal
// RoPE). Called for prefill chunks and for every decode round, so the pools stay current.
void indexer_prefill(const IndexerParameters& parameters, const QsaConfig& qsa, float theta,
                     std::int32_t rotary, float eps, const Tensor& hidden, const Tensor& positions,
                     std::int32_t start_position, IndexerLayerCache& cache, Tensor& selection,
                     WorkspaceArena& workspace, cudaStream_t stream,
                     const std::int32_t* groups_step = nullptr,
                     std::int32_t* groups_step_host = nullptr);

} // namespace ninfer::models::qwen4_moe::execution