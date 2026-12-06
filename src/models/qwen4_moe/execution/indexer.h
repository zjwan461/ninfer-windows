#pragma once
#include "core/arena.h"
#include "core/tensor.h"
#include "models/qwen4_moe/config.h"
#include "models/qwen4_moe/execution/parameters.h"
#include "models/qwen4_moe/execution/workspace.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {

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
};

// P4 (QSA): one cache per full-attention layer, owned by the Program.
struct IndexerSequence {
    std::vector<IndexerLayerCache> layers;
};

[[nodiscard]] IndexerSequence make_indexer_sequence(const QsaConfig& qsa, std::int32_t max_groups,
                                                    std::int32_t full_layers,
                                                    std::int32_t rotary);

// Compresses one prefill chunk (the pre-norm mixer input) into the layer cache
// and writes the selected physical token indices [budget + ratio, tokens] (-1
// padded) for the attention of this chunk. `positions` are the absolute cache
// positions of the chunk columns.
void indexer_prefill(const IndexerParameters& parameters, const QsaConfig& qsa, float theta,
                     std::int32_t rotary, float eps, const Tensor& hidden, const Tensor& positions,
                     IndexerLayerCache& cache, Tensor& selection, WorkspaceArena& workspace,
                     cudaStream_t stream);

} // namespace ninfer::models::qwen4_moe::execution