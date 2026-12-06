#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/qwen4_moe/config.h"
#include "models/qwen4_moe/execution/parameters.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::models::qwen4_moe::execution {

// One round of the hashed n-gram embedding, staged before the round body runs (inside a CUDA
// Graph the host cannot hash or gather).
struct PlePlan {
    Tensor embedding; // [embed_dim, tokens] BF16 device, written by stage()
    Tensor state;     // [hc_count*hidden, conv_state_length] BF16 device, carried across rounds
    Tensor snapshot;  // [hc_count*hidden, conv_state_length] BF16 device, pre-round state copy
    Tensor record;    // [hc_count*hidden, tokens] BF16 device, per-column normalized values
    bool valid = false;
};

// Per-sequence PLE state: the causal-conv state plus the staging buffers for one round. The
// Program owns one instance per sequence; nothing here is shared between sequences.
struct PleRuntime {
    DeviceBuffer state;
    DeviceBuffer embedding;
    DeviceBuffer snapshot;
    DeviceBuffer record;
    std::int32_t embedding_width = 0;
    std::int32_t record_tokens   = 0;
    bool state_ready             = false;
};

// Hashes the round's token ids (with the n-gram context of the previous tokens) and materializes
// the per-token embedding from the host-resident shards, staging it into device memory. When
// `start_position` is zero the sequence begins: the context is eos-padded and the conv state is
// zeroed. `context` holds the last `ngram_size-1` tokens before the round (ignored at zero).
[[nodiscard]] PlePlan stage_ple(PleRuntime& runtime, const PleParameters& ple,
                                const PleConfig& config, std::span<const TokenId> ids,
                                std::span<const TokenId> context, std::int32_t start_position,
                                cudaStream_t stream);

} // namespace ninfer::models::qwen4_moe::execution