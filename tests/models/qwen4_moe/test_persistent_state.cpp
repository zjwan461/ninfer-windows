// Qwen4 keeps two pieces of per-sequence state outside the StateImage and the paged KV: the PLE
// convolution history and the indexer's compressed-key pools. A continuation that resumes a few
// tokens behind its own end has to rewind both, and the two buffers have *different* memory
// layouts: the conv state is channel-major while the indexer planes are column-major. This test
// pins both rewinds against a hand-written oracle; getting the conv layout wrong silently folds a
// transposed window and changes the sampled tokens.

#include "models/qwen4_moe/execution/indexer.h"
#include "models/qwen4_moe/execution/ple_stage.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using ninfer::DeviceBuffer;
using ninfer::DeviceContext;
using ninfer::DType;
using ninfer::Tensor;
using ninfer::models::qwen4_moe::QsaConfig;
using ninfer::models::qwen4_moe::execution::IndexerSequence;
using ninfer::models::qwen4_moe::execution::PleBuffer;
using ninfer::models::qwen4_moe::execution::PleRuntime;
using ninfer::models::qwen4_moe::execution::PleScratch;
using ninfer::models::qwen4_moe::execution::bind_ple_scratch;
using ninfer::models::qwen4_moe::execution::kIndexerHistoryTokens;
using ninfer::models::qwen4_moe::execution::kPleHistoryColumns;
using ninfer::models::qwen4_moe::execution::prepare_indexer_sequence;
using ninfer::models::qwen4_moe::execution::reset_indexer_sequence;
using ninfer::models::qwen4_moe::execution::reset_ple_state;
using ninfer::models::qwen4_moe::execution::rewind_indexer_sequence;
using ninfer::models::qwen4_moe::execution::rewind_ple_state;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void upload(void* destination, const void* source, std::size_t bytes) {
    cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
}

void download(void* destination, const void* source, std::size_t bytes) {
    cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToHost);
}

// The conv state stores `state[channel * conv_length + slot]` (see ple_conv_state_update_kernel),
// while the rewind ring stores whole columns in token order. Rewinding has to transpose.
void test_ple_rewind() {
    constexpr std::int32_t kChannels   = 3;
    constexpr std::int32_t kConvLength = 4;
    const std::size_t column_bytes     = kChannels * 2;

    PleScratch scratch;
    DeviceBuffer state_storage(kChannels * kConvLength * 2);
    DeviceBuffer history_storage(kChannels * kPleHistoryColumns * 2);
    scratch.state   = {state_storage.p, state_storage.bytes};
    scratch.history = {history_storage.p, history_storage.bytes};
    PleRuntime runtime;
    bind_ple_scratch(runtime, scratch);
    runtime.state_width   = kChannels;
    runtime.conv_length   = kConvLength;
    runtime.state_ready   = true;

    // ring[slot][channel] = position * 10 + channel, for every position the ring can hold.
    std::vector<std::uint16_t> ring(kChannels * kPleHistoryColumns, 0);
    for (std::int32_t position = 0; position < kPleHistoryColumns; ++position) {
        const std::int32_t slot = position % kPleHistoryColumns;
        for (std::int32_t channel = 0; channel < kChannels; ++channel) {
            ring[static_cast<std::size_t>(slot) * kChannels + channel] =
                static_cast<std::uint16_t>(position * 10 + channel);
        }
    }
    upload(runtime.history.p, ring.data(), ring.size() * 2);
    runtime.history_frontier   = kPleHistoryColumns;
    runtime.history_valid_from = 0;

    expect(rewind_ple_state(runtime, 9, nullptr), "rewind to a covered position succeeds");
    std::vector<std::uint16_t> state(kChannels * kConvLength, 0);
    download(state.data(), runtime.state.p, state.size() * 2);
    bool layout_ok = true;
    for (std::int32_t slot = 0; slot < kConvLength; ++slot) {
        for (std::int32_t channel = 0; channel < kChannels; ++channel) {
            const auto expected =
                static_cast<std::uint16_t>((9 - kConvLength + slot) * 10 + channel);
            if (state[static_cast<std::size_t>(channel) * kConvLength + slot] != expected) {
                layout_ok = false;
            }
        }
    }
    expect(layout_ok, "rewound conv state is window[channel * conv_length + slot]");
    (void)column_bytes;

    // A position the ring cannot cover is refused instead of producing a wrong window.
    expect(!rewind_ple_state(runtime, kConvLength - 1, nullptr),
           "rewind before the ring's valid range is refused");
    expect(!rewind_ple_state(runtime, kPleHistoryColumns + 1, nullptr),
           "rewind past the frontier is refused");

    reset_ple_state(runtime);
    expect(!runtime.state_ready && runtime.history_frontier == 0,
           "reset drops the carried state and the ring");
}

// The indexer grid is anchored at position zero: rewinding to a position that is not a whole
// number of pools has to restore the carried partial pool from the token ring, or the next chunk's
// pools land at the wrong token positions.
void test_indexer_rewind() {
    const QsaConfig qsa{.budget = 8, .group_size = 2, .head_dim = 2, .kv_heads = 1, .query_heads = 1};
    IndexerSequence sequence;
    prepare_indexer_sequence(sequence, qsa, 1, 2);
    auto& layer = sequence.layers.front();

    // token_k[slot][channel] = position * 10 + channel, cos/sin likewise (as floats).
    std::vector<std::uint16_t> keys(static_cast<std::size_t>(layer.head_dim) * kIndexerHistoryTokens,
                                    0);
    std::vector<float> cos(static_cast<std::size_t>(layer.rotary) * kIndexerHistoryTokens, 0.0F);
    std::vector<float> sin(cos.size(), 0.0F);
    for (std::int32_t position = 0; position < kIndexerHistoryTokens; ++position) {
        const std::int32_t slot = position % kIndexerHistoryTokens;
        for (std::int32_t channel = 0; channel < layer.head_dim; ++channel) {
            keys[static_cast<std::size_t>(slot) * layer.head_dim + channel] =
                static_cast<std::uint16_t>(position * 10 + channel);
        }
        for (std::int32_t channel = 0; channel < layer.rotary; ++channel) {
            cos[static_cast<std::size_t>(slot) * layer.rotary + channel] = position * 1.0F;
            sin[static_cast<std::size_t>(slot) * layer.rotary + channel] = position * 2.0F;
        }
    }
    upload(layer.token_k.p, keys.data(), keys.size() * 2);
    upload(layer.token_cos.p, cos.data(), cos.size() * 4);
    upload(layer.token_sin.p, sin.data(), sin.size() * 4);
    layer.history_frontier   = kIndexerHistoryTokens;
    layer.history_valid_from = 0;
    layer.groups             = kIndexerHistoryTokens / layer.ratio;
    layer.tail               = 0;

    // 11 = 5 complete pools + a one-token carry; the carry must be token 10, not pool 5's mean.
    expect(rewind_indexer_sequence(sequence, 11, nullptr), "rewind to a partial pool succeeds");
    expect(layer.groups == 5 && layer.tail == 1,
           "partial-pool rewind splits groups and carry, got " +
               std::to_string(layer.groups) + "/" + std::to_string(layer.tail));
    std::vector<std::uint16_t> carry(layer.head_dim, 0);
    download(carry.data(), layer.tail_k.p, carry.size() * 2);
    expect(carry[0] == 10 * 10 + 0 && carry[1] == 10 * 10 + 1,
           "the carried key is the token ring's column for position 10");
    std::vector<float> carry_cos(layer.rotary, 0.0F);
    download(carry_cos.data(), layer.tail_cos.p, carry_cos.size() * 4);
    expect(carry_cos[0] == 10.0F, "the carried cos/sin follow the same position");

    expect(rewind_indexer_sequence(sequence, 12, nullptr), "rewind to a pool boundary succeeds");
    expect(layer.groups == 6 && layer.tail == 0, "a pool boundary has no carry");

    expect(!rewind_indexer_sequence(sequence, kIndexerHistoryTokens + 1, nullptr),
           "rewind past the frontier is refused");

    reset_indexer_sequence(sequence);
    expect(layer.groups == 0 && layer.tail == 0 && layer.history_frontier == 0,
           "reset drops the pools and the ring frontier");
}

} // namespace

int main() {
    try {
        DeviceContext device(0);
        test_ple_rewind();
        test_indexer_rewind();
        device.synchronize();
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "OK persistent_state\n"; }
    return failures == 0 ? 0 : 1;
}
