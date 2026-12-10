#include "models/qwen4_moe/execution/ple_stage.h"

#include "core/device.h"
#include "core/dtype.h"
#include "models/qwen4_moe/execution/ple_gather.h"
#include "models/qwen4_moe/execution/ple_hash.h"
#include "ninfer/ops/ple.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {

namespace {

// The conv state is stored channel-major (`state[channel * conv_length + slot]`, see
// ple_conv_state_update_kernel), while the rewind ring keeps whole columns in token order. These
// helpers own both conversions so the ring never has to know the state's layout.

void copy_column_run(const void* source, void* destination, std::size_t column_bytes,
                     std::int32_t columns, cudaStream_t stream) {
    if (columns <= 0) { return; }
    cudaMemcpyAsync(destination, source, column_bytes * static_cast<std::size_t>(columns),
                    cudaMemcpyDeviceToDevice, stream);
}

} // namespace

void bind_ple_scratch(PleRuntime& runtime, const PleScratch& scratch,
                      std::int32_t lane) noexcept {
    const std::int32_t lanes = scratch.lanes > 0 ? scratch.lanes : 1;
    const std::int32_t index = lane >= 0 && lane < lanes ? lane : 0;
    const auto slice         = [&](const PleBuffer& plane, std::size_t stride) {
        return PleBuffer{static_cast<char*>(plane.p) + static_cast<std::size_t>(index) * stride,
                         stride};
    };
    runtime.state_stage   = slice(scratch.state, scratch.state_stride);
    runtime.history_stage = slice(scratch.history, scratch.history_stride);
    runtime.embedding     = slice(scratch.embedding, scratch.embedding_stride);
    runtime.snapshot      = slice(scratch.snapshot, scratch.snapshot_stride);
    runtime.record        = slice(scratch.record, scratch.record_stride);
}

void stage_ple_state(PleRuntime& runtime, cudaStream_t stream) {
    if (runtime.state.p != nullptr && runtime.state_stage.p != nullptr) {
        cudaMemcpyAsync(runtime.state_stage.p, runtime.state.p, runtime.state.bytes,
                        cudaMemcpyDeviceToDevice, stream);
    }
    if (runtime.history.p != nullptr && runtime.history_stage.p != nullptr) {
        cudaMemcpyAsync(runtime.history_stage.p, runtime.history.p, runtime.history.bytes,
                        cudaMemcpyDeviceToDevice, stream);
    }
}

void unstage_ple_state(PleRuntime& runtime, cudaStream_t stream) {
    if (runtime.state.p != nullptr && runtime.state_stage.p != nullptr) {
        cudaMemcpyAsync(runtime.state.p, runtime.state_stage.p, runtime.state.bytes,
                        cudaMemcpyDeviceToDevice, stream);
    }
    if (runtime.history.p != nullptr && runtime.history_stage.p != nullptr) {
        cudaMemcpyAsync(runtime.history.p, runtime.history_stage.p, runtime.history.bytes,
                        cudaMemcpyDeviceToDevice, stream);
    }
}

void reset_ple_state(PleRuntime& runtime) noexcept {
    // The staged embedding, replay record and snapshot are per-round scratch and are rebuilt by
    // `stage_ple`; only the carried convolution state and its rewind ring survive a round.
    runtime.state_ready        = false;
    runtime.history_frontier   = 0;
    runtime.history_valid_from = 0;
}

void copy_ple_state(const PleRuntime& source, PleRuntime& destination, cudaStream_t stream) {
    if (!source.state_ready || source.state.p == nullptr || source.state.bytes == 0) {
        reset_ple_state(destination);
        return;
    }
    if (destination.state.bytes < source.state.bytes) {
        throw std::logic_error("copy_ple_state: the destination state plane is too small");
    }
    cudaMemcpyAsync(destination.state.p, source.state.p, source.state.bytes,
                    cudaMemcpyDeviceToDevice, stream);
    destination.state_ready = true;
    // The rewind ring travels with the state: a fork may resume a few tokens behind the source.
    if (source.history.p != nullptr && source.history.bytes != 0) {
        if (destination.history.bytes < source.history.bytes) {
            throw std::logic_error("copy_ple_state: the destination history plane is too small");
        }
        cudaMemcpyAsync(destination.history.p, source.history.p, source.history.bytes,
                        cudaMemcpyDeviceToDevice, stream);
    }
    destination.history_frontier   = source.history_frontier;
    destination.history_valid_from = source.history_valid_from;
    destination.state_width        = source.state_width;
    destination.conv_length        = source.conv_length;
}

void record_ple_history(PleRuntime& runtime, const Tensor& normed, const Tensor& positions,
                        cudaStream_t stream) {
    if (normed.data == nullptr || normed.ne[1] <= 0) { return; }
    const std::int32_t channels = normed.ne[0];
    const std::size_t ring_bytes =
        static_cast<std::size_t>(channels) * kPleHistoryColumns * 2;
    if (!runtime.history_stage || runtime.history_stage.bytes < ring_bytes) {
        throw std::logic_error("record_ple_history: the program has no PLE history plane");
    }
    if (positions.data == nullptr || positions.ne[0] != normed.ne[1]) {
        throw std::invalid_argument("record_ple_history: positions do not cover the round");
    }
    Tensor ring(runtime.history_stage.p, DType::BF16, {channels, kPleHistoryColumns});
    // Device-side slots keep a captured round body valid at any frontier; the usable window is
    // advanced by `advance_ple_history` once the round is committed.
    ops::ple_history_record(normed, positions, ring, stream);
}

void advance_ple_history(PleRuntime& runtime, std::int32_t end_position) noexcept {
    runtime.history_frontier   = std::max(runtime.history_frontier, end_position);
    runtime.history_valid_from =
        std::max(runtime.history_valid_from, runtime.history_frontier - kPleHistoryColumns);
}

bool rewind_ple_state(PleRuntime& runtime, std::int32_t positions, cudaStream_t stream) {
    if (!runtime.state_ready || runtime.state.p == nullptr || runtime.history.p == nullptr) {
        return false;
    }
    if (runtime.conv_length <= 0 || runtime.state_width <= 0) { return false; }
    if (positions < runtime.conv_length || positions > runtime.history_frontier) { return false; }
    const std::int32_t first = positions - runtime.conv_length;
    if (first < runtime.history_valid_from) { return false; }
    const auto channels = static_cast<std::size_t>(runtime.state_width);
    const auto conv     = static_cast<std::size_t>(runtime.conv_length);
    std::vector<std::uint16_t> ring(channels * kPleHistoryColumns);
    CUDA_CHECK(cudaMemcpyAsync(ring.data(), runtime.history.p, runtime.history.bytes,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Reassemble the window in the state's own channel-major layout.
    std::vector<std::uint16_t> window(channels * conv);
    for (std::size_t slot = 0; slot < conv; ++slot) {
        const std::int32_t position = first + static_cast<std::int32_t>(slot);
        const auto source_slot = static_cast<std::size_t>(
            ((position % kPleHistoryColumns) + kPleHistoryColumns) % kPleHistoryColumns);
        for (std::size_t channel = 0; channel < channels; ++channel) {
            window[channel * conv + slot] = ring[source_slot * channels + channel];
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(runtime.state.p, window.data(), runtime.state.bytes,
                               cudaMemcpyHostToDevice, stream));
    return true;
}

PlePlan stage_ple(PleRuntime& runtime, const PleParameters& ple, const PleConfig& config,
                  std::span<const TokenId> ids, std::span<const TokenId> context,
                  std::int32_t start_position, cudaStream_t stream) {
    PlePlan plan;
    stage_ple_lane(plan, runtime, ple, config, ids, context, start_position, 0, 1, stream);
    return plan;
}

void stage_ple_lane(PlePlan& plan, PleRuntime& runtime, const PleParameters& ple,
                    const PleConfig& config, std::span<const TokenId> ids,
                    std::span<const TokenId> context, std::int32_t start_position,
                    std::int32_t lane, std::int32_t lanes, cudaStream_t stream) {
    if (lane < 0 || lane >= lanes || lanes > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("stage_ple_lane: lane out of range");
    }
    const std::int32_t tokens = static_cast<std::int32_t>(ids.size());
    if (tokens <= 0) {
        throw std::invalid_argument("stage_ple: the round has no tokens");
    }
    const std::int32_t width = config.embed_dim;
    const std::int32_t ngram = config.ngram_size;
    if (ngram < 1) {
        throw std::invalid_argument("stage_ple: the n-gram size must be positive");
    }

    std::vector<std::int32_t> history(static_cast<std::size_t>(ngram - 1), config.eos_token_id);
    if (start_position != 0) {
        if (static_cast<std::int32_t>(context.size()) < ngram - 1) {
            throw std::invalid_argument("stage_ple: the round history is incomplete");
        }
        for (std::int32_t p = 0; p < ngram - 1; ++p) {
            history[static_cast<std::size_t>(p)] =
                context[context.size() - static_cast<std::size_t>(ngram - 1) +
                        static_cast<std::size_t>(p)];
        }
    }

    const auto tables = ple_hash_tables(config);
    std::vector<std::uint64_t> rows(static_cast<std::size_t>(tokens) * tables.heads());
    ple_hash_ids(tables, history.data(), ids.data(), tokens, rows.data());

    const std::size_t embedding_bytes =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(tokens) * 2;
    const std::size_t embedding_offset =
        static_cast<std::size_t>(width) * static_cast<std::size_t>(tokens) *
        static_cast<std::size_t>(lane) * 2;
    if (!runtime.embedding ||
        runtime.embedding.bytes < embedding_offset + embedding_bytes) {
        throw std::logic_error("stage_ple: the program's PLE embedding plane is too small");
    }
    runtime.embedding_width = tokens;
    PinnedHostBuffer pinned(embedding_bytes);
    ple_gather_host(ple, rows.data(), tables.heads(), tokens,
                    static_cast<std::uint16_t*>(pinned.data()));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<char*>(runtime.embedding.p) + embedding_offset,
                               pinned.data(), embedding_bytes, cudaMemcpyHostToDevice, stream));
    Tensor embedding(static_cast<char*>(runtime.embedding.p) + embedding_offset, DType::BF16,
                     {width, tokens});

    const std::int32_t state_length  = (config.conv_kernel_size - 1) * config.ngram_size;
    const std::int32_t residual_width = ple.key.weight.n;
    const std::size_t state_bytes = static_cast<std::size_t>(residual_width) *
                                    static_cast<std::size_t>(state_length) * 2;
    runtime.state_width = residual_width;
    runtime.conv_length = state_length;
    if (!runtime.state_stage || runtime.state_stage.bytes < state_bytes) {
        throw std::logic_error("stage_ple: the program's PLE state plane is too small");
    }
    if (runtime.state.p == nullptr || runtime.state.bytes < state_bytes) {
        runtime.state = DeviceBuffer(state_bytes);
        runtime.state_ready = false;
    }
    const std::size_t ring_bytes =
        static_cast<std::size_t>(residual_width) * kPleHistoryColumns * 2;
    if (runtime.history.p == nullptr || runtime.history.bytes < ring_bytes) {
        runtime.history          = DeviceBuffer(ring_bytes);
        runtime.history_frontier = 0;
        runtime.history_valid_from = 0;
    }
    // The body writes the staging planes; bring them up to date with the sequence first, so the
    // reset below is the last word on a sequence that starts from scratch. Doing it the other way
    // round let a fresh request inherit the previous one's convolution state: the zero landed in the
    // staging plane and this copy immediately overwrote it from the sequence buffer.
    stage_ple_state(runtime, stream);

    // Everything before `start_position` is committed by construction (the Program only advances a
    // sequence after a successful commit), so the ring covers exactly `[position - ring, position)`
    // even when the previous round recorded rejected drafts.
    if (start_position == 0 || !runtime.state_ready) {
        // Zero both planes: the body reads the staging one, and `stage_ple_state` copies the other
        // one into it at the next round.
        CUDA_CHECK(cudaMemsetAsync(runtime.state_stage.p, 0, state_bytes, stream));
        if (runtime.state.p != nullptr && runtime.state.bytes >= state_bytes) {
            CUDA_CHECK(cudaMemsetAsync(runtime.state.p, 0, state_bytes, stream));
        }
        runtime.state_ready = true;
        if (start_position == 0) {
            runtime.history_frontier   = 0;
            runtime.history_valid_from = 0;
        }
    }
    if (start_position != 0) {
        runtime.history_frontier = start_position;
        runtime.history_valid_from =
            std::max(runtime.history_valid_from, start_position - kPleHistoryColumns);
    }
    Tensor state(runtime.state_stage.p, DType::BF16, {residual_width, state_length});

    if (!runtime.snapshot || runtime.snapshot.bytes < state_bytes) {
        throw std::logic_error("stage_ple: the program's PLE snapshot plane is too small");
    }
    const std::size_t record_bytes = static_cast<std::size_t>(residual_width) *
                                     static_cast<std::size_t>(tokens) * 2;
    if (!runtime.record || runtime.record.bytes < record_bytes) {
        throw std::logic_error("stage_ple: the program's PLE record plane is too small");
    }
    runtime.record_tokens = tokens;

    plan.lanes                                    = lanes;
    plan.embedding[static_cast<std::size_t>(lane)] = embedding;
    plan.state[static_cast<std::size_t>(lane)]    = state;
    plan.snapshot[static_cast<std::size_t>(lane)] =
        Tensor(runtime.snapshot.p, DType::BF16, {residual_width, state_length});
    plan.record[static_cast<std::size_t>(lane)] =
        Tensor(runtime.record.p, DType::BF16, {residual_width, tokens});
    plan.runtime[static_cast<std::size_t>(lane)]         = &runtime;
    plan.start_positions[static_cast<std::size_t>(lane)] = start_position;
    plan.valid                                           = true;
}

} // namespace ninfer::models::qwen4_moe::execution