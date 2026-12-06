#include "models/qwen4_moe/execution/ple_stage.h"

#include "core/dtype.h"
#include "models/qwen4_moe/execution/ple_gather.h"
#include "models/qwen4_moe/execution/ple_hash.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {

PlePlan stage_ple(PleRuntime& runtime, const PleParameters& ple, const PleConfig& config,
                  std::span<const TokenId> ids, std::span<const TokenId> context,
                  std::int32_t start_position, cudaStream_t stream) {
    (void)stream;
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
    if (runtime.embedding.bytes != embedding_bytes) {
        runtime.embedding        = DeviceBuffer(embedding_bytes);
        runtime.embedding_width  = tokens;
    }
    PinnedHostBuffer pinned(embedding_bytes);
    ple_gather_host(ple, rows.data(), tables.heads(), tokens,
                    static_cast<std::uint16_t*>(pinned.data()));
    runtime.embedding.copy_from_host(pinned.data(), embedding_bytes);
    Tensor embedding(runtime.embedding.p, DType::BF16, {width, tokens});

    const std::int32_t state_length  = (config.conv_kernel_size - 1) * config.ngram_size;
    const std::int32_t residual_width = ple.key.weight.n;
    const std::size_t state_bytes = static_cast<std::size_t>(residual_width) *
                                    static_cast<std::size_t>(state_length) * 2;
    if (runtime.state.bytes != state_bytes) {
        runtime.state = DeviceBuffer(state_bytes);
        runtime.state_ready = false;
    }
    if (start_position == 0 || !runtime.state_ready) {
        runtime.state.fill(0);
        runtime.state_ready = true;
    }
    Tensor state(runtime.state.p, DType::BF16, {residual_width, state_length});

    if (runtime.snapshot.bytes != state_bytes) {
        runtime.snapshot = DeviceBuffer(state_bytes);
    }
    const std::size_t record_bytes = static_cast<std::size_t>(residual_width) *
                                     static_cast<std::size_t>(tokens) * 2;
    if (runtime.record.bytes != record_bytes) {
        runtime.record        = DeviceBuffer(record_bytes);
        runtime.record_tokens = tokens;
    }
    if (runtime.record_tokens != tokens) {
        throw std::logic_error("stage_ple: the replay record does not cover the round");
    }

    PlePlan plan;
    plan.embedding = embedding;
    plan.state     = state;
    plan.snapshot  = Tensor(runtime.snapshot.p, DType::BF16, {residual_width, state_length});
    plan.record    = Tensor(runtime.record.p, DType::BF16, {residual_width, tokens});
    plan.valid     = true;
    return plan;
}

} // namespace ninfer::models::qwen4_moe::execution