#include "models/qwen4_moe/execution/ple_hash.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {
namespace {

void require_tables(const PleHashTables& tables) {
    if (tables.ngram_size < 2) {
        throw std::invalid_argument("ple_hash: ngram_size must be at least 2");
    }
    if (tables.heads_per_ngram <= 0) {
        throw std::invalid_argument("ple_hash: heads_per_ngram must be positive");
    }
    const auto heads = static_cast<std::size_t>(tables.heads());
    if (tables.multipliers.size() != static_cast<std::size_t>(tables.ngram_size)) {
        throw std::invalid_argument("ple_hash: one multiplier is required per n-gram order");
    }
    if (tables.head_offsets.size() != heads || tables.head_vocab_sizes.size() != heads) {
        throw std::invalid_argument("ple_hash: head tables do not match heads_per_ngram");
    }
}

} // namespace

PleHashTables ple_hash_tables(const PleConfig& config) {
    PleHashTables tables;
    tables.multipliers      = config.multipliers;
    tables.head_offsets     = config.head_offsets;
    tables.head_vocab_sizes = config.head_vocab_sizes;
    tables.ngram_size       = config.ngram_size;
    tables.heads_per_ngram  = config.heads_per_ngram;
    tables.eos_token_id     = config.eos_token_id;
    return tables;
}

void ple_hash_ids(const PleHashTables& tables, const std::int32_t* context,
                  const std::int32_t* ids, std::int32_t tokens, std::uint64_t* out) {
    require_tables(tables);
    if (tokens < 0 || (tokens > 0 && (ids == nullptr || out == nullptr))) {
        throw std::invalid_argument("ple_hash: invalid token span");
    }
    if (context == nullptr) {
        throw std::invalid_argument("ple_hash: a context of ngram_size - 1 ids is required");
    }
    const std::int32_t context_length = tables.ngram_size - 1;
    const std::int32_t heads          = tables.heads();
    const std::int64_t eos            = static_cast<std::int64_t>(tables.eos_token_id);

    std::vector<std::int64_t> history;
    history.reserve(static_cast<std::size_t>(context_length) + static_cast<std::size_t>(tokens));
    for (std::int32_t i = 0; i < context_length; ++i) {
        history.push_back(static_cast<std::int64_t>(context[i]));
    }
    for (std::int32_t i = 0; i < tokens; ++i) {
        history.push_back(static_cast<std::int64_t>(ids[i]));
    }

    // `last_eos` is the most recent eos strictly before the queried position; the segment starts
    // on the token after it. eos itself is tracked while walking the history.
    std::int64_t last_eos = -1;
    for (std::int32_t i = 0; i < context_length; ++i) {
        if (history[static_cast<std::size_t>(i)] == eos) { last_eos = i; }
    }

    std::int64_t shifted[8] = {};
    for (std::int32_t token = 0; token < tokens; ++token) {
        const std::int64_t position = context_length + token;
        if (position > 0 && history[static_cast<std::size_t>(position - 1)] == eos) {
            last_eos = position - 1;
        }
        const std::int64_t segment_start = last_eos + 1;
        for (std::int32_t shift = 0; shift < tables.ngram_size && shift < 8; ++shift) {
            const std::int64_t source = position - shift;
            const bool valid = source >= 0 && position - segment_start >= shift;
            shifted[shift] = valid ? history[static_cast<std::size_t>(source)] : eos;
        }
        std::uint64_t* row = out + static_cast<std::int64_t>(token) * heads;
        for (std::int32_t order = 2; order <= tables.ngram_size; ++order) {
            const std::int32_t start = (order - 2) * tables.heads_per_ngram;
            std::uint64_t mixed      = static_cast<std::uint64_t>(shifted[0]) *
                                  tables.multipliers[0];
            for (std::int32_t part = 1; part < order; ++part) {
                mixed ^= static_cast<std::uint64_t>(shifted[part]) *
                         tables.multipliers[static_cast<std::size_t>(part)];
            }
            for (std::int32_t head = 0; head < tables.heads_per_ngram; ++head) {
                const std::size_t index = static_cast<std::size_t>(start + head);
                const std::uint64_t vocab = tables.head_vocab_sizes[index];
                if (vocab == 0) {
                    throw std::invalid_argument("ple_hash: head vocabulary must be positive");
                }
                row[index] = mixed % vocab + tables.head_offsets[index];
            }
        }
    }
}

} // namespace ninfer::models::qwen4_moe::execution