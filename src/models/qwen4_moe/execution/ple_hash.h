#pragma once

#include "models/qwen4_moe/config.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {

// Hash tables of the Qwen4 PLE n-gram embedding. The 64-bit multipliers, the head offsets, and
// the per-head prime vocabularies are carried in the artifact config; the table itself holds
// `sum(vocab_sizes)` rows of `ple_embed_dim / heads` values, split into fixed-size shards.
struct PleHashTables {
    std::vector<std::uint64_t> multipliers;  // one per n-gram order
    std::vector<std::uint64_t> head_offsets;
    std::vector<std::uint64_t> head_vocab_sizes;
    std::int32_t ngram_size         = 0;
    std::int32_t heads_per_ngram    = 0;
    std::int32_t eos_token_id       = 0;

    [[nodiscard]] std::int32_t heads() const {
        return ngram_size > 1 ? (ngram_size - 1) * heads_per_ngram : 0;
    }
};

[[nodiscard]] PleHashTables ple_hash_tables(const PleConfig& config);

// Computes the per-token embedding row indices of the PLE table.
//
// `context` is the previous `ngram_size - 1` token ids of every sequence (eos before the start of
// a sequence), `ids` is the current chunk, and `out` is `[tokens, heads()]`. A shifted token is
// replaced by eos when it would leave its segment or cross a preceding eos, matching the reference
// sampler: the first `shift` positions after an eos use eos for that order, and every position on
// an eos token hashes eos n-grams.
void ple_hash_ids(const PleHashTables& tables, const std::int32_t* context,
                  const std::int32_t* ids, std::int32_t tokens, std::uint64_t* out);

} // namespace ninfer::models::qwen4_moe::execution