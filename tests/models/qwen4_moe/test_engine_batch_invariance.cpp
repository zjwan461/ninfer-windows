// Qwen4 batch invariance at the Engine level: a greedy request must produce the same continuation
// whether it runs alone or alongside an identical request.
//
// This reproduces the defect recorded in docs/maintainer/qwen4-concurrent-batch-divergence.md without
// the HTTP server: the serving path cancels requests when the diagnostic switches are on, so it cannot
// carry an instrument, while this harness is a plain sequence of Engine calls.
//
//   NINFER_BATCH_INVARIANCE_ARTIFACT=/path/model.ninfer \
//   NINFER_EXPECT_BATCH_INVARIANCE=1 ./ninfer_qwen4_batch_invariance_test
//
// Without the artifact the test does nothing. Without the expectation variable it prints the three
// continuations and succeeds, so the reproduction is usable while the defect is open; with it, the
// three must match and the test fails otherwise.

#include "ninfer/engine.h"

#include <chrono>
#include <cstdio>
#include <thread>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

ninfer::EngineOptions engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path                            = artifact;
    options.max_context                              = 4096;
    const bool cache_enabled = std::getenv("NINFER_BATCH_INVARIANCE_NO_CACHE") == nullptr;
    // Explicit capacity is the root-only form the engine requires when the context cache is off, and it
    // must cover max_context either way.
    options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.prefill_chunk                            = 1024;
    options.max_concurrency                          = 3;
    options.max_pending_requests                     = 3;
    options.context_cache.device_state_slots         = cache_enabled ? 4 : 0;
    // NINFER_BATCH_INVARIANCE_NO_CACHE disables the context cache entirely, so no request can resume
    // from a published continuation. If the divergence is the resume path, this removes it.
    options.context_cache.enabled = cache_enabled;
    // NINFER_BATCH_INVARIANCE_DENSE reads the whole causal mask instead of the indexer's selection,
    // which separates "the batched round" from "the sparse route" in one run.
    options.qsa_dense = std::getenv("NINFER_BATCH_INVARIANCE_DENSE") != nullptr;
    // NINFER_BATCH_INVARIANCE_NO_GRAPH disables CUDA Graphs: a batch of one and a batch of two use
    // different captured profiles, and a graph bakes the kernel selection in, so this separates
    // "the batched round" from "which graph it replayed".
    if (std::getenv("NINFER_BATCH_INVARIANCE_NO_GRAPH") != nullptr) { options.use_cuda_graph = false; }
    return options;
}

ninfer::RequestOptions greedy_request() {
    ninfer::RequestOptions request;
    // How many tokens to ask for; fewer steps makes "where does it start" cheap to answer.
    const char* tokens_env                     = std::getenv("NINFER_BATCH_INVARIANCE_TOKENS");
    request.execution.requested_output_tokens  = tokens_env != nullptr
                                                     ? static_cast<std::uint32_t>(std::atoi(tokens_env))
                                                     : 16U;
    request.execution.sampling.temperature    = 0.0F;
    // NINFER_BATCH_INVARIANCE_NO_REUSE reproduces the §21b experiment in this harness: with prefix
    // reuse off there is no cache entry for the second request to share, and the pair should match the
    // solo run exactly.
    request.execution.allow_prefix_reuse =
        std::getenv("NINFER_BATCH_INVARIANCE_NO_REUSE") == nullptr;
    request.stop.include_model_defaults       = false;
    return request;
}

void print(const char* label, const std::vector<ninfer::TokenId>& tokens) {
    std::cout << label << " (" << tokens.size() << "):";
    for (const ninfer::TokenId token : tokens) { std::cout << ' ' << token; }
    std::cout << '\n';
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_BATCH_INVARIANCE_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skipped: set NINFER_BATCH_INVARIANCE_ARTIFACT to an artifact path\n";
        return 0;
    }
    ninfer::Engine engine(engine_options(artifact));

    const std::string prompt_text =
        "The user is asking a simple factual question: what is the capital of Japan?\n"
        "Answer in one short sentence.";
    std::vector<ninfer::TokenId> prompt = engine.tokenize_text(prompt_text);
    // NINFER_BATCH_INVARIANCE_PROMPT_EXTRA=N lengthens the prompt by N tokens, which shifts the attention
    // window at a given output length and separates "the boundary is a window size" from "it is a step count".
    if (const char* extra = std::getenv("NINFER_BATCH_INVARIANCE_PROMPT_EXTRA"); extra != nullptr) {
        const int count = std::atoi(extra);
        for (int i = 0; i < count; ++i) { prompt.push_back(prompt.back()); }
    }

    const std::vector<ninfer::TokenId> solo =
        engine.generate(engine.prepare_tokens(prompt), greedy_request()).generated_token_ids;

    // NINFER_BATCH_INVARIANCE_DISTINCT=1 sends a different prompt in the second lane, so each lane can
    // be compared against its own solo run. That separates "a batch of two" from "two identical
    // requests", which the identical-pair form cannot distinguish.
    const std::string other_text =
        "Summarise in one short sentence why the sky appears blue during the day.";
    const std::vector<ninfer::TokenId> other = engine.tokenize_text(other_text);
    const bool distinct = std::getenv("NINFER_BATCH_INVARIANCE_DISTINCT") != nullptr;
    // NINFER_BATCH_INVARIANCE_SAME_LENGTH forces the second prompt to the first one's token length, so both
    // lanes sit at the same position in every round. That separates "two lanes" from "two lanes at
    // different positions" without a probe.
    std::vector<ninfer::TokenId> other_aligned = other;
    if (std::getenv("NINFER_BATCH_INVARIANCE_SAME_LENGTH") != nullptr) {
        other_aligned.resize(prompt.size());
        for (std::size_t i = 0; i < other_aligned.size(); ++i) {
            if (other_aligned[i] == 0) { other_aligned[i] = prompt[i]; }
        }
    }
    const std::vector<ninfer::TokenId> other_solo =
        distinct ? engine.generate(engine.prepare_tokens(other_aligned), greedy_request())
                       .generated_token_ids
                 : std::vector<ninfer::TokenId>{};

    // Control: the same request twice, one at a time. If this pair differs the engine is not
    // deterministic on its own and nothing measured about batching means anything.
    if (std::getenv("NINFER_BATCH_INVARIANCE_SOLO_TWICE") != nullptr) {
        const std::vector<ninfer::TokenId> again =
            engine.generate(engine.prepare_tokens(prompt), greedy_request()).generated_token_ids;
        print("solo 1", solo);
        print("solo 2", again);
        std::cout << "solo 1 == solo 2: " << (solo == again ? "yes" : "NO") << '\n';
        return solo == again ? 0 : 1;
    }
    auto first = engine.submit(engine.prepare_tokens(prompt), greedy_request());
    // NINFER_BATCH_INVARIANCE_DELAY_MS submits the second request late, so the two lanes start from
    // different positions. If unequal positions are what makes a batched round differ from a solo one,
    // the divergence should then appear at once instead of in the second shared round.
    if (const char* delay = std::getenv("NINFER_BATCH_INVARIANCE_DELAY_MS"); delay != nullptr) {
        const int milliseconds = std::atoi(delay);
        if (milliseconds > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
        }
    }
    auto second =
        engine.submit(engine.prepare_tokens(distinct ? other_aligned : prompt), greedy_request());
    // NINFER_BATCH_INVARIANCE_THIRD adds a third identical request. If the lane that ran alone first is
    // the only one that moves, exactly one of three should differ from solo.
    std::optional<ninfer::GenerationHandle> third;
    if (std::getenv("NINFER_BATCH_INVARIANCE_THIRD") != nullptr) {
        third.emplace(engine.submit(engine.prepare_tokens(prompt), greedy_request()));
    }
    const std::vector<ninfer::TokenId> lane_a = first.wait().generated_token_ids;
    const std::vector<ninfer::TokenId> lane_b = second.wait().generated_token_ids;
    std::vector<ninfer::TokenId> lane_c;
    if (third.has_value()) { lane_c = third->wait().generated_token_ids; }

    print("solo  ", solo);
    print("lane a", lane_a);
    print("lane b", lane_b);

    const bool lanes_agree    = lane_a == lane_b;
    const bool solo_matches_a = solo == lane_a;
    const bool solo_matches_b = distinct ? other_solo == lane_b : solo == lane_b;
    if (distinct) { print("other ", other_solo); }
    if (third.has_value()) {
        print("lane c", lane_c);
        std::cout << "solo == lane c: " << (solo == lane_c ? "yes" : "NO") << '\n';
    }
    std::cout << "lane a == lane b: " << (lanes_agree ? "yes" : "NO")
              << " | solo == lane a: " << (solo_matches_a ? "yes" : "NO")
              << " | solo == lane b: " << (solo_matches_b ? "yes" : "NO") << '\n';

    if (std::getenv("NINFER_EXPECT_BATCH_INVARIANCE") != nullptr &&
        !(lanes_agree && solo_matches_a && solo_matches_b)) {
        std::cerr << "batch invariance violated: a greedy request depends on what shares its batch\n";
        return 1;
    }
    return 0;
}
