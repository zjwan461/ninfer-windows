#include "ninfer/engine.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

ninfer::RequestOptions greedy(std::uint32_t tokens) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;
    return options;
}

// Concurrency two is the smallest batch that reaches the batched verify step: the decoder then
// builds one weight projection for both sequences and has to keep each sequence's conv state
// apart. GGUF artifacts keep that projection as per-tensor parts, so this is the route that
// composes it from parts instead of consuming one fused parent weight.
ninfer::EngineOptions engine_options(const char* artifact, std::uint32_t concurrency,
                                     std::uint32_t draft_tokens) {
    ninfer::EngineOptions options;
    options.artifact_path                    = artifact;
    options.max_context                      = 2048;
    options.kv_capacity                      = ninfer::KvCapacityPolicy::explicit_capacity(2048);
    options.prefill_chunk                    = 512;
    options.enable_vision                    = false;
    options.max_concurrency                  = concurrency;
    options.max_pending_requests             = concurrency;
    options.context_cache.device_state_slots = concurrency;
    if (draft_tokens != 0) {
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = draft_tokens;
    }
    return options;
}

std::vector<ninfer::TokenId> prompt_with_marker(std::uint32_t marker) {
    return {248045, 846, 198, static_cast<ninfer::TokenId>(1000 + marker), 248046, 198};
}

std::string describe(const std::vector<ninfer::TokenId>& tokens) {
    std::string text;
    for (const ninfer::TokenId token : tokens) {
        if (!text.empty()) { text += ' '; }
        text += std::to_string(token);
    }
    return text;
}

int expect_tokens(const ninfer::GenerationResult& result, std::uint32_t expected,
                  const char* label) {
    if (result.generated_token_ids.size() != expected) {
        std::cerr << label << " produced " << result.generated_token_ids.size() << " tokens, want "
                  << expected << '\n';
        return 1;
    }
    if (result.finish_reason != ninfer::FinishReason::OutputLimit) {
        std::cerr << label << " finished with reason "
                  << static_cast<int>(result.finish_reason) << '\n';
        return 1;
    }
    return 0;
}

// Reference run: one sequence at a time, so the decoder never composes the projection for a batch.
int solo_tokens(const char* artifact, std::uint32_t draft_tokens,
                std::vector<ninfer::TokenId>& tokens) {
    ninfer::Engine engine(engine_options(artifact, 1, draft_tokens));
    const ninfer::GenerationResult result =
        engine.generate(engine.prepare_tokens(prompt_with_marker(7)), greedy(16));
    if (expect_tokens(result, 16, "solo request") != 0) { return 1; }
    tokens = result.generated_token_ids;
    return 0;
}

// Batched run: two requests live at once so at least one decode round carries both sequences.
int batched_tokens(const char* artifact, std::uint32_t draft_tokens,
                   std::vector<ninfer::TokenId>& solo_on_batched,
                   std::vector<ninfer::TokenId>& pair_first) {
    ninfer::Engine engine(engine_options(artifact, 2, draft_tokens));

    // One request only, on an engine sized for two lanes: the neighbour lane stays idle.
    const ninfer::GenerationResult alone =
        engine.generate(engine.prepare_tokens(prompt_with_marker(7)), greedy(16));
    if (expect_tokens(alone, 16, "single request on a two-lane engine") != 0) { return 1; }
    solo_on_batched = alone.generated_token_ids;

    auto first  = engine.submit(engine.prepare_tokens(prompt_with_marker(7)), greedy(16));
    auto second = engine.submit(engine.prepare_tokens(prompt_with_marker(9)), greedy(4));

    ninfer::GenerationResult second_result;
    ninfer::GenerationResult first_result;
    try {
        second_result = second.wait();
        first_result  = first.wait();
    } catch (const std::exception& error) {
        std::cerr << "batched request failed: " << error.what() << '\n';
        return 1;
    }
    if (expect_tokens(second_result, 4, "short batched request") != 0) { return 1; }
    if (expect_tokens(first_result, 16, "long batched request") != 0) { return 1; }
    pair_first = first_result.generated_token_ids;

    // The batch retired its state slots; a further request has to reuse them cleanly.
    const ninfer::GenerationResult reuse = engine.generate(
        engine.prepare_tokens(prompt_with_marker(11)), greedy(2));
    if (expect_tokens(reuse, 2, "request after the batched round") != 0) { return 1; }

    const ninfer::RuntimeStats settled = engine.runtime_stats();
    if (settled.running_requests != 0 || settled.materializing_requests != 0 ||
        settled.prefilling_requests != 0 || settled.decode_ready_requests != 0 ||
        settled.capture_pending_requests != 0 || settled.terminal_pending_requests != 0) {
        std::cerr << "batched round left live membership: running=" << settled.running_requests
                  << " materializing=" << settled.materializing_requests
                  << " prefill=" << settled.prefilling_requests
                  << " decode=" << settled.decode_ready_requests
                  << " capture=" << settled.capture_pending_requests
                  << " terminal=" << settled.terminal_pending_requests << '\n';
        return 1;
    }
    return 0;
}

int equivalent_round(const char* artifact, std::uint32_t draft_tokens,
                     std::vector<ninfer::TokenId>& solo) {
    if (solo_tokens(artifact, draft_tokens, solo) != 0) { return 1; }

    std::vector<ninfer::TokenId> solo_on_batched;
    std::vector<ninfer::TokenId> pair_first;
    if (batched_tokens(artifact, draft_tokens, solo_on_batched, pair_first) != 0) { return 1; }

    // A sequence that owns the whole round must produce the same greedy tokens as the same sequence
    // sharing the round with an idle peer or with a populated peer: every sequence is projected,
    // convolved, verified and snapshotted from its own columns and its own state slot.
    if (solo_on_batched != solo) {
        std::cerr << "two-lane engine diverged with one request (draft " << draft_tokens
                  << ")\n  solo:        " << describe(solo)
                  << "\n  two-lane:    " << describe(solo_on_batched) << '\n';
        return 1;
    }
    if (pair_first != solo) {
        std::cerr << "concurrent decode diverged from solo decode (draft " << draft_tokens
                  << ")\n  solo:     " << describe(solo)
                  << "\n  batched:  " << describe(pair_first) << '\n';
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }

    // Plain decode first: the batch path must not change a single greedy token.
    std::vector<ninfer::TokenId> plain;
    if (equivalent_round(artifact, 0, plain) != 0) { return 1; }

    // The same round under speculative decoding: a verify batch of two sequences has to keep every
    // sequence's proposal state apart, and a rejected draft must not disturb the other sequence.
    if (const char* draft = std::getenv("NINFER_TEST_DRAFT"); draft != nullptr && *draft != '\0') {
        const auto draft_tokens = static_cast<std::uint32_t>(std::stoul(draft));
        if (draft_tokens != 0) {
            std::vector<ninfer::TokenId> speculative;
            if (equivalent_round(artifact, draft_tokens, speculative) != 0) { return 1; }
            if (speculative != plain) {
                std::cout << "note: draft " << draft_tokens
                          << " decode differs from plain decode\n  plain: "
                          << describe(plain) << "\n  draft: " << describe(speculative) << '\n';
            }
        }
    }
    std::cout << "ok\n";
    return 0;
}