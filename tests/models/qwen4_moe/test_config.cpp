#include "artifact/schema.h"
#include "models/qwen4_moe/config.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>

namespace {

namespace q4  = ninfer::models::qwen4_moe;
using ninfer::artifact::ArtifactError;
using ninfer::artifact::Json;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

Json text_config() {
    return Json::parse(R"({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe_text",
        "hidden_size": 32,
        "vocab_size": 64,
        "num_hidden_layers": 2,
        "max_position_embeddings": 1048576,
        "tie_word_embeddings": false,
        "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "rope_parameters": {
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 0]
        },
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 8,
        "shared_expert_intermediate_size": 8,
        "hc_count": 4,
        "hc_lowrank": 8,
        "indexer_budget": 8,
        "indexer_compress_ratio": 2,
        "indexer_head_dim": 4,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 2,
        "output_gate_type": "sigmoid",
        "ple": {
            "layers": [0],
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "vocab_size_base": 1000,
            "vocab_divisible_by": 8,
            "split_parts": 2,
            "conv_kernel_size": 4,
            "embed_dim": 8,
            "eos_token_id": 7,
            "hashing": {
                "multipliers": ["0x100000001b3", "0x100000001b3", "0x100000001b3"],
                "offsets": [0, 1000, 2000, 3000],
                "vocab_sizes": [1000, 1000, 1000, 1000]
            }
        }
    })");
}

ninfer::artifact::Directory directory_with(Json text) {
    ninfer::artifact::Directory directory;
    ninfer::artifact::Component component;
    component.config = std::move(text);
    directory.components.emplace("text", std::move(component));
    return directory;
}

bool rejects(const Json& text, std::string_view what) {
    try {
        (void)q4::parse_config(directory_with(text), ninfer::models::LoadOptions{});
    } catch (const ArtifactError&) {
        return true;
    }
    std::cerr << "accepted invalid config: " << what << '\n';
    return false;
}

} // namespace

int run() {
    const auto config =
        q4::parse_config(directory_with(text_config()), ninfer::models::LoadOptions{});

    // Native 1M position capacity is an artifact fact; it must never be clamped to the
    // runtime's chosen context window.
    expect(config.text.max_position_embeddings == 1048576,
           "artifact lost the native 1M position capacity");
    expect(config.text.num_hidden_layers == 2 && config.text.full_attention_layers == 1,
           "layer topology was not parsed");
    expect(config.text.hyper_connection->count == 4 && config.text.hyper_connection->lowrank == 8,
           "hyper connection geometry was not parsed");
    expect(config.text.hyper_connection->stream_width(config.text.hidden_size) == 128,
           "hyper connection stream width is wrong");
    expect(config.text.qsa->budget == 8 && config.text.qsa->group_size == 2 &&
               config.text.qsa->groups() == 4,
           "sparse indexer budget was not parsed");
    expect(config.text.gdn_output_gate == q4::OutputGate::Sigmoid,
           "GDN output gate type was not parsed");
    expect(config.text.ple && config.text.ple->layers == std::vector<std::uint32_t>{0},
           "PLE layer set was not parsed");
    expect(config.text.ple->heads() == 4 && config.text.ple->head_width() == 2,
           "PLE head split is wrong");
    expect(config.text.ple->multipliers.front() == 0x100000001b3ULL,
           "PLE multipliers were not decoded exactly");
    expect(config.text.ple->head_offsets == std::vector<std::uint64_t>{0, 1000, 2000, 3000} &&
               config.text.ple->head_vocab_sizes ==
                   std::vector<std::uint64_t>{1000, 1000, 1000, 1000},
           "PLE head tables were not parsed");
    expect(config.text.ple->conv_state_length() == 9, "PLE conv state length is wrong");

    // A PLE layer must be a linear-attention layer: the residual-side output gate only exists
    // there.
    Json full_layer_ple = text_config();
    full_layer_ple["ple"]["layers"] = Json::array({1});
    expect(rejects(full_layer_ple, "PLE on a full-attention layer"), "PLE topology check missing");

    // Head tables are cumulative and ordered; a broken order is a converter bug, not a
    // recoverable input.
    Json unordered = text_config();
    unordered["ple"]["hashing"]["offsets"] = Json::array({0, 500, 100, 1000});
    expect(rejects(unordered, "unordered PLE head offsets"), "PLE offset order check missing");

    // The Qwen4 tree must reject a dense FFN width: the checkpoint is MoE-only.
    Json dense = text_config();
    dense["intermediate_size"] = 8;
    expect(rejects(dense, "dense FFN width"), "dense-exclusivity check missing");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << '\n';
        return 1;
    }
}