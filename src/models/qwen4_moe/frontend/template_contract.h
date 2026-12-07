#pragma once

// Host-side contracts of the Qwen4 chat template that are worth testing without a tokenizer or a
// device: how the public reasoning-effort vocabulary is projected onto the four values the
// checkpoint's template renders, and the canonical member order of a tool definition.

#include <nlohmann/json.hpp>

#include <optional>
#include <string_view>
#include <utility>

namespace ninfer::models::qwen4_moe::frontend::detail {

inline constexpr std::string_view kReasoningEfforts[] = {"off", "low", "high", "xhigh"};

// Qwen4 renders exactly four reasoning efforts. The public ReasoningEffort contract still carries
// the Qwen3.5 vocabulary (and OpenAI-compatible clients keep sending it), so translate here rather
// than rejecting an otherwise supported request. `medium` is the thinking default and lands on the
// rendered default, `high`.
[[nodiscard]] inline std::optional<std::string_view> qwen4_reasoning_effort(
    std::string_view effort) {
    for (const std::string_view rendered : kReasoningEfforts) {
        if (effort == rendered) { return rendered; }
    }
    if (effort == "none") { return "off"; }
    if (effort == "minimal") { return "low"; }
    if (effort == "medium") { return "high"; }
    if (effort == "max") { return "xhigh"; }
    return std::nullopt;
}

// The reference encoder renders a tool definition as `type, function{name, description,
// parameters}`, while a request keeps whatever key order the client sent. The template prints the
// object verbatim, so that order reaches the prompt and changes its token ids for an otherwise
// identical schema. Rebuild the two headings in the canonical order and keep any extra members
// (`strict`, ...) after them in their original order; nested parameter objects stay in the
// client's order because the reference preserves them too.
[[nodiscard]] inline nlohmann::ordered_json canonical_tool(nlohmann::ordered_json tool) {
    using Json = nlohmann::ordered_json;
    if (!tool.is_object()) { return tool; }
    Json out = Json::object();
    if (tool.contains("type")) {
        out["type"] = std::move(tool["type"]);
        tool.erase("type");
    }
    if (tool.contains("function") && tool["function"].is_object()) {
        Json function = std::move(tool["function"]);
        Json ordered  = Json::object();
        for (const char* key : {"name", "description", "parameters"}) {
            if (!function.contains(key)) { continue; }
            ordered[key] = std::move(function[key]);
            function.erase(key);
        }
        for (auto& item : function.items()) ordered[item.key()] = std::move(item.value());
        tool.erase("function");
        out["function"] = std::move(ordered);
    }
    for (auto& item : tool.items()) out[item.key()] = std::move(item.value());
    return out;
}

} // namespace ninfer::models::qwen4_moe::frontend::detail
