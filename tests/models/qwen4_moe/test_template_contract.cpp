// Qwen4 template contracts that need neither a tokenizer nor a device: the public reasoning-effort
// vocabulary projected onto the four rendered values, and the canonical member order of a tool
// definition (the prompt must not depend on the client's JSON key order).

#include "models/qwen4_moe/frontend/template_contract.h"

#include <iostream>
#include <string>

namespace {

using Json = nlohmann::ordered_json;
using ninfer::models::qwen4_moe::frontend::detail::canonical_tool;
using ninfer::models::qwen4_moe::frontend::detail::qwen4_reasoning_effort;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void expect_effort(const char* input, const char* expected) {
    const auto rendered = qwen4_reasoning_effort(input);
    expect(rendered.has_value() && *rendered == expected,
           std::string("reasoning effort ") + input + " should render as " + expected);
}

void test_reasoning_effort() {
    // The four values the checkpoint's template accepts pass through unchanged.
    expect_effort("off", "off");
    expect_effort("low", "low");
    expect_effort("high", "high");
    expect_effort("xhigh", "xhigh");
    // The wider public vocabulary is projected onto the nearest rendered value.
    expect_effort("none", "off");
    expect_effort("minimal", "low");
    expect_effort("medium", "high");
    expect_effort("max", "xhigh");
    expect(!qwen4_reasoning_effort("").has_value(), "an empty effort is rejected");
    expect(!qwen4_reasoning_effort("extreme").has_value(), "an unknown effort is rejected");
    // `off` must survive as a distinct value: the template prints it verbatim.
    expect(*qwen4_reasoning_effort("none") == "off" && *qwen4_reasoning_effort("off") == "off",
           "both spellings of a disabled effort render as off");
}

void test_tool_order() {
    // A client that spells the schema out of order must still produce the reference headings.
    const Json scrambled = Json::parse(R"({
        "function": {"parameters": {"type": "object"}, "description": "d", "name": "lookup"},
        "type": "function"
    })");
    const std::string rendered = canonical_tool(scrambled).dump();
    expect(rendered.rfind(R"({"type":"function","function":{"name":"lookup","description":"d",)"
                          R"("parameters":{"type":"object"}}})",
                          0) == 0,
           "tool members are canonicalised, got " + rendered);

    // Extra members keep their own order after the canonical ones.
    const Json strict = Json::parse(
        R"({"type":"function","function":{"name":"n","strict":true,"description":"d"}})");
    const std::string strict_rendered = canonical_tool(strict).dump();
    expect(strict_rendered ==
               R"({"type":"function","function":{"name":"n","description":"d","strict":true}})",
           "extra function members follow the canonical ones, got " + strict_rendered);

    // Nested parameter objects keep the client's order; only the two headings are ours.
    const Json nested = Json::parse(
        R"({"type":"function","function":{"parameters":{"b":1,"a":2},"name":"n"}})");
    expect(canonical_tool(nested).dump() ==
               R"({"type":"function","function":{"name":"n","parameters":{"b":1,"a":2}}})",
           "parameter key order is preserved");

    // A tool without the canonical members is still emitted verbatim.
    const Json bare = Json::parse(R"({"name":"n","description":"d"})");
    expect(canonical_tool(bare).dump() == R"({"name":"n","description":"d"})",
           "a non-conforming tool keeps its own shape");
}

} // namespace

int main() {
    test_reasoning_effort();
    test_tool_order();
    if (failures == 0) { std::cout << "OK template_contract\n"; }
    return failures == 0 ? 0 : 1;
}
