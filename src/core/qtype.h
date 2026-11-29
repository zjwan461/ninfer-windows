#pragma once

// The stored formats of a Weight's planes (QType) and the ggml block shapes among them. A Weight
// holds its format as an opaque QType (core/weight.h); code that names a format includes this
// header, so a new format recompiles that code alone and not every kernel that reads a Weight.

#include <cstdint>

namespace ninfer {

enum class QType : std::uint16_t {
    Q4_G64_FP16         = 0,
    Q5_G64_FP16         = 1,
    Q6_G64_FP16         = 2,
    Q8_G32_FP16         = 3,
    BF16                = 4,
    FP32                = 5,
    INT32               = 6,
    NVFP4               = 7,
    FP8_E4M3FN_ROW_BF16 = 8,
    T5_G128_FP16        = 10, // Prism ternary codes, scaled base-3 (TernaryRowK128)

    // ggml block types kept as a GGUF stored them (GgufBlocks layout only): each row is its
    // K / block_elements blocks, byte for byte. Their products quantize the activation to ggml's
    // q8_1. The values are ours to pick: nothing persistent carries them, an artifact stores the
    // spelling (artifact/formats.cpp) and only the formats registered there are loadable yet.
    GGUF_Q8_0    = 40,
    GGUF_Q2_K    = 41,
    GGUF_Q3_K    = 42,
    GGUF_Q4_K    = 43,
    GGUF_Q5_K    = 44,
    GGUF_Q6_K    = 45,
    GGUF_IQ2_XXS = 46,
    GGUF_IQ2_XS  = 47,
    GGUF_IQ2_S   = 48,
    GGUF_IQ3_XXS = 49,
    GGUF_IQ3_S   = 50,
    GGUF_IQ1_S   = 51,
    GGUF_IQ1_M   = 52,
    GGUF_IQ4_NL  = 53,
    GGUF_IQ4_XS  = 54,
    GGUF_Q4_0    = 55,
    GGUF_Q5_0    = 56,
    GGUF_Q2_0    = 57,
    GGUF_MXFP4   = 58,
    GGUF_NVFP4   = 59,
    GGUF_PTQ1_0  = 60,
};

[[nodiscard]] constexpr bool is_gguf(QType format) noexcept {
    return format >= QType::GGUF_Q8_0 && format <= QType::GGUF_PTQ1_0;
}

struct GgufBlockShape {
    std::uint32_t elements = 0; // values one block holds (QK_K, or QK8_0 for Q8_0)
    std::uint32_t bytes    = 0; // stored size of that block
};

// ggml-common.h's block sizes; {0, 0} for every non-GGUF format.
[[nodiscard]] constexpr GgufBlockShape gguf_block_shape(QType format) noexcept {
    switch (format) {
    case QType::GGUF_Q8_0:
        return {32, 34};
    case QType::GGUF_Q2_K:
        return {256, 84};
    case QType::GGUF_Q3_K:
        return {256, 110};
    case QType::GGUF_Q4_K:
        return {256, 144};
    case QType::GGUF_Q5_K:
        return {256, 176};
    case QType::GGUF_Q6_K:
        return {256, 210};
    case QType::GGUF_IQ2_XXS:
        return {256, 66};
    case QType::GGUF_IQ2_XS:
        return {256, 74};
    case QType::GGUF_IQ2_S:
        return {256, 82};
    case QType::GGUF_IQ3_XXS:
        return {256, 98};
    case QType::GGUF_IQ3_S:
        return {256, 110};
    case QType::GGUF_IQ1_S:
        return {256, 50};
    case QType::GGUF_IQ1_M:
        return {256, 56};
    case QType::GGUF_IQ4_NL:
        return {32, 18};
    case QType::GGUF_IQ4_XS:
        return {256, 136};
    case QType::GGUF_Q4_0:
        return {32, 18};
    case QType::GGUF_Q5_0:
        return {32, 22};
    case QType::GGUF_Q2_0:
        return {64, 18};
    case QType::GGUF_MXFP4:
        return {32, 17};
    case QType::GGUF_NVFP4:
        return {64, 36};
    case QType::GGUF_PTQ1_0:
        return {128, 28};
    default:
        return {};
    }
}

} // namespace ninfer