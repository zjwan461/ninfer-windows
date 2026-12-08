#include "ops/sparse_moe/cpu/expert_gemv_cpu.h"

#include <cstring>

namespace ninfer::ops::detail {
namespace {

inline float bf16_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value              = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

inline float half_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t sign     = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const std::uint32_t exponent = (bits >> 10) & 0x1fu;
    const std::uint32_t mantissa = bits & 0x3ffu;
    std::uint32_t wide           = 0;
    if (exponent == 0x1fu) {
        wide = sign | 0x7f800000u | (mantissa << 13);
    } else if (exponent == 0) {
        if (mantissa == 0) {
            wide = sign;
        } else {
            std::uint32_t m = mantissa;
            std::uint32_t e = 127 - 15 + 1;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            wide = sign | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else {
        wide = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

} // namespace

void expert_gemv_cpu_q4_g64(const std::uint8_t* codes, const std::uint8_t* scales,
                            const std::uint16_t* x, float* y, std::int32_t rows,
                            std::int32_t k) {
    const std::int32_t code_bytes_per_row  = k / 2;
    const std::int32_t groups_per_row      = k / 64;
    const std::int32_t scale_bytes_per_row = groups_per_row * 2;
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::uint8_t* code_row  = codes + static_cast<std::int64_t>(row) * code_bytes_per_row;
        const std::uint8_t* scale_row = scales + static_cast<std::int64_t>(row) * scale_bytes_per_row;
        float sum                     = 0.0f;
        for (std::int32_t group = 0; group < groups_per_row; ++group) {
            const float scale = half_to_float(
                static_cast<std::uint16_t>(scale_row[2 * group] | (scale_row[2 * group + 1] << 8)));
            const std::uint8_t* code_group = code_row + group * 32;
            const std::int32_t base        = group * 64;
            for (std::int32_t j = 0; j < 32; ++j) {
                const std::uint8_t packed = code_group[j];
                const int low             = (static_cast<int>(packed & 0x0fu) ^ 0x08) - 0x08;
                const int high            = (static_cast<int>(packed >> 4) ^ 0x08) - 0x08;
                sum += static_cast<float>(low) * scale * bf16_to_float(x[base + 2 * j]);
                sum += static_cast<float>(high) * scale * bf16_to_float(x[base + 2 * j + 1]);
            }
        }
        y[row] = sum;
    }
}

void expert_gemv_cpu_q6_g64(const std::uint8_t* codes, const std::uint8_t* high,
                            const std::uint8_t* scales, const std::uint16_t* x, float* y,
                            std::int32_t rows, std::int32_t k) {
    const std::int32_t code_bytes_per_row  = k / 2;
    const std::int32_t high_bytes_per_row  = k / 4;
    const std::int32_t groups_per_row      = k / 64;
    const std::int32_t scale_bytes_per_row = groups_per_row * 2;
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::uint8_t* code_row  = codes + static_cast<std::int64_t>(row) * code_bytes_per_row;
        const std::uint8_t* high_row  = high + static_cast<std::int64_t>(row) * high_bytes_per_row;
        const std::uint8_t* scale_row = scales + static_cast<std::int64_t>(row) * scale_bytes_per_row;
        float sum                     = 0.0f;
        for (std::int32_t group = 0; group < groups_per_row; ++group) {
            const float scale = half_to_float(
                static_cast<std::uint16_t>(scale_row[2 * group] | (scale_row[2 * group + 1] << 8)));
            const std::uint8_t* code_group = code_row + group * 32;
            const std::uint8_t* high_group = high_row + group * 16;
            const std::int32_t base        = group * 64;
            for (std::int32_t lane = 0; lane < 32; ++lane) {
                const std::uint8_t packed = code_group[lane];
                const std::uint8_t hi     = high_group[lane >> 1];
                const int shift           = (lane & 1) * 4;
                const int q0 = ((static_cast<int>(packed & 0x0fu) |
                                 ((static_cast<int>(hi >> shift) & 3) << 4)) ^
                                0x20) -
                               0x20;
                const int q1 = ((static_cast<int>(packed >> 4) |
                                 ((static_cast<int>(hi >> (shift + 2)) & 3) << 4)) ^
                                0x20) -
                               0x20;
                sum += static_cast<float>(q0) * scale * bf16_to_float(x[base + 2 * lane]);
                sum += static_cast<float>(q1) * scale * bf16_to_float(x[base + 2 * lane + 1]);
            }
        }
        y[row] = sum;
    }
}

void expert_gemv_cpu_q8_g32(const std::uint8_t* codes, const std::uint8_t* scales,
                            const std::uint16_t* x, float* y, std::int32_t rows,
                            std::int32_t k) {
    const std::int32_t groups_per_row      = k / 32;
    const std::int32_t scale_bytes_per_row = groups_per_row * 2;
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::uint8_t* code_row  = codes + static_cast<std::int64_t>(row) * k;
        const std::uint8_t* scale_row = scales + static_cast<std::int64_t>(row) * scale_bytes_per_row;
        float sum                     = 0.0f;
        for (std::int32_t group = 0; group < groups_per_row; ++group) {
            const float scale = half_to_float(
                static_cast<std::uint16_t>(scale_row[2 * group] | (scale_row[2 * group + 1] << 8)));
            const std::uint8_t* code_group = code_row + group * 32;
            const std::int32_t base        = group * 32;
            for (std::int32_t j = 0; j < 32; ++j) {
                const int code = static_cast<std::int8_t>(code_group[j]);
                sum += static_cast<float>(code) * scale * bf16_to_float(x[base + j]);
            }
        }
        y[row] = sum;
    }
}

} // namespace ninfer::ops::detail