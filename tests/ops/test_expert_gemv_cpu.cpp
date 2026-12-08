#include "ops/sparse_moe/cpu/expert_gemv_cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef OK
#define OK "OK"
#endif
#ifndef CHECK
#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition)) {                                                           \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,     \
                         #condition);                                                 \
            return 1;                                                                 \
        }                                                                             \
    } while (false)
#endif

namespace {

constexpr std::uint16_t kHalfOne    = 0x3c00;
constexpr std::uint16_t kHalfHalf   = 0x3800;
constexpr std::uint16_t kHalfQuarter = 0x3400;
constexpr std::uint16_t kHalfTwo    = 0x4000;

std::uint16_t half_bits(int variant) {
    switch (variant & 3) {
        case 0: return kHalfOne;
        case 1: return kHalfHalf;
        case 2: return kHalfQuarter;
        default: return kHalfTwo;
    }
}

float half_value(std::uint16_t bits) {
    switch (bits) {
        case kHalfOne: return 1.0f;
        case kHalfHalf: return 0.5f;
        case kHalfQuarter: return 0.25f;
        default: return 2.0f;
    }
}

std::uint16_t bf16_bits(float value) {
    std::uint32_t wide = 0;
    std::memcpy(&wide, &value, sizeof(wide));
    return static_cast<std::uint16_t>(wide >> 16);
}

float bf16_value(float value) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bf16_bits(value)) << 16;
    float result             = 0.0f;
    std::memcpy(&result, &wide, sizeof(result));
    return result;
}

int run_q4() {
    constexpr std::int32_t kRows = 3;
    constexpr std::int32_t kK    = 128;
    constexpr std::int32_t kG    = kK / 64;
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(kRows) * (kK / 2));
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(kRows) * kG * 2);
    std::vector<int> weights(static_cast<std::size_t>(kRows) * kK);
    for (std::int32_t row = 0; row < kRows; ++row) {
        for (std::int32_t k = 0; k < kK; ++k) {
            weights[static_cast<std::size_t>(row) * kK + k] = static_cast<int>((row * 7 + k * 5) % 15) - 7;
        }
        for (std::int32_t g = 0; g < kG; ++g) {
            const std::uint16_t scale = half_bits(row + g);
            scales[static_cast<std::size_t>(row) * kG * 2 + g * 2 + 0] =
                static_cast<std::uint8_t>(scale & 0xff);
            scales[static_cast<std::size_t>(row) * kG * 2 + g * 2 + 1] =
                static_cast<std::uint8_t>(scale >> 8);
            for (std::int32_t j = 0; j < 32; ++j) {
                const int low  = weights[static_cast<std::size_t>(row) * kK + g * 64 + 2 * j + 0];
                const int high = weights[static_cast<std::size_t>(row) * kK + g * 64 + 2 * j + 1];
                codes[static_cast<std::size_t>(row) * (kK / 2) + g * 32 + j] =
                    static_cast<std::uint8_t>((low & 0x0f) | ((high & 0x0f) << 4));
            }
        }
    }
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kK));
    std::vector<float> xf(static_cast<std::size_t>(kK));
    for (std::int32_t k = 0; k < kK; ++k) {
        const float value = static_cast<float>((k % 9) - 4) * 0.125f;
        x[static_cast<std::size_t>(k)]  = bf16_bits(value);
        xf[static_cast<std::size_t>(k)] = bf16_value(value);
    }
    std::vector<float> y(static_cast<std::size_t>(kRows), 0.0f);
    ninfer::ops::detail::expert_gemv_cpu_q4_g64(codes.data(), scales.data(), x.data(), y.data(),
                                                kRows, kK);
    for (std::int32_t row = 0; row < kRows; ++row) {
        double expected = 0.0;
        for (std::int32_t k = 0; k < kK; ++k) {
            const double scale = half_value(half_bits(row + k / 64));
            expected += static_cast<double>(weights[static_cast<std::size_t>(row) * kK + k]) * scale *
                        static_cast<double>(xf[static_cast<std::size_t>(k)]);
        }
        const double tolerance = 1e-4 * std::max(1.0, std::fabs(expected));
        if (std::fabs(static_cast<double>(y[static_cast<std::size_t>(row)]) - expected) > tolerance) {
            std::fprintf(stderr, "q4 row %d: got %.6f expected %.6f\n", row,
                         static_cast<double>(y[static_cast<std::size_t>(row)]), expected);
            return 1;
        }
    }
    return 0;
}

int run_q6() {
    constexpr std::int32_t kRows = 2;
    constexpr std::int32_t kK    = 128;
    constexpr std::int32_t kG    = kK / 64;
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(kRows) * (kK / 2));
    std::vector<std::uint8_t> high(static_cast<std::size_t>(kRows) * (kK / 4));
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(kRows) * kG * 2);
    std::vector<int> weights(static_cast<std::size_t>(kRows) * kK);
    for (std::int32_t row = 0; row < kRows; ++row) {
        for (std::int32_t k = 0; k < kK; ++k) {
            weights[static_cast<std::size_t>(row) * kK + k] =
                static_cast<int>((row * 11 + k * 7) % 63) - 31;
        }
        for (std::int32_t g = 0; g < kG; ++g) {
            const std::uint16_t scale = half_bits(row + g + 1);
            scales[static_cast<std::size_t>(row) * kG * 2 + g * 2 + 0] =
                static_cast<std::uint8_t>(scale & 0xff);
            scales[static_cast<std::size_t>(row) * kG * 2 + g * 2 + 1] =
                static_cast<std::uint8_t>(scale >> 8);
            std::uint8_t high_group[16] = {};
            for (std::int32_t lane = 0; lane < 32; ++lane) {
                const int q0 = weights[static_cast<std::size_t>(row) * kK + g * 64 + 2 * lane + 0];
                const int q1 = weights[static_cast<std::size_t>(row) * kK + g * 64 + 2 * lane + 1];
                codes[static_cast<std::size_t>(row) * (kK / 2) + g * 32 + lane] =
                    static_cast<std::uint8_t>((q0 & 0x0f) | ((q1 & 0x0f) << 4));
                const int shift = (lane & 1) * 4;
                high_group[lane >> 1] |= static_cast<std::uint8_t>(((q0 >> 4) & 0x3) << shift);
                high_group[lane >> 1] |= static_cast<std::uint8_t>(((q1 >> 4) & 0x3) << (shift + 2));
            }
            for (std::int32_t j = 0; j < 16; ++j) {
                high[static_cast<std::size_t>(row) * (kK / 4) + g * 16 + j] = high_group[j];
            }
        }
    }
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kK));
    std::vector<float> xf(static_cast<std::size_t>(kK));
    for (std::int32_t k = 0; k < kK; ++k) {
        const float value = static_cast<float>((k % 7) - 3) * 0.125f;
        x[static_cast<std::size_t>(k)]  = bf16_bits(value);
        xf[static_cast<std::size_t>(k)] = bf16_value(value);
    }
    std::vector<float> y(static_cast<std::size_t>(kRows), 0.0f);
    ninfer::ops::detail::expert_gemv_cpu_q6_g64(codes.data(), high.data(), scales.data(), x.data(),
                                                y.data(), kRows, kK);
    for (std::int32_t row = 0; row < kRows; ++row) {
        double expected = 0.0;
        for (std::int32_t k = 0; k < kK; ++k) {
            const double scale = half_value(half_bits(row + k / 64 + 1));
            expected += static_cast<double>(weights[static_cast<std::size_t>(row) * kK + k]) * scale *
                        static_cast<double>(xf[static_cast<std::size_t>(k)]);
        }
        const double tolerance = 1e-4 * std::max(1.0, std::fabs(expected));
        if (std::fabs(static_cast<double>(y[static_cast<std::size_t>(row)]) - expected) > tolerance) {
            std::fprintf(stderr, "q6 row %d: got %.6f expected %.6f\n", row,
                         static_cast<double>(y[static_cast<std::size_t>(row)]), expected);
            return 1;
        }
    }
    return 0;
}

int run_q8() {
    constexpr std::int32_t kRows = 2;
    constexpr std::int32_t kK    = 64;
    constexpr std::int32_t kG    = kK / 32;
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(kRows) * kK);
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(kRows) * kG * 2);
    std::vector<int> weights(static_cast<std::size_t>(kRows) * kK);
    for (std::int32_t row = 0; row < kRows; ++row) {
        for (std::int32_t k = 0; k < kK; ++k) {
            weights[static_cast<std::size_t>(row) * kK + k] =
                static_cast<int>((row * 13 + k * 3) % 255) - 127;
            codes[static_cast<std::size_t>(row) * kK + k] =
                static_cast<std::uint8_t>(static_cast<std::int8_t>(weights[static_cast<std::size_t>(row) * kK + k]));
        }
        for (std::int32_t g = 0; g < kG; ++g) {
            const std::uint16_t scale = half_bits(row + g + 2);
            scales[static_cast<std::size_t>(row) * kG * 2 + g * 2 + 0] =
                static_cast<std::uint8_t>(scale & 0xff);
            scales[static_cast<std::size_t>(row) * kG * 2 + g * 2 + 1] =
                static_cast<std::uint8_t>(scale >> 8);
        }
    }
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kK));
    std::vector<float> xf(static_cast<std::size_t>(kK));
    for (std::int32_t k = 0; k < kK; ++k) {
        const float value = static_cast<float>((k % 5) - 2) * 0.125f;
        x[static_cast<std::size_t>(k)]  = bf16_bits(value);
        xf[static_cast<std::size_t>(k)] = bf16_value(value);
    }
    std::vector<float> y(static_cast<std::size_t>(kRows), 0.0f);
    ninfer::ops::detail::expert_gemv_cpu_q8_g32(codes.data(), scales.data(), x.data(), y.data(),
                                                kRows, kK);
    for (std::int32_t row = 0; row < kRows; ++row) {
        double expected = 0.0;
        for (std::int32_t k = 0; k < kK; ++k) {
            const double scale = half_value(half_bits(row + k / 32 + 2));
            expected += static_cast<double>(weights[static_cast<std::size_t>(row) * kK + k]) * scale *
                        static_cast<double>(xf[static_cast<std::size_t>(k)]);
        }
        const double tolerance = 1e-4 * std::max(1.0, std::fabs(expected));
        if (std::fabs(static_cast<double>(y[static_cast<std::size_t>(row)]) - expected) > tolerance) {
            std::fprintf(stderr, "q8 row %d: got %.6f expected %.6f\n", row,
                         static_cast<double>(y[static_cast<std::size_t>(row)]), expected);
            return 1;
        }
    }
    return 0;
}

} // namespace

int main() {
    CHECK(run_q4() == 0);
    CHECK(run_q6() == 0);
    CHECK(run_q8() == 0);
    std::printf("%s expert_gemv_cpu\n", OK);
    return 0;
}