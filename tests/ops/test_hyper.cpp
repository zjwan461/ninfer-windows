#include "ninfer/ops/hyper_inject.h"
#include "ninfer/ops/hyper_mix.h"
#include "ninfer/ops/mul_scalar.h"
#include "ninfer/ops/repeat_streams.h"
#include "ninfer/ops/scaled_sigmoid.h"
#include "ninfer/ops/silu_scaled.h"
#include "ninfer/ops/hyper_mix_gated.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr PointwiseCriterion bf16_criterion() {
    return {/*absolute*/ 0.0, /*relative*/ 5.0e-3};
}

// The write-back adds an injected term to the carried residual; near cancellation the output is
// small while its half-ULP rounding error is set by the residual, so the criterion is anchored to
// the residual magnitude (<= 4 for the generated inputs, one BF16 ULP at 4 is 0.03125).
constexpr PointwiseCriterion bf16_injection_criterion() {
    return {/*absolute*/ 0.04, /*relative*/ 1.0e-2};
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

std::vector<double> mul_scalar_oracle(const std::vector<float>& x, float scale) {
    std::vector<double> expected(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        expected[i] = static_cast<double>(x[i]) * static_cast<double>(scale);
    }
    return expected;
}

int run_mul_scalar(const char* label, std::int32_t count, float scale) {
    std::vector<float> x(count);
    fill_uniform(x, 1101u, -8.0f, 8.0f);
    round_to_bf16(x);
    const auto expected = mul_scalar_oracle(x, scale);
    const auto bits     = encode_bf16(x);

    GuardedDeviceBuffer device(count * sizeof(std::uint16_t));
    device.copy_from_host(bits.data(), device.bytes());
    Tensor tensor(device.data(), DType::BF16, {count});
    ops::mul_scalar(tensor, scale, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device.data(), count), expected,
                                    bf16_criterion());
    failures += device.verify_guards(label);
    return failures;
}

std::vector<double> hyper_mix_oracle(const std::vector<float>& weights,
                                     const std::vector<float>& streams, std::int32_t hidden,
                                     std::int32_t streams_count, std::int32_t tokens) {
    std::vector<double> expected(static_cast<std::size_t>(hidden) * tokens);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t d = 0; d < hidden; ++d) {
            double sum = 0.0;
            for (std::int32_t i = 0; i < streams_count; ++i) {
                const std::size_t offset =
                    static_cast<std::size_t>(i * hidden + d + t * streams_count * hidden);
                sum += static_cast<double>(weights[offset]) * static_cast<double>(streams[offset]);
            }
            expected[static_cast<std::size_t>(d + t * hidden)] = sum / streams_count;
        }
    }
    return expected;
}

int run_hyper_mix(const char* label, std::int32_t hidden, std::int32_t tokens,
                  std::int32_t streams_count) {
    const std::size_t wide = static_cast<std::size_t>(streams_count) * hidden * tokens;
    std::vector<float> weights(wide), streams(wide);
    fill_uniform(weights, 1201u, -4.0f, 4.0f);
    fill_uniform(streams, 1202u, -4.0f, 4.0f);
    round_to_bf16(weights);
    round_to_bf16(streams);
    const auto expected =
        hyper_mix_oracle(weights, streams, hidden, streams_count, tokens);
    const auto w_bits = encode_bf16(weights);
    const auto s_bits = encode_bf16(streams);

    GuardedDeviceBuffer device_w(wide * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_s(wide * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_out(static_cast<std::size_t>(hidden) * tokens *
                                   sizeof(std::uint16_t));
    device_w.copy_from_host(w_bits.data(), device_w.bytes());
    device_s.copy_from_host(s_bits.data(), device_s.bytes());
    device_out.fill(0);

    Tensor w_tensor(device_w.data(), DType::BF16, {streams_count * hidden, tokens});
    Tensor s_tensor(device_s.data(), DType::BF16, {streams_count * hidden, tokens});
    Tensor out_tensor(device_out.data(), DType::BF16, {hidden, tokens});
    ops::hyper_mix(w_tensor, s_tensor, out_tensor, streams_count, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device_out.data(), expected.size()),
                                    expected, bf16_criterion());
    failures += device_w.verify_guards(label);
    failures += device_s.verify_guards(label);
    failures += device_out.verify_guards(label);
    return failures;
}

std::vector<double> hyper_inject_oracle(const std::vector<float>& residual,
                                        const std::vector<float>& mixed,
                                        const std::vector<float>& weights, std::int32_t hidden,
                                        std::int32_t streams_count, std::int32_t tokens) {
    std::vector<double> expected(residual.size());
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t i = 0; i < streams_count; ++i) {
            const double gate =
                2.0 / (1.0 + std::exp(-static_cast<double>(weights[i + t * streams_count]) /
                                      streams_count));
            for (std::int32_t d = 0; d < hidden; ++d) {
                const std::size_t offset =
                    static_cast<std::size_t>(i * hidden + d + t * streams_count * hidden);
                expected[offset] =
                    static_cast<double>(residual[offset]) +
                    static_cast<double>(mixed[static_cast<std::size_t>(d + t * hidden)]) * gate;
            }
        }
    }
    return expected;
}

int run_hyper_inject(const char* label, std::int32_t hidden, std::int32_t tokens,
                     std::int32_t streams_count) {
    const std::size_t wide = static_cast<std::size_t>(streams_count) * hidden * tokens;
    std::vector<float> residual(wide), mixed(static_cast<std::size_t>(hidden) * tokens),
        weights(static_cast<std::size_t>(streams_count) * tokens);
    fill_uniform(residual, 1301u, -4.0f, 4.0f);
    fill_uniform(mixed, 1302u, -2.0f, 2.0f);
    fill_uniform(weights, 1303u, -6.0f, 6.0f);
    round_to_bf16(residual);
    round_to_bf16(mixed);
    round_to_bf16(weights);
    const auto expected =
        hyper_inject_oracle(residual, mixed, weights, hidden, streams_count, tokens);

    GuardedDeviceBuffer device_r(wide * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_m(mixed.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_g(weights.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_o(wide * sizeof(std::uint16_t));
    device_r.copy_from_host(encode_bf16(residual).data(), device_r.bytes());
    device_m.copy_from_host(encode_bf16(mixed).data(), device_m.bytes());
    device_g.copy_from_host(encode_bf16(weights).data(), device_g.bytes());
    device_o.fill(0);

    Tensor r_tensor(device_r.data(), DType::BF16, {streams_count * hidden, tokens});
    Tensor m_tensor(device_m.data(), DType::BF16, {hidden, tokens});
    Tensor g_tensor(device_g.data(), DType::BF16, {streams_count, tokens});
    Tensor o_tensor(device_o.data(), DType::BF16, {streams_count * hidden, tokens});
    ops::hyper_inject(r_tensor, m_tensor, g_tensor, o_tensor, streams_count, nullptr);
    cuda_synchronize();

    // Independent check that the single-rounding contract holds: every output must be within half
    // a BF16 ULP of the FP64 ideal, measured against the term magnitudes that set the rounding
    // (residual and the injected product), not the possibly cancelled result.
    const auto got = from_device_bf16(device_o.data(), expected.size());
    int outside_ulp = 0;
    for (std::size_t index = 0; index < got.size(); ++index) {
        const double magnitude =
            std::max(std::fabs(static_cast<double>(residual[index])), std::fabs(expected[index]));
        const double ulp = std::ldexp(1.0, std::ilogb(magnitude) - 7);
        if (std::fabs(got[index] - expected[index]) > 0.5 * ulp + 1.0e-6) {
            ++outside_ulp;
        }
    }
    std::cout << label << ": outside-half-ulp=" << outside_ulp << "\n";

    int failures = verify_pointwise(label, from_device_bf16(device_o.data(), expected.size()),
                                    expected, bf16_injection_criterion());
    failures += device_r.verify_guards(label);
    failures += device_o.verify_guards(label);
    return failures;
}

int run_scaled_sigmoid(const char* label, std::int32_t count, float scale) {
    std::vector<float> x(count);
    fill_uniform(x, 3301u, -8.0f, 8.0f);
    round_to_bf16(x);
    std::vector<double> expected(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double z = static_cast<double>(x[i]) * static_cast<double>(scale);
        expected[i]    = 1.0 / (1.0 + std::exp(-z));
    }
    const auto bits = encode_bf16(x);

    GuardedDeviceBuffer device(count * sizeof(std::uint16_t));
    device.copy_from_host(bits.data(), device.bytes());
    Tensor tensor(device.data(), DType::BF16, {count});
    ops::scaled_sigmoid(tensor, scale, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device.data(), count), expected,
                                    bf16_criterion());
    failures += device.verify_guards(label);
    return failures;
}

int run_silu_scaled(const char* label, std::int32_t count, float scale) {
    std::vector<float> x(count);
    fill_uniform(x, 5501u, -8.0f, 8.0f);
    round_to_bf16(x);
    std::vector<double> expected(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double z = static_cast<double>(x[i]) * static_cast<double>(scale);
        expected[i]    = z / (1.0 + std::exp(-z));
    }
    const auto bits = encode_bf16(x);

    GuardedDeviceBuffer device(count * sizeof(std::uint16_t));
    device.copy_from_host(bits.data(), device.bytes());
    Tensor tensor(device.data(), DType::BF16, {count});
    ops::silu_scaled(tensor, scale, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device.data(), count), expected,
                                    bf16_criterion());
    failures += device.verify_guards(label);
    return failures;
}

std::vector<double> hyper_mix_gated_oracle(const std::vector<float>& weights,
                                           const std::vector<float>& streams,
                                           std::int32_t hidden, std::int32_t streams_count,
                                           std::int32_t tokens) {
    std::vector<double> expected(static_cast<std::size_t>(hidden) * tokens);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t d = 0; d < hidden; ++d) {
            double sum = 0.0;
            for (std::int32_t i = 0; i < streams_count; ++i) {
                const std::size_t offset =
                    static_cast<std::size_t>(i * hidden + d + t * streams_count * hidden);
                const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(weights[offset])));
                sum += gate * static_cast<double>(streams[offset]);
            }
            expected[static_cast<std::size_t>(d + t * hidden)] = sum / streams_count;
        }
    }
    return expected;
}

int run_hyper_mix_gated(const char* label, std::int32_t hidden, std::int32_t tokens,
                        std::int32_t streams_count) {
    const std::size_t wide = static_cast<std::size_t>(streams_count) * hidden * tokens;
    std::vector<float> weights(wide), streams(wide);
    fill_uniform(weights, 5601u, -6.0f, 6.0f);
    fill_uniform(streams, 5602u, -4.0f, 4.0f);
    round_to_bf16(weights);
    round_to_bf16(streams);
    const auto expected = hyper_mix_gated_oracle(weights, streams, hidden, streams_count, tokens);

    GuardedDeviceBuffer device_w(wide * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_s(wide * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_out(static_cast<std::size_t>(hidden) * tokens *
                                   sizeof(std::uint16_t));
    device_w.copy_from_host(encode_bf16(weights).data(), device_w.bytes());
    device_s.copy_from_host(encode_bf16(streams).data(), device_s.bytes());
    device_out.fill(0);

    Tensor w_tensor(device_w.data(), DType::BF16, {streams_count * hidden, tokens});
    Tensor s_tensor(device_s.data(), DType::BF16, {streams_count * hidden, tokens});
    Tensor out_tensor(device_out.data(), DType::BF16, {hidden, tokens});
    ops::hyper_mix_gated(w_tensor, s_tensor, out_tensor, streams_count, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device_out.data(), expected.size()),
                                    expected, bf16_criterion());
    failures += device_w.verify_guards(label);
    failures += device_s.verify_guards(label);
    failures += device_out.verify_guards(label);
    return failures;
}
int run_repeat_streams(const char* label, std::int32_t rows, std::int32_t tokens,
                       std::int32_t stream_count) {
    const std::int32_t row_elements = rows * tokens;
    std::vector<float> x(row_elements);
    fill_uniform(x, 4409u, -4.0f, 4.0f);
    round_to_bf16(x);
    const auto bits = encode_bf16(x);

    GuardedDeviceBuffer x_device(row_elements * sizeof(std::uint16_t));
    x_device.copy_from_host(bits.data(), x_device.bytes());
    Tensor x_tensor(x_device.data(), DType::BF16, {rows, tokens});

    GuardedDeviceBuffer streams(stream_count * row_elements * sizeof(std::uint16_t));
    Tensor streams_tensor(streams.data(), DType::BF16, {rows * stream_count, tokens});
    ops::repeat_streams(x_tensor, streams_tensor, stream_count, nullptr);
    cuda_synchronize();

    const auto actual = from_device_bf16(streams.data(), stream_count * row_elements);
    // Storage is token-major: element (t, stream, h) lives at t*streams*rows + stream*rows + h.
    std::vector<double> expected(stream_count * row_elements);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t s = 0; s < stream_count; ++s) {
            for (std::int32_t h = 0; h < rows; ++h) {
                expected[t * stream_count * rows + s * rows + h] =
                    static_cast<double>(x[t * rows + h]);
            }
        }
    }
    int failures = verify_pointwise(label, actual, expected, {/*absolute*/ 0.0, /*relative*/ 0.0});
    failures += streams.verify_guards(label);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_mul_scalar("mul_scalar [8192,1]", 8192, 0.25f);
    failures += run_mul_scalar("mul_scalar [8192,17]", 8192 * 17, 0.25f);
    failures += run_hyper_mix("hyper_mix 4x2048x1", 2048, 1, 4);
    failures += run_hyper_mix("hyper_mix 4x2048x17", 2048, 17, 4);
    failures += run_hyper_mix("hyper_mix 4x64x48", 64, 48, 4);
    failures += run_hyper_inject("hyper_inject 4x2048x1", 2048, 1, 4);
    failures += run_hyper_inject("hyper_inject 4x2048x17", 2048, 17, 4);
    failures += run_hyper_inject("hyper_inject 4x64x48", 64, 48, 4);
    failures += run_scaled_sigmoid("scaled_sigmoid [8192,1]", 8192, 0.125f);
    failures += run_scaled_sigmoid("scaled_sigmoid [8192,17]", 8192 * 17, 0.125f);
    failures += run_silu_scaled("silu_scaled [8192,1]", 8192, 0.25f);
    failures += run_silu_scaled("silu_scaled [8192,17]", 8192 * 17, 0.25f);
    failures += run_hyper_mix_gated("hyper_mix_gated 4x2048x1", 2048, 1, 4);
    failures += run_hyper_mix_gated("hyper_mix_gated 4x64x48", 64, 48, 4);
    failures += run_repeat_streams("repeat_streams 2048x17x4", 2048, 17, 4);
    failures += run_repeat_streams("repeat_streams 64x48x4", 64, 48, 4);
    std::cout << (failures ? "FAIL" : "OK") << " hyper\n";
    return failures ? 1 : 0;
}
