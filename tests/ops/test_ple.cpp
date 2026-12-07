#include "ninfer/ops/ple.h"

#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr PointwiseCriterion bf16_criterion() {
    return {/*absolute*/ 0.02, /*relative*/ 8.0e-3};
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

std::vector<double> gate_oracle(const std::vector<float>& key, const std::vector<float>& query,
                                std::int32_t hidden, std::int32_t streams, std::int32_t tokens) {
    std::vector<double> gate(static_cast<std::size_t>(streams) * tokens);
    for (std::int32_t c = 0; c < streams; ++c) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            double sum = 0.0;
            for (std::int32_t d = 0; d < hidden; ++d) {
                const std::size_t index = static_cast<std::size_t>(t) * streams * hidden +
                                          static_cast<std::size_t>(c * hidden + d);
                sum += static_cast<double>(key[index]) * static_cast<double>(query[index]);
            }
            const double mean      = sum / std::sqrt(static_cast<double>(hidden));
            const double magnitude = std::sqrt(std::max(std::fabs(mean), 1e-6));
            const double sign      = mean > 0.0 ? 1.0 : (mean < 0.0 ? -1.0 : 0.0);
            gate[static_cast<std::size_t>(c) * tokens + t] = sign * magnitude;
        }
    }
    return gate;
}

int run_gate() {
    constexpr std::int32_t kHidden = 8;
    constexpr std::int32_t kStreams = 2;
    constexpr std::int32_t kTokens = 3;
    std::vector<float> key(static_cast<std::size_t>(kStreams) * kHidden * kTokens);
    std::vector<float> query(key.size());
    fill_uniform(key, 1601u, -4.0f, 4.0f);
    fill_uniform(query, 1602u, -4.0f, 4.0f);
    round_to_bf16(key);
    round_to_bf16(query);
    const auto expected = gate_oracle(key, query, kHidden, kStreams, kTokens);

    GuardedDeviceBuffer key_device(key.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer query_device(key.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer gate_device(static_cast<std::size_t>(kStreams) * kTokens * sizeof(float));
    const auto key_bits   = encode_bf16(key);
    const auto query_bits = encode_bf16(query);
    key_device.copy_from_host(key_bits.data(), key_device.bytes());
    query_device.copy_from_host(query_bits.data(), query_device.bytes());

    Tensor key_tensor(key_device.data(), DType::BF16, {kStreams * kHidden, kTokens});
    Tensor query_tensor(query_device.data(), DType::BF16, {kStreams * kHidden, kTokens});
    Tensor gate_tensor(gate_device.data(), DType::FP32, {kStreams, kTokens});
    ops::ple_gate(key_tensor, query_tensor, gate_tensor, kHidden, nullptr);
    cuda_synchronize();

    std::vector<float> gate_host(expected.size());
    gate_device.copy_to_host(gate_host.data(), gate_host.size() * sizeof(float));
    std::vector<double> actual(gate_host.begin(), gate_host.end());
    int failures = verify_pointwise("ple_gate", actual, expected, {/*absolute*/ 1e-6, 1e-6});
    failures += key_device.verify_guards("ple_gate key");
    failures += query_device.verify_guards("ple_gate query");
    failures += gate_device.verify_guards("ple_gate gate");
    return failures;
}

int run_scale() {
    constexpr std::int32_t kHidden = 8;
    constexpr std::int32_t kStreams = 2;
    constexpr std::int32_t kTokens = 3;
    std::vector<float> value(static_cast<std::size_t>(kHidden) * kTokens);
    std::vector<float> gate(static_cast<std::size_t>(kStreams) * kTokens);
    fill_uniform(value, 1611u, -2.0f, 2.0f);
    fill_uniform(gate, 1612u, -6.0f, 6.0f);
    round_to_bf16(value);

    std::vector<double> expected(static_cast<std::size_t>(kStreams) * kHidden * kTokens);
    for (std::int32_t c = 0; c < kStreams; ++c) {
        for (std::int32_t d = 0; d < kHidden; ++d) {
            for (std::int32_t t = 0; t < kTokens; ++t) {
                const double scale = 1.0 / (1.0 + std::exp(-static_cast<double>(gate[c * kTokens + t])));
                expected[static_cast<std::size_t>(t) * (kStreams * kHidden) +
                         static_cast<std::size_t>(c * kHidden + d)] =
                    scale * static_cast<double>(value[static_cast<std::size_t>(t) * kHidden + d]);
            }
        }
    }

    GuardedDeviceBuffer value_device(value.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer gate_device(gate.size() * sizeof(float));
    GuardedDeviceBuffer gated_device(expected.size() * sizeof(std::uint16_t));
    const auto value_bits = encode_bf16(value);
    value_device.copy_from_host(value_bits.data(), value_device.bytes());
    gate_device.copy_from_host(gate.data(), gate_device.bytes());

    Tensor value_tensor(value_device.data(), DType::BF16, {kHidden, kTokens});
    Tensor gate_tensor(gate_device.data(), DType::FP32, {kStreams, kTokens});
    Tensor gated_tensor(gated_device.data(), DType::BF16, {kStreams * kHidden, kTokens});
    ops::ple_scale(value_tensor, gate_tensor, gated_tensor, kStreams, kHidden, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise("ple_scale",
                                    from_device_bf16(gated_device.data(), expected.size()), expected,
                                    bf16_criterion());
    failures += value_device.verify_guards("ple_scale value");
    failures += gate_device.verify_guards("ple_scale gate");
    failures += gated_device.verify_guards("ple_scale gated");
    return failures;
}

int run_conv() {
    constexpr std::int32_t kStreams  = 2;
    constexpr std::int32_t kHidden   = 4;
    constexpr std::int32_t kChannels = kStreams * kHidden;
    constexpr std::int32_t kTokens    = 3;
    constexpr std::int32_t kKernel    = 4;
    constexpr std::int32_t kDilation  = 2;
    constexpr std::int32_t kState     = (kKernel - 1) * kDilation;
    std::vector<float> gated(static_cast<std::size_t>(kChannels) * kTokens);
    std::vector<float> normed(gated.size());
    std::vector<float> weight(static_cast<std::size_t>(kKernel) * kChannels);
    std::vector<float> state(static_cast<std::size_t>(kChannels) * kState);
    fill_uniform(gated, 1621u, -2.0f, 2.0f);
    fill_uniform(normed, 1622u, -2.0f, 2.0f);
    fill_uniform(weight, 1623u, -1.0f, 1.0f);
    fill_uniform(state, 1624u, -2.0f, 2.0f);
    round_to_bf16(gated);
    round_to_bf16(normed);
    round_to_bf16(weight);
    round_to_bf16(state);

    std::vector<double> expected(gated.size());
    for (std::int32_t c = 0; c < kChannels; ++c) {
        for (std::int32_t t = 0; t < kTokens; ++t) {
            double accumulator = 0.0;
            for (std::int32_t k = 0; k < kKernel; ++k) {
                const std::int32_t source = t - (kKernel - 1 - k) * kDilation;
                double value              = 0.0;
                if (source >= 0) {
                    value = normed[static_cast<std::size_t>(source) * kChannels + c];
                } else {
                    const std::int32_t slot = kState + source;
                    if (slot >= 0) value = state[static_cast<std::size_t>(c) * kState + slot];
                }
                accumulator += weight[static_cast<std::size_t>(k) * kChannels + c] * value;
            }
            const double activated = accumulator / (1.0 + std::exp(-accumulator));
            expected[static_cast<std::size_t>(t) * kChannels + c] =
                static_cast<double>(gated[static_cast<std::size_t>(t) * kChannels + c]) + activated;
        }
    }

    GuardedDeviceBuffer gated_device(gated.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer normed_device(gated.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer weight_device(weight.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer state_device(state.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer out_device(gated.size() * sizeof(std::uint16_t));
    const auto gated_bits  = encode_bf16(gated);
    const auto normed_bits = encode_bf16(normed);
    const auto weight_bits = encode_bf16(weight);
    const auto state_bits  = encode_bf16(state);
    gated_device.copy_from_host(gated_bits.data(), gated_device.bytes());
    normed_device.copy_from_host(normed_bits.data(), normed_device.bytes());
    weight_device.copy_from_host(weight_bits.data(), weight_device.bytes());
    state_device.copy_from_host(state_bits.data(), state_device.bytes());

    Tensor gated_tensor(gated_device.data(), DType::BF16, {kChannels, kTokens});
    Tensor normed_tensor(normed_device.data(), DType::BF16, {kChannels, kTokens});
    // Stored [kernel, channels] in row-major order, i.e. weight[k * channels + c].
    Tensor weight_tensor(weight_device.data(), DType::BF16, {kKernel, kChannels});
    Tensor state_tensor(state_device.data(), DType::BF16, {kChannels, kState});
    Tensor out_tensor(out_device.data(), DType::BF16, {kChannels, kTokens});
    ops::ple_conv(gated_tensor, normed_tensor, weight_tensor, state_tensor, out_tensor, kDilation,
                  kStreams, kHidden, nullptr);
    ops::ple_conv_state_update(normed_tensor, state_tensor, kStreams, kHidden, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise("ple_conv", from_device_bf16(out_device.data(), expected.size()),
                                    expected, bf16_criterion());
    std::vector<double> state_expected(state.size(), 0.0);
    for (std::int32_t c = 0; c < kChannels; ++c) {
        for (std::int32_t slot = 0; slot < kState; ++slot) {
            const std::int32_t source = kTokens - kState + slot;
            state_expected[static_cast<std::size_t>(c) * kState + slot] =
                source >= 0 ? static_cast<double>(normed[static_cast<std::size_t>(source) * kChannels + c])
                            : 0.0;
        }
    }
    failures += verify_pointwise("ple_conv state", from_device_bf16(state_device.data(), state.size()),
                                 state_expected, {/*absolute*/ 0.0, /*relative*/ 0.0});
    failures += gated_device.verify_guards("ple_conv gated");
    failures += normed_device.verify_guards("ple_conv normed");
    failures += weight_device.verify_guards("ple_conv weight");
    failures += state_device.verify_guards("ple_conv state");
    failures += out_device.verify_guards("ple_conv out");
    return failures;
}


// The rewind ring is addressed by the token's absolute position on the device, so a captured
// round can replay at any frontier. Exercise a run that wraps the ring: the newest `H` tokens must
// land in their own slots and the older ones must be overwritten.
int run_history_record() {
    constexpr std::int32_t kChannels = 5;
    constexpr std::int32_t kTokens   = 7;
    constexpr std::int32_t kRing     = 4;

    std::vector<float> normed(static_cast<std::size_t>(kChannels) * kTokens);
    fill_uniform(normed, 1701u, -2.0f, 2.0f);
    round_to_bf16(normed);
    const std::vector<std::int32_t> positions{11, 12, 13, 14, 15, 16, 17};
    std::vector<float> ring(static_cast<std::size_t>(kChannels) * kRing, 0.0f);

    GuardedDeviceBuffer normed_device(normed.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer positions_device(positions.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer ring_device(ring.size() * sizeof(std::uint16_t));
    const auto normed_bits = encode_bf16(normed);
    normed_device.copy_from_host(normed_bits.data(), normed_device.bytes());
    positions_device.copy_from_host(positions.data(), positions_device.bytes());
    ring_device.copy_from_host(ring.data(), ring_device.bytes());

    Tensor normed_tensor(normed_device.data(), DType::BF16, {kChannels, kTokens});
    Tensor positions_tensor(positions_device.data(), DType::I32, {kTokens});
    Tensor ring_tensor(ring_device.data(), DType::BF16, {kChannels, kRing});
    ops::ple_history_record(normed_tensor, positions_tensor, ring_tensor, nullptr);
    cuda_synchronize();

    // Only the newest kRing tokens are kept; slot = position mod kRing.
    std::vector<double> expected(ring.size(), 0.0);
    for (std::int32_t token = kTokens - kRing; token < kTokens; ++token) {
        const std::int32_t slot = positions[static_cast<std::size_t>(token)] % kRing;
        for (std::int32_t channel = 0; channel < kChannels; ++channel) {
            expected[static_cast<std::size_t>(slot) * kChannels + channel] =
                static_cast<double>(normed[static_cast<std::size_t>(token) * kChannels + channel]);
        }
    }
    int failures = verify_pointwise("ple_history_record",
                                    from_device_bf16(ring_device.data(), ring.size()), expected,
                                    {/*absolute*/ 0.0, /*relative*/ 0.0});
    failures += normed_device.verify_guards("ple_history_record normed");
    failures += positions_device.verify_guards("ple_history_record positions");
    failures += ring_device.verify_guards("ple_history_record ring");
    return failures;
}

} // namespace

int main() {
    int failures = run_gate();
    failures += run_scale();
    failures += run_conv();
    failures += run_history_record();
    if (failures == 0) {
        std::cout << "OK ple\n";
    }
    return failures == 0 ? 0 : 1;
}
