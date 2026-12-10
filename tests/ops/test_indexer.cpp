#include "ninfer/ops/indexer.h"

#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

struct Checker {
    int failures = 0;
    void operator()(bool ok, const std::string& name) {
        if (!ok) {
            std::cout << "FAIL: " << name << "\n";
            ++failures;
        }
    }
};

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

int run_cos_sin() {
    constexpr std::int32_t kRotary = 4;
    constexpr std::int32_t kTokens = 3;
    constexpr float kTheta         = 10000.0f;
    const std::vector<std::int32_t> positions{0, 1, 5};
    GuardedDeviceBuffer positions_device(static_cast<std::size_t>(kTokens) * sizeof(std::int32_t));
    positions_device.copy_from_host(positions.data(), positions_device.bytes());
    GuardedDeviceBuffer cos_device(static_cast<std::size_t>(kRotary) * kTokens * sizeof(float));
    GuardedDeviceBuffer sin_device(cos_device.bytes());
    Tensor positions_tensor(positions_device.data(), DType::I32, {kTokens, 1});
    Tensor cos_tensor(cos_device.data(), DType::FP32, {kRotary, kTokens});
    Tensor sin_tensor(sin_device.data(), DType::FP32, {kRotary, kTokens});
    ops::indexer_cos_sin(positions_tensor, kTheta, kRotary, cos_tensor, sin_tensor, nullptr);
    cuda_synchronize();
    std::vector<float> cos_host(static_cast<std::size_t>(kRotary) * kTokens);
    std::vector<float> sin_host(cos_host.size());
    cos_device.copy_to_host(cos_host.data(), cos_host.size() * sizeof(float));
    sin_device.copy_to_host(sin_host.data(), sin_host.size() * sizeof(float));
    Checker check;
    for (std::int32_t t = 0; t < kTokens; ++t) {
        for (std::int32_t i = 0; i < kRotary / 2; ++i) {
            const double frequency =
                std::pow(static_cast<double>(kTheta), -2.0 * i / static_cast<double>(kRotary));
            const double angle = positions[t] * frequency;
            const std::size_t low  = static_cast<std::size_t>(t) * kRotary + i;
            const std::size_t high = low + kRotary / 2;
            check(std::fabs(cos_host[low] - std::cos(angle)) < 1e-5 &&
                      std::fabs(cos_host[high] - std::cos(angle)) < 1e-5,
                  "cos " + std::to_string(t) + "/" + std::to_string(i));
            check(std::fabs(sin_host[low] - std::sin(angle)) < 1e-5,
                  "sin " + std::to_string(t) + "/" + std::to_string(i));
        }
    }
    return check.failures;
}

int run_copy_columns() {
    constexpr std::int32_t kChannels = 2;
    constexpr std::int32_t kColumns  = 5;
    constexpr std::int32_t kCopy     = 2;
    std::vector<float> src(static_cast<std::size_t>(kChannels) * kColumns);
    fill_uniform(src, 1701u, -4.0f, 4.0f);
    round_to_bf16(src);
    GuardedDeviceBuffer src_device(src.size() * sizeof(std::uint16_t));
    src_device.copy_from_host(encode_bf16(src).data(), src_device.bytes());
    std::vector<float> dst(static_cast<std::size_t>(kChannels) * (kCopy + 1), 0.0f);
    GuardedDeviceBuffer dst_device(dst.size() * sizeof(std::uint16_t));
    dst_device.copy_from_host(encode_bf16(dst).data(), dst_device.bytes());
    Tensor src_tensor(src_device.data(), DType::BF16, {kChannels, kColumns});
    Tensor dst_tensor(dst_device.data(), DType::BF16, {kChannels, kCopy + 1});
    ops::indexer_copy_columns(src_tensor, 1, kCopy, dst_tensor, 1, nullptr);
    cuda_synchronize();
    const auto actual = from_device_bf16(dst_device.data(), dst.size());
    Checker check;
    for (std::int32_t c = 0; c < kChannels; ++c) {
        for (std::int32_t j = 0; j < kCopy + 1; ++j) {
            const double expected =
                j == 0 ? 0.0
                       : src[static_cast<std::size_t>(1 + j - 1) * kChannels + c];
            check(actual[static_cast<std::size_t>(j) * kChannels + c] == expected,
                  "copy " + std::to_string(c) + "/" + std::to_string(j));
        }
    }
    return check.failures;
}

int run_group_mean() {
    constexpr std::int32_t kChannels = 2;
    constexpr std::int32_t kColumns  = 6;
    constexpr std::int32_t kGroup    = 3;
    std::vector<float> x(static_cast<std::size_t>(kChannels) * kColumns);
    fill_uniform(x, 1702u, -4.0f, 4.0f);
    round_to_bf16(x);
    GuardedDeviceBuffer x_device(x.size() * sizeof(std::uint16_t));
    x_device.copy_from_host(encode_bf16(x).data(), x_device.bytes());
    GuardedDeviceBuffer out_device(static_cast<std::size_t>(kChannels) * (kColumns / kGroup) *
                                   sizeof(std::uint16_t));
    Tensor x_tensor(x_device.data(), DType::BF16, {kChannels, kColumns});
    Tensor out_tensor(out_device.data(), DType::BF16, {kChannels, kColumns / kGroup});
    ops::indexer_group_mean(x_tensor, kGroup, out_tensor, nullptr);
    cuda_synchronize();
    const auto actual = from_device_bf16(out_device.data(), kChannels * (kColumns / kGroup));
    Checker check;
    for (std::int32_t c = 0; c < kChannels; ++c) {
        for (std::int32_t g = 0; g < kColumns / kGroup; ++g) {
            double sum = 0.0;
            for (std::int32_t k = 0; k < kGroup; ++k) {
                sum += x[static_cast<std::size_t>(g * kGroup + k) * kChannels + c];
            }
            check(std::fabs(actual[static_cast<std::size_t>(g) * kChannels + c] - sum / kGroup) <=
                      0.02,
                  "mean " + std::to_string(c) + "/" + std::to_string(g));
        }
    }
    return check.failures;
}

int run_rope_apply() {
    constexpr std::int32_t kRotate   = 4;
    constexpr std::int32_t kRotary   = 2;
    constexpr std::int32_t kTokens   = 2;
    constexpr std::int32_t kChannels = kRotate;
    std::vector<float> x(static_cast<std::size_t>(kChannels) * kTokens);
    fill_uniform(x, 1703u, -2.0f, 2.0f);
    round_to_bf16(x);
    std::vector<float> cos(static_cast<std::size_t>(kRotary) * kTokens);
    std::vector<float> sin(cos.size());
    for (std::int32_t t = 0; t < kTokens; ++t) {
        const float angle                           = 0.5f * t + 0.25f;
        cos[static_cast<std::size_t>(t) * kRotary]      = std::cos(angle);
        cos[static_cast<std::size_t>(t) * kRotary + 1]  = std::cos(angle);
        sin[static_cast<std::size_t>(t) * kRotary]      = std::sin(angle);
        sin[static_cast<std::size_t>(t) * kRotary + 1]  = std::sin(angle);
    }
    GuardedDeviceBuffer x_device(x.size() * sizeof(std::uint16_t));
    x_device.copy_from_host(encode_bf16(x).data(), x_device.bytes());
    GuardedDeviceBuffer cos_device(cos.size() * sizeof(float));
    cos_device.copy_from_host(cos.data(), cos_device.bytes());
    GuardedDeviceBuffer sin_device(sin.size() * sizeof(float));
    sin_device.copy_from_host(sin.data(), sin_device.bytes());
    GuardedDeviceBuffer out_device(x_device.bytes());
    Tensor x_tensor(x_device.data(), DType::BF16, {kChannels, kTokens});
    Tensor out_tensor(out_device.data(), DType::BF16, {kChannels, kTokens});
    Tensor cos_tensor(cos_device.data(), DType::FP32, {kRotary, kTokens});
    Tensor sin_tensor(sin_device.data(), DType::FP32, {kRotary, kTokens});
    ops::indexer_rope_apply(x_tensor, kRotate, kRotary, cos_tensor, sin_tensor, out_tensor, nullptr);
    cuda_synchronize();
    const auto actual = from_device_bf16(out_device.data(), x.size());
    Checker check;
    for (std::int32_t t = 0; t < kTokens; ++t) {
        const std::size_t base   = static_cast<std::size_t>(t) * kChannels;
        const double c           = cos[static_cast<std::size_t>(t) * kRotary];
        const double s           = sin[static_cast<std::size_t>(t) * kRotary];
        const double expected0   = x[base] * c - x[base + 1] * s;
        const double expected1   = x[base + 1] * c + x[base] * s;
        check(std::fabs(actual[base] - expected0) <= 0.02, "rope low " + std::to_string(t));
        check(std::fabs(actual[base + 1] - expected1) <= 0.02, "rope high " + std::to_string(t));
        check(actual[base + 2] == x[base + 2], "rope copy " + std::to_string(t));
    }
    return check.failures;
}

int run_scores() {
    constexpr std::int32_t kHeads   = 2;
    constexpr std::int32_t kHeadDim = 4;
    constexpr std::int32_t kTokens  = 2;
    constexpr std::int32_t kGroups  = 3;
    std::vector<float> q(static_cast<std::size_t>(kHeads) * kHeadDim * kTokens);
    fill_uniform(q, 1704u, -2.0f, 2.0f);
    round_to_bf16(q);
    std::vector<float> k(static_cast<std::size_t>(kHeadDim) * kGroups);
    fill_uniform(k, 1705u, -2.0f, 2.0f);
    round_to_bf16(k);
    GuardedDeviceBuffer q_device(q.size() * sizeof(std::uint16_t));
    q_device.copy_from_host(encode_bf16(q).data(), q_device.bytes());
    GuardedDeviceBuffer k_device(k.size() * sizeof(std::uint16_t));
    k_device.copy_from_host(encode_bf16(k).data(), k_device.bytes());
    GuardedDeviceBuffer scores_device(static_cast<std::size_t>(kGroups) * kTokens * sizeof(float));
    Tensor q_tensor(q_device.data(), DType::BF16, {kHeads * kHeadDim, kTokens});
    Tensor k_tensor(k_device.data(), DType::BF16, {kHeadDim, kGroups});
    Tensor scores_tensor(scores_device.data(), DType::FP32, {kGroups, kTokens});
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    ops::indexer_scores(q_tensor, k_tensor, scores_tensor, kHeads, kHeadDim, scale, nullptr);
    cuda_synchronize();
    std::vector<float> actual(kGroups * kTokens);
    scores_device.copy_to_host(actual.data(), actual.size() * sizeof(float));
    Checker check;
    for (std::int32_t g = 0; g < kGroups; ++g) {
        for (std::int32_t t = 0; t < kTokens; ++t) {
            // The reference applies relu per head and then sums the heads.
            double total = 0.0;
            for (std::int32_t head = 0; head < kHeads; ++head) {
                double head_sum = 0.0;
                for (std::int32_t c = 0; c < kHeadDim; ++c) {
                    head_sum += static_cast<double>(
                                    q[static_cast<std::size_t>(t) * kHeads * kHeadDim +
                                      head * kHeadDim + c]) *
                                static_cast<double>(k[static_cast<std::size_t>(g) * kHeadDim + c]);
                }
                if (head_sum > 0.0) { total += head_sum; }
            }
            const double expected = total * scale;
            check(std::fabs(actual[static_cast<std::size_t>(t) * kGroups + g] -
                            static_cast<float>(expected)) <= 0.02,
                  "score " + std::to_string(g) + "/" + std::to_string(t));
        }
    }
    return check.failures;
}

int run_topk() {
    constexpr std::int32_t kGroups = 16;
    constexpr std::int32_t kTokens = 3;
    constexpr std::int32_t kK      = 5;
    std::vector<float> scores(static_cast<std::size_t>(kGroups) * kTokens);
    fill_uniform(scores, 1706u, 0.0f, 1.0f);
    GuardedDeviceBuffer scores_device(scores.size() * sizeof(float));
    scores_device.copy_from_host(scores.data(), scores_device.bytes());
    GuardedDeviceBuffer selection_device(static_cast<std::size_t>(kK) * kTokens *
                                         sizeof(std::int32_t));
    std::vector<std::int32_t> initial(static_cast<std::size_t>(kK) * kTokens, -1);
    selection_device.copy_from_host(initial.data(), selection_device.bytes());
    Tensor scores_tensor(scores_device.data(), DType::FP32, {kGroups, kTokens});
    Tensor selection_tensor(selection_device.data(), DType::I32, {kK, kTokens});
    ops::indexer_topk(scores_tensor, kK, selection_tensor, nullptr);
    cuda_synchronize();
    std::vector<std::int32_t> actual(kK * kTokens);
    selection_device.copy_to_host(actual.data(), actual.size() * sizeof(std::int32_t));
    Checker check;
    for (std::int32_t t = 0; t < kTokens; ++t) {
        std::vector<float> column(kGroups);
        for (std::int32_t g = 0; g < kGroups; ++g) {
            column[g] = scores[static_cast<std::size_t>(t) * kGroups + g];
        }
        std::sort(column.begin(), column.end(), std::greater<float>());
        for (std::int32_t rank = 0; rank < kK; ++rank) {
            const std::int32_t selected =
                actual[static_cast<std::size_t>(t) * kK + rank];
            const bool in_range = selected >= 0 && selected < kGroups;
            check(in_range, "range " + std::to_string(rank) + "/" + std::to_string(t));
            if (in_range) {
                check(scores[static_cast<std::size_t>(t) * kGroups + selected] == column[rank],
                      "value " + std::to_string(rank) + "/" + std::to_string(t));
            }
        }
    }
    return check.failures;
}

int run_group_mean_f32() {
    constexpr std::int32_t kChannels = 3;
    constexpr std::int32_t kColumns  = 8;
    constexpr std::int32_t kGroup    = 4;
    std::vector<float> x(static_cast<std::size_t>(kChannels) * kColumns);
    fill_uniform(x, 1707u, -4.0f, 4.0f);
    GuardedDeviceBuffer x_device(x.size() * sizeof(float));
    x_device.copy_from_host(x.data(), x_device.bytes());
    GuardedDeviceBuffer out_device(static_cast<std::size_t>(kChannels) * (kColumns / kGroup) *
                                   sizeof(float));
    Tensor x_tensor(x_device.data(), DType::FP32, {kChannels, kColumns});
    Tensor out_tensor(out_device.data(), DType::FP32, {kChannels, kColumns / kGroup});
    ops::indexer_group_mean_f32(x_tensor, kGroup, out_tensor, nullptr);
    cuda_synchronize();
    std::vector<float> actual(kChannels * (kColumns / kGroup));
    out_device.copy_to_host(actual.data(), actual.size() * sizeof(float));
    Checker check;
    for (std::int32_t c = 0; c < kChannels; ++c) {
        for (std::int32_t g = 0; g < kColumns / kGroup; ++g) {
            double sum = 0.0;
            for (std::int32_t k = 0; k < kGroup; ++k) {
                sum += x[static_cast<std::size_t>(g * kGroup + k) * kChannels + c];
            }
            check(std::fabs(actual[static_cast<std::size_t>(g) * kChannels + c] -
                            static_cast<float>(sum / kGroup)) <= 1e-5,
                  "mean_f32 " + std::to_string(c) + "/" + std::to_string(g));
        }
    }
    return check.failures;
}

int run_group_first() {
    constexpr std::int32_t kChannels = 3;
    constexpr std::int32_t kColumns  = 8;
    constexpr std::int32_t kGroup    = 4;
    std::vector<float> x(static_cast<std::size_t>(kChannels) * kColumns);
    fill_uniform(x, 1713u, -4.0f, 4.0f);
    GuardedDeviceBuffer x_device(x.size() * sizeof(float));
    x_device.copy_from_host(x.data(), x_device.bytes());
    GuardedDeviceBuffer out_device(static_cast<std::size_t>(kChannels) * (kColumns / kGroup) *
                                   sizeof(float));
    Tensor x_tensor(x_device.data(), DType::FP32, {kChannels, kColumns});
    Tensor out_tensor(out_device.data(), DType::FP32, {kChannels, kColumns / kGroup});
    ops::indexer_group_first(x_tensor, kGroup, out_tensor, nullptr);
    cuda_synchronize();
    std::vector<float> actual(kChannels * (kColumns / kGroup));
    out_device.copy_to_host(actual.data(), actual.size() * sizeof(float));
    Checker check;
    for (std::int32_t c = 0; c < kChannels; ++c) {
        for (std::int32_t g = 0; g < kColumns / kGroup; ++g) {
            check(std::fabs(actual[static_cast<std::size_t>(g) * kChannels + c] -
                            x[static_cast<std::size_t>(g * kGroup) * kChannels + c]) <= 1e-6,
                  "first " + std::to_string(c) + "/" + std::to_string(g));
        }
    }
    return check.failures;
}

int run_norm_rope() {
    constexpr std::int32_t kHeads    = 1;
    constexpr std::int32_t kHeadDim  = 4;
    constexpr std::int32_t kRotary   = 2;
    constexpr std::int32_t kTokens   = 2;
    constexpr float kEps             = 1e-6f;
    std::vector<float> x(static_cast<std::size_t>(kHeadDim) * kTokens);
    fill_uniform(x, 1708u, -2.0f, 2.0f);
    round_to_bf16(x);
    std::vector<float> w{0.1f, -0.2f, 0.3f, 0.0f};
    std::vector<float> cos(static_cast<std::size_t>(kRotary) * kTokens);
    std::vector<float> sin(cos.size());
    for (std::int32_t t = 0; t < kTokens; ++t) {
        cos[static_cast<std::size_t>(t) * kRotary]     = std::cos(0.3f * t);
        sin[static_cast<std::size_t>(t) * kRotary]     = std::sin(0.3f * t);
    }
    GuardedDeviceBuffer x_device(x.size() * sizeof(std::uint16_t));
    x_device.copy_from_host(encode_bf16(x).data(), x_device.bytes());
    GuardedDeviceBuffer w_device(w.size() * sizeof(std::uint16_t));
    w_device.copy_from_host(encode_bf16(w).data(), w_device.bytes());
    GuardedDeviceBuffer cos_device(cos.size() * sizeof(float));
    cos_device.copy_from_host(cos.data(), cos_device.bytes());
    GuardedDeviceBuffer sin_device(sin.size() * sizeof(float));
    sin_device.copy_from_host(sin.data(), sin_device.bytes());
    GuardedDeviceBuffer out_device(x_device.bytes());
    Tensor x_tensor(x_device.data(), DType::BF16, {kHeadDim, kTokens});
    Tensor w_tensor(w_device.data(), DType::BF16, {kHeadDim});
    Tensor out_tensor(out_device.data(), DType::BF16, {kHeadDim, kTokens});
    Tensor cos_tensor(cos_device.data(), DType::FP32, {kRotary, kTokens});
    Tensor sin_tensor(sin_device.data(), DType::FP32, {kRotary, kTokens});
    ops::indexer_norm_rope(x_tensor, w_tensor, cos_tensor, sin_tensor, kHeads, kRotary, kEps,
                           out_tensor, nullptr);
    cuda_synchronize();
    const auto actual = from_device_bf16(out_device.data(), x.size());
    Checker check;
    for (std::int32_t t = 0; t < kTokens; ++t) {
        double mean = 0.0;
        for (std::int32_t c = 0; c < kHeadDim; ++c) {
            mean += static_cast<double>(x[static_cast<std::size_t>(t) * kHeadDim + c]) *
                    x[static_cast<std::size_t>(t) * kHeadDim + c];
        }
        const double rstd = 1.0 / std::sqrt(mean / kHeadDim + kEps);
        std::vector<double> y(kHeadDim);
        for (std::int32_t c = 0; c < kHeadDim; ++c) {
            y[c] = x[static_cast<std::size_t>(t) * kHeadDim + c] * (1.0 + w[c]) * rstd;
        }
        const double c0 = cos[static_cast<std::size_t>(t) * kRotary];
        const double s0 = sin[static_cast<std::size_t>(t) * kRotary];
        const double e0 = y[0] * c0 - y[1] * s0;
        const double e1 = y[1] * c0 + y[0] * s0;
        const std::size_t base = static_cast<std::size_t>(t) * kHeadDim;
        check(std::fabs(actual[base] - e0) <= 0.02, "norm_rope low " + std::to_string(t));
        check(std::fabs(actual[base + 1] - e1) <= 0.02, "norm_rope high " + std::to_string(t));
        check(std::fabs(actual[base + 2] - y[2]) <= 0.02 && std::fabs(actual[base + 3] - y[3]) <= 0.02,
              "norm_rope copy " + std::to_string(t));
    }
    return check.failures;
}

int run_topk_masked() {
    constexpr std::int32_t kGroups = 16;
    constexpr std::int32_t kTokens = 4;
    constexpr std::int32_t kK      = 8;
    constexpr std::int32_t kRatio  = 4;
    std::vector<float> scores(static_cast<std::size_t>(kGroups) * kTokens);
    fill_uniform(scores, 1709u, 0.0f, 1.0f);
    std::vector<std::int32_t> positions{3, 6, 1, 15};
    GuardedDeviceBuffer scores_device(scores.size() * sizeof(float));
    scores_device.copy_from_host(scores.data(), scores_device.bytes());
    GuardedDeviceBuffer positions_device(positions.size() * sizeof(std::int32_t));
    positions_device.copy_from_host(positions.data(), positions_device.bytes());
    GuardedDeviceBuffer selection_device(static_cast<std::size_t>(kK) * kTokens * sizeof(std::int32_t));
    std::vector<std::int32_t> initial(static_cast<std::size_t>(kK) * kTokens, -1);
    selection_device.copy_from_host(initial.data(), selection_device.bytes());
    Tensor scores_tensor(scores_device.data(), DType::FP32, {kGroups, kTokens});
    Tensor positions_tensor(positions_device.data(), DType::I32, {kTokens, 1});
    Tensor selection_tensor(selection_device.data(), DType::I32, {kK, kTokens});
    ops::indexer_topk_masked(scores_tensor, positions_tensor, kRatio, kK, selection_tensor, nullptr);
    cuda_synchronize();
    std::vector<std::int32_t> actual(kK * kTokens);
    selection_device.copy_to_host(actual.data(), actual.size() * sizeof(std::int32_t));
    Checker check;
    for (std::int32_t t = 0; t < kTokens; ++t) {
        const std::int32_t last_complete = (positions[t] + 1) / kRatio;
        std::vector<float> candidates;
        for (std::int32_t g = 0; g < kGroups && g < last_complete; ++g) {
            candidates.push_back(scores[static_cast<std::size_t>(t) * kGroups + g]);
        }
        std::sort(candidates.begin(), candidates.end(), std::greater<float>());
        for (std::int32_t rank = 0; rank < kK; ++rank) {
            const std::int32_t selected =
                actual[static_cast<std::size_t>(t) * kK + rank];
            if (rank < static_cast<std::int32_t>(candidates.size())) {
                const bool in_range   = selected >= 0 && selected < last_complete;
                const bool value_ok   =
                    in_range && scores[static_cast<std::size_t>(t) * kGroups + selected] ==
                                    candidates[rank];
                check(in_range && value_ok,
                      "masked " + std::to_string(rank) + "/" + std::to_string(t));
                if (!(in_range && value_ok)) {
                    std::fprintf(stderr, "diag token %d rank %d sel %d score %.6f expect %.6f last_complete %d\n",
                                 t, rank, selected,
                                 in_range ? static_cast<double>(
                                                scores[static_cast<std::size_t>(t) * kGroups + selected])
                                          : 0.0,
                                 static_cast<double>(candidates[rank]), last_complete);
                }
            } else {
                check(selected == -1, "masked pad " + std::to_string(rank) + "/" + std::to_string(t));
            }
        }
    }
    return check.failures;
}

// The selection is a function of the scores alone, so a tie at the k-th score has one answer: the
// reference indexer takes the lower block indices. The fill used to take whichever rows the threads
// reached first, which made repeated identical requests select different cells whenever a repeated
// prompt gave many pools the same score - and every one of those choices passed the score-value
// check the masked case above makes.
int run_topk_masked_ties() {
    constexpr std::int32_t kGroups = 64;
    constexpr std::int32_t kK      = 16;
    constexpr std::int32_t kTokens = 1;
    constexpr std::int32_t kRatio  = 1;
    const std::int32_t position    = kGroups - 1;
    std::vector<std::int32_t> lowest;
    for (std::int32_t i = 0; i < kK; ++i) { lowest.push_back(i); }

    const auto run = [&](const std::vector<float>& scores) {
        GuardedDeviceBuffer scores_device(scores.size() * sizeof(float));
        scores_device.copy_from_host(scores.data(), scores_device.bytes());
        GuardedDeviceBuffer positions_device(sizeof(std::int32_t));
        positions_device.copy_from_host(&position, sizeof(position));
        GuardedDeviceBuffer selection_device(static_cast<std::size_t>(kK) * sizeof(std::int32_t));
        const std::vector<std::int32_t> initial(static_cast<std::size_t>(kK), -1);
        Tensor scores_tensor(scores_device.data(), DType::FP32, {kGroups, kTokens});
        Tensor positions_tensor(positions_device.data(), DType::I32, {kTokens, 1});
        Tensor selection_tensor(selection_device.data(), DType::I32, {kK, kTokens});
        std::vector<std::int32_t> first;
        Checker check;
        for (int repeat = 0; repeat < 4; ++repeat) {
            selection_device.copy_from_host(initial.data(), selection_device.bytes());
            ops::indexer_topk_masked(scores_tensor, positions_tensor, kRatio, kK, selection_tensor,
                                     nullptr);
            cuda_synchronize();
            std::vector<std::int32_t> actual(static_cast<std::size_t>(kK), -1);
            selection_device.copy_to_host(actual.data(), actual.size() * sizeof(std::int32_t));
            if (repeat == 0) {
                first = actual;
                check(actual == lowest, "tied cutoff takes the lowest indices");
                if (actual != lowest) {
                    std::fprintf(stderr, "diag selection");
                    for (const std::int32_t index : actual) { std::fprintf(stderr, " %d", index); }
                    std::fprintf(stderr, "\n");
                }
            } else {
                check(actual == first, "repeated call selects the same cells");
            }
        }
        return check.failures;
    };

    int failures = 0;
    {
        std::vector<float> scores(kGroups, 0.0f);
        for (std::int32_t g = 0; g < 40; ++g) { scores[g] = 1.0f; }
        failures += run(scores);
    }
    {
        std::vector<float> scores(kGroups, 1.0f);
        scores[0] = 2.0f;
        failures += run(scores);
    }
    {
        std::vector<float> scores(kGroups);
        for (std::int32_t g = 0; g < kGroups; ++g) {
            scores[g] = static_cast<float>(kGroups - g);
        }
        failures += run(scores);
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "cuda unavailable\n";
        return 0;
    }
    int failures = 0;
    failures += run_cos_sin();
    failures += run_copy_columns();
    failures += run_group_mean();
    failures += run_rope_apply();
    failures += run_scores();
    failures += run_topk();
    failures += run_group_mean_f32();
    failures += run_group_first();
    failures += run_norm_rope();
    failures += run_topk_masked();
    failures += run_topk_masked_ties();
    if (failures == 0) { std::cout << "OK indexer\n"; }
    return failures == 0 ? 0 : 1;
}