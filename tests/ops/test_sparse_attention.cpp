#include "ninfer/ops/sparse_attention.h"

#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr PointwiseCriterion bf16_criterion() {
    return {/*absolute*/ 0.02, /*relative*/ 8.0e-3};
}

constexpr PointwiseCriterion fp16_criterion() {
    return {/*absolute*/ 8.0e-3, /*relative*/ 4.0e-3};
}

constexpr std::int32_t kWidth  = 8;
constexpr std::int32_t kHeads  = 2;
constexpr std::int32_t kKv     = 1;
constexpr std::int32_t kTokens = 4;
constexpr std::int32_t kRows   = 3;
constexpr std::int32_t kPages  = 1;

std::vector<double> oracle(const std::vector<float>& q, const std::vector<float>& k,
                           const std::vector<float>& v, const std::vector<int>& selection,
                           float scale) {
    std::vector<double> out(static_cast<std::size_t>(kWidth) * kHeads * kTokens, 0.0);
    for (std::int32_t t = 0; t < kTokens; ++t) {
        for (std::int32_t h = 0; h < kHeads; ++h) {
            std::vector<double> scores(kRows, -INFINITY);
            double maximum = -INFINITY;
            for (std::int32_t r = 0; r < kRows; ++r) {
                const int index = selection[static_cast<std::size_t>(r) + kRows * t];
                if (index < 0 || index > t) continue;
                double dot = 0.0;
                for (std::int32_t d = 0; d < kWidth; ++d) {
                    dot += static_cast<double>(
                               q[static_cast<std::size_t>(d) + kWidth * (h + kHeads * t)]) *
                           static_cast<double>(
                               k[static_cast<std::size_t>(d) + kWidth * index]);
                }
                scores[r] = dot * scale;
                maximum   = std::max(maximum, scores[r]);
            }
            if (maximum == -INFINITY) continue;
            double total = 0.0;
            std::vector<double> acc(kWidth, 0.0);
            for (std::int32_t r = 0; r < kRows; ++r) {
                if (scores[r] == -INFINITY) continue;
                const double weight = std::exp(scores[r] - maximum);
                total += weight;
                const int index = selection[static_cast<std::size_t>(r) + kRows * t];
                for (std::int32_t d = 0; d < kWidth; ++d) {
                    acc[d] += weight * static_cast<double>(
                                          v[static_cast<std::size_t>(d) + kWidth * index]);
                }
            }
            for (std::int32_t d = 0; d < kWidth; ++d) {
                out[static_cast<std::size_t>(d) + kWidth * (h + kHeads * t)] = acc[d] / total;
            }
        }
    }
    return out;
}

int run_sparse_attention() {
    std::vector<float> q(static_cast<std::size_t>(kWidth) * kHeads * kTokens);
    std::vector<float> k(static_cast<std::size_t>(kWidth) * kKv * kTokens);
    std::vector<float> v(k.size());
    fill_uniform(q, 0x51a1, -1.0F, 1.0F);
    fill_uniform(k, 0x51a2, -1.0F, 1.0F);
    fill_uniform(v, 0x51a3, -1.0F, 1.0F);
    round_to_bf16(q);
    round_to_bf16(k);
    round_to_bf16(v);

    std::vector<int> selection(static_cast<std::size_t>(kRows) * kTokens);
    for (std::int32_t t = 0; t < kTokens; ++t) {
        selection[0 + kRows * t] = t;
        selection[1 + kRows * t] = t > 0 ? t - 1 : -1;
        selection[2 + kRows * t] = -1;
    }
    std::vector<int> positions{0, 1, 2, 3};
    std::vector<int> table{0};

    DeviceBuffer q_d      = to_device_bf16(q);
    DeviceBuffer k_d      = to_device_bf16(k);
    DeviceBuffer v_d      = to_device_bf16(v);
    DeviceBuffer sel_d    = to_device_i32(selection);
    DeviceBuffer pos_d    = to_device_i32(positions);
    DeviceBuffer table_d  = to_device_i32(table);
    DeviceBuffer out_d(static_cast<std::size_t>(kWidth) * kHeads * kTokens * sizeof(std::uint16_t));
    DeviceBuffer cache_k(static_cast<std::size_t>(kWidth) * kKv * 64 * kPages * sizeof(std::uint16_t));
    DeviceBuffer cache_v(cache_k.bytes);
    cache_k.fill(0);
    cache_v.fill(0);

    PagedKVBatchLayerView cache{};
    cache.k_pages     = Tensor(cache_k.p, DType::BF16, {kWidth, kKv, 64, kPages});
    cache.v_pages     = Tensor(cache_v.p, DType::FP16, {kWidth, kKv, 64, kPages});
    cache.block_tables = Tensor(table_d.p, DType::I32, {1});
    cache.head_dim    = kWidth;
    cache.num_kv_heads = kKv;
    cache.storage     = KvCacheStorage::BFloat16;
    DeviceBuffer rows_d = to_device_i32(std::vector<std::int32_t>{0});
    Tensor rows_t(rows_d.p, DType::I32, {1});

    Tensor q_t(q_d.p, DType::BF16, {kWidth, kHeads, kTokens});
    Tensor k_t(k_d.p, DType::BF16, {kWidth, kKv, kTokens});
    Tensor v_t(v_d.p, DType::BF16, {kWidth, kKv, kTokens});
    Tensor sel_t(sel_d.p, DType::I32, {kRows, kTokens});
    Tensor pos_t(pos_d.p, DType::I32, {kTokens});
    Tensor out_t(out_d.p, DType::BF16, {kWidth, kHeads, kTokens});
    WorkspaceArena workspace(1);

    ops::sparse_attention(q_t, k_t, v_t, sel_t, pos_t, {kWidth, kHeads, kKv}, 1.0F / std::sqrt(8.0F),
                          cache, rows_t, workspace, out_t, nullptr);
    cuda_synchronize();

    const std::vector<double> actual = from_device_bf16(out_d, static_cast<std::size_t>(kWidth) * kHeads * kTokens);
    const std::vector<double> expected = oracle(q, k, v, selection, 1.0F / std::sqrt(8.0F));
    int failures = 0;
    failures += verify_pointwise("sparse_attention", actual, expected, bf16_criterion());

    const std::vector<double> cached_k = from_device_bf16(cache_k.p, static_cast<std::size_t>(kWidth) * kTokens);
    const std::vector<double> cached_v = from_device_fp16(cache_v.p, static_cast<std::size_t>(kWidth) * kTokens);
    const std::vector<double> k_ref(k.begin(), k.end());
    const std::vector<double> v_ref(v.begin(), v.end());
    failures += verify_pointwise("cache_k", cached_k, k_ref, bf16_criterion());
    failures += verify_pointwise("cache_v", cached_v, v_ref, fp16_criterion());
    return failures;
}

// The registered 35B-A3B Qwen4 geometry (head_dim 256, 16 query heads, 2 kv heads) with a
// caller-owned split-K scratch, which is the documented way to run this op repeatedly. One column
// must produce the same numbers alone and as the first lane of a two-column call, because a decode
// round's column count is its lane count and the engine-level batch divergence is exactly a request
// whose continuation depends on who else was in the round.
std::vector<std::uint16_t> u16_from_device(const void* device, std::size_t count) {
    std::vector<std::uint16_t> host(count);
    if (count != 0) {
        cudaMemcpy(host.data(), device, count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);
    }
    return host;
}
int run_batch_invariance() {
    constexpr std::int32_t kHeadDim   = 256;
    constexpr std::int32_t kQueryHeads = 16;
    constexpr std::int32_t kKvHeads    = 2;
    constexpr std::int32_t kSlots      = 64;
    constexpr std::int32_t kSelectionRows = 64;
    const float scale                 = 1.0F / std::sqrt(static_cast<float>(kHeadDim));

    std::vector<float> q_column(static_cast<std::size_t>(kHeadDim) * kQueryHeads);
    std::vector<float> kv_column(static_cast<std::size_t>(kHeadDim) * kKvHeads);
    fill_uniform(q_column, 0x51c1, -1.0F, 1.0F);
    fill_uniform(kv_column, 0x51c2, -1.0F, 1.0F);
    round_to_bf16(q_column);
    round_to_bf16(kv_column);

    std::vector<std::uint16_t> solo_out;
    std::vector<std::uint16_t> batch_out;
    for (const bool batched : {false, true}) {
        const std::int32_t tokens = batched ? 2 : 1;
        std::vector<float> q(static_cast<std::size_t>(kHeadDim) * kQueryHeads * tokens, 0.0F);
        std::vector<float> k(static_cast<std::size_t>(kHeadDim) * kKvHeads * tokens, 0.0F);
        std::vector<float> v(k.size(), 0.0F);
        for (std::int32_t column = 0; column < tokens; ++column) {
            std::copy(q_column.begin(), q_column.end(),
                      q.begin() + static_cast<std::size_t>(kHeadDim) * kQueryHeads * column);
            std::copy(kv_column.begin(), kv_column.end(),
                      k.begin() + static_cast<std::size_t>(kHeadDim) * kKvHeads * column);
            std::copy(kv_column.begin(), kv_column.end(),
                      v.begin() + static_cast<std::size_t>(kHeadDim) * kKvHeads * column);
        }
        // Every column attends to the position it owns, so both lanes do real work.
        std::vector<int> selection(static_cast<std::size_t>(kSelectionRows) * tokens, -1);
        for (std::int32_t column = 0; column < tokens; ++column) {
            selection[kSelectionRows * column] = column;
        }
        std::vector<int> positions(tokens);
        for (std::int32_t column = 0; column < tokens; ++column) { positions[column] = column; }
        std::vector<int> table{0};
        std::vector<int> rows(tokens, 0);

        DeviceBuffer q_d     = to_device_bf16(q);
        DeviceBuffer k_d     = to_device_bf16(k);
        DeviceBuffer v_d     = to_device_bf16(v);
        DeviceBuffer sel_d   = to_device_i32(selection);
        DeviceBuffer pos_d   = to_device_i32(positions);
        DeviceBuffer table_d = to_device_i32(table);
        DeviceBuffer rows_d  = to_device_i32(rows);
        DeviceBuffer out_d(static_cast<std::size_t>(kHeadDim) * kQueryHeads * tokens *
                           sizeof(std::uint16_t));
        out_d.fill(0xff);
        DeviceBuffer cache_k(static_cast<std::size_t>(kHeadDim) * kKvHeads * kSlots *
                             sizeof(std::uint16_t));
        DeviceBuffer cache_v(cache_k.bytes);
        cache_k.fill(0);
        cache_v.fill(0);
        DeviceBuffer partials(
            ops::sparse_attention_scratch_bytes(kSelectionRows, tokens, kKvHeads, kHeadDim));
        partials.fill(0);

        PagedKVBatchLayerView cache{};
        cache.k_pages      = Tensor(cache_k.p, DType::BF16, {kHeadDim, kKvHeads, kSlots, 1});
        cache.v_pages      = Tensor(cache_v.p, DType::FP16, {kHeadDim, kKvHeads, kSlots, 1});
        cache.block_tables = Tensor(table_d.p, DType::I32, {1});
        cache.head_dim     = kHeadDim;
        cache.num_kv_heads = kKvHeads;
        cache.storage      = KvCacheStorage::BFloat16;

        Tensor q_t(q_d.p, DType::BF16, {kHeadDim, kQueryHeads, tokens});
        Tensor k_t(k_d.p, DType::BF16, {kHeadDim, kKvHeads, tokens});
        Tensor v_t(v_d.p, DType::BF16, {kHeadDim, kKvHeads, tokens});
        Tensor sel_t(sel_d.p, DType::I32, {kSelectionRows, tokens});
        Tensor pos_t(pos_d.p, DType::I32, {tokens});
        Tensor rows_t(rows_d.p, DType::I32, {tokens});
        Tensor out_t(out_d.p, DType::BF16, {kHeadDim, kQueryHeads, tokens});
        WorkspaceArena workspace(1024);
        const ops::SparseAttentionScratch scratch{static_cast<float*>(partials.p), partials.bytes};
        ops::sparse_attention(q_t, k_t, v_t, sel_t, pos_t, {kHeadDim, kQueryHeads, kKvHeads}, scale,
                              cache, rows_t, workspace, out_t, nullptr, &scratch);
        cuda_synchronize();

        const std::vector<std::uint16_t> bits = u16_from_device(
            out_d.p, static_cast<std::size_t>(kHeadDim) * kQueryHeads * tokens);
        std::vector<std::uint16_t> first_column(
            bits.begin(), bits.begin() + static_cast<std::ptrdiff_t>(kHeadDim * kQueryHeads));
        if (batched) {
            batch_out = std::move(first_column);
        } else {
            solo_out = std::move(first_column);
        }
    }

    int failures = 0;
    std::optional<std::size_t> first_diff;
    for (std::size_t i = 0; i < solo_out.size(); ++i) {
        if (solo_out[i] != batch_out[i]) {
            first_diff = i;
            break;
        }
    }
    if (first_diff) {
        std::cerr << "sparse_attention batch invariance: the first column differs from the "
                     "single-column run at "
                  << *first_diff << " (" << solo_out[*first_diff] << " vs "
                  << batch_out[*first_diff] << ")\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "skip: no cuda device\n";
        return 0;
    }
    int failures = run_sparse_attention();
    failures += run_batch_invariance();
    std::cout << (failures == 0 ? "OK sparse_attention\n" : "FAIL sparse_attention\n");
    return failures == 0 ? 0 : 1;
}
