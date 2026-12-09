// The decode attention that reads the indexer's selection has two shapes: a narrow generic one and
// the 256-wide chunked one the model actually runs (one block per cell chunk and KV head, all
// query heads of the group served from one read). The narrow test cannot reach the second, so this
// covers it against a double-precision oracle: several KV heads, a query-head group larger than
// one, a selection spanning two cache pages plus the live chunk row.

#include "ninfer/ops/sparse_attention.h"

#include "ops/op_tester.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kWidth  = 256;
constexpr std::int32_t kHeads  = 8;
constexpr std::int32_t kKv     = 2;
constexpr std::int32_t kGroup  = kHeads / kKv;
constexpr std::int32_t kPages  = 3; // 130 rows span three pages
constexpr std::int32_t kCells  = 64; // cells per cache page
constexpr std::int32_t kRows   = 130; // not a whole number of chunks
constexpr std::int32_t kTokens = 4; // a verify round appends several columns at once
constexpr std::int32_t kPos    = kRows - 1; // the live row is the last selected cell

constexpr PointwiseCriterion wide_criterion() {
    return {/*absolute*/ 2.0e-2, /*relative*/ 1.0e-2};
}

std::vector<double> oracle(const std::vector<float>& q, const std::vector<float>& k_chunk,
                           const std::vector<float>& v_chunk,
                           const std::vector<float>& k_pages, const std::vector<float>& v_pages,
                           const std::vector<std::int32_t>& selection) {
    std::vector<double> out(static_cast<std::size_t>(kWidth) * kHeads * kTokens, 0.0);
    // A selected cell is either the live chunk row or a cached one; both are looked up the same way
    // the kernel does, by absolute position.
    const auto row_of = [&](std::int32_t index, std::int32_t kv, std::vector<double>& dst,
                            bool values) {
        const std::vector<float>& source = index == kPos ? (values ? v_chunk : k_chunk)
                                                         : (values ? v_pages : k_pages);
        const std::size_t base = index == kPos
                                     ? static_cast<std::size_t>(kWidth) *
                                           (kv + kKv * static_cast<std::size_t>(0))
                                     : static_cast<std::size_t>(kWidth) *
                                           (kCells * (kv + kKv * (index / kCells)) +
                                            (index % kCells));
        for (std::int32_t d = 0; d < kWidth; ++d) { dst[d] = static_cast<double>(source[base + d]); }
    };

    for (std::int32_t t = 0; t < kTokens; ++t) {
    const std::int32_t position = kPos + t;
    for (std::int32_t h = 0; h < kHeads; ++h) {
        const std::int32_t kv = h / kGroup;
        std::vector<double> scores(kRows, -INFINITY);
        double maximum = -INFINITY;
        std::vector<double> krow(kWidth, 0.0);
        for (std::int32_t r = 0; r < kRows; ++r) {
            const std::int32_t index =
                selection[static_cast<std::size_t>(r) + static_cast<std::size_t>(kRows) * t];
            if (index < 0 || index > position) { continue; }
            row_of(index, kv, krow, false);
            double dot = 0.0;
            for (std::int32_t d = 0; d < kWidth; ++d) {
                dot += static_cast<double>(
                           q[static_cast<std::size_t>(d) +
                             kWidth * (h + static_cast<std::int64_t>(kHeads) * t)]) *
                       krow[d];
            }
            scores[static_cast<std::size_t>(r)] = dot / std::sqrt(static_cast<double>(kWidth));
            maximum = std::max(maximum, scores[static_cast<std::size_t>(r)]);
        }
        if (maximum == -INFINITY) { continue; }
        std::vector<double> acc(kWidth, 0.0);
        std::vector<double> vrow(kWidth, 0.0);
        double total = 0.0;
        for (std::int32_t r = 0; r < kRows; ++r) {
            const double score = scores[static_cast<std::size_t>(r)];
            if (score == -INFINITY) { continue; }
            const double weight = std::exp(score - maximum);
            total += weight;
            row_of(selection[static_cast<std::size_t>(r) + static_cast<std::size_t>(kRows) * t],
                   kv, vrow, true);
            for (std::int32_t d = 0; d < kWidth; ++d) { acc[d] += weight * vrow[d]; }
        }
        for (std::int32_t d = 0; d < kWidth; ++d) {
            out[static_cast<std::size_t>(d) + kWidth * (h + static_cast<std::int64_t>(kHeads) * t)] =
                acc[d] / total;
        }
    }
    }
    return out;
}

int run_wide() {
    std::vector<float> q(static_cast<std::size_t>(kWidth) * kHeads * kTokens, 0.0F);
    std::vector<float> k_chunk(static_cast<std::size_t>(kWidth) * kKv * kTokens, 0.0F);
    std::vector<float> v_chunk(k_chunk.size(), 0.0F);
    std::vector<float> k_pages(static_cast<std::size_t>(kWidth) * kKv * kCells * kPages, 0.0F);
    std::vector<float> v_pages(k_pages.size(), 0.0F);
    fill_uniform(q, 0x7a01, -1.0F, 1.0F);
    fill_uniform(k_chunk, 0x7a02, -1.0F, 1.0F);
    fill_uniform(v_chunk, 0x7a03, -1.0F, 1.0F);
    fill_uniform(k_pages, 0x7a04, -1.0F, 1.0F);
    fill_uniform(v_pages, 0x7a05, -1.0F, 1.0F);
    round_to_bf16(q);
    round_to_bf16(k_chunk);
    round_to_bf16(v_chunk);

    std::vector<std::int32_t> selection(static_cast<std::size_t>(kRows) * kTokens, -1);
    // Column j sits at kPos + j and may only see cells up to its own position, which is what the
    // indexer emits for a verify round.
    for (std::int32_t t = 0; t < kTokens; ++t) {
        const std::int32_t limit = kPos + t;
        for (std::int32_t r = 0; r < kRows; ++r) {
            selection[static_cast<std::size_t>(r) + static_cast<std::size_t>(kRows) * t] =
                r <= limit ? r : -1;
        }
    }
    std::vector<std::int32_t> positions(kTokens);
    for (std::int32_t t = 0; t < kTokens; ++t) { positions[static_cast<std::size_t>(t)] = kPos + t; }
    const std::vector<std::int32_t> table{0, 1, 2};

    DeviceBuffer q_d      = to_device_bf16(q);
    DeviceBuffer k_d      = to_device_bf16(k_chunk);
    DeviceBuffer v_d      = to_device_bf16(v_chunk);
    DeviceBuffer sel_d    = to_device_i32(selection);
    DeviceBuffer pos_d    = to_device_i32(positions);
    DeviceBuffer table_d  = to_device_i32(table);
    DeviceBuffer out_d(static_cast<std::size_t>(kWidth) * kHeads * kTokens * sizeof(std::uint16_t));
    DeviceBuffer cache_k(k_pages.size() * sizeof(std::uint16_t));
    DeviceBuffer cache_v(k_pages.size() * sizeof(std::uint16_t));
    // The pages hold fp16 keys and values; round both the stored bits and the oracle's copy so the
    // comparison sees the same numbers.
    // Keys stay bf16 in the cache, values are fp16; round both copies so the oracle sees the
    // numbers the kernel actually reads.
    round_to_bf16(k_pages);
    std::vector<std::uint16_t> pages_k(k_pages.size()), pages_v(v_pages.size());
    for (std::size_t i = 0; i < k_pages.size(); ++i) {
        const __half hv = __float2half_rn(v_pages[i]);
        pages_k[i]      = f32_to_bf16(k_pages[i]);
        pages_v[i]      = __half_as_ushort(hv);
        v_pages[i]      = __half2float(hv);
    }
    cache_k.copy_from_host(pages_k.data(), cache_k.bytes);
    cache_v.copy_from_host(pages_v.data(), cache_v.bytes);
    out_d.fill(0);

    PagedKVBatchLayerView cache{};
    cache.k_pages      = Tensor(cache_k.p, DType::BF16, {kWidth, kKv, kCells, kPages});
    cache.v_pages      = Tensor(cache_v.p, DType::FP16, {kWidth, kKv, kCells, kPages});
    cache.block_tables = Tensor(table_d.p, DType::I32, {kPages});
    cache.head_dim     = kWidth;
    cache.num_kv_heads = kKv;
    cache.storage      = KvCacheStorage::BFloat16;
    DeviceBuffer rows_d = to_device_i32(std::vector<std::int32_t>{0});
    Tensor rows_t(rows_d.p, DType::I32, {1});

    Tensor q_t(q_d.p, DType::BF16, {kWidth, kHeads, kTokens});
    Tensor k_t(k_d.p, DType::BF16, {kWidth, kKv, kTokens});
    Tensor v_t(v_d.p, DType::BF16, {kWidth, kKv, kTokens});
    Tensor sel_t(sel_d.p, DType::I32, {kRows, kTokens});
    Tensor pos_t(pos_d.p, DType::I32, {kTokens});
    Tensor out_t(out_d.p, DType::BF16, {kWidth, kHeads, kTokens});
    WorkspaceArena workspace(64u << 20);

    ops::sparse_attention(q_t, k_t, v_t, sel_t, pos_t, {kWidth, kHeads, kKv},
                          1.0F / std::sqrt(static_cast<float>(kWidth)), cache, rows_t, workspace,
                          out_t, nullptr);
    cuda_synchronize();

    const std::vector<double> actual =
        from_device_bf16(out_d.p, static_cast<std::size_t>(kWidth) * kHeads * kTokens);
    const std::vector<double> expected =
        oracle(q, k_chunk, v_chunk, k_pages, v_pages, selection);
    return verify_pointwise("sparse_attention_wide", actual, expected, wide_criterion());
}

} // namespace

int main() {
    int failures = run_wide();
    if (failures == 0) { std::cout << "OK sparse_attention_wide\n"; }
    return failures == 0 ? 0 : 1;
}
