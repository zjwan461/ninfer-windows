// Both routes the sparse-attention op can take, on one quantized cache: the per-(column, head) dense
// kernel and the tiled chunked one. They decode the same bytes, so a difference here is the tiling
// and not the encoding.
//
// The tiled route grew from prefill to other column counts, and the only evidence it matched the old
// route was a text comparison that turned out to compare empty output - the model streams its answer
// over the thinking channel, so every captured file was a BOM and a newline. This test is the actual
// contract: every servable storage, at the column counts a decode round (1), a verify window (2, 4,
// 6) and a small prefill chunk (16) produce.

#include "ninfer/ops/sparse_attention.h"

#include "ops/launcher/sparse_attention.h"

#include "ops/op_tester.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kWidth = 256;
constexpr std::int32_t kHeads = 8;
constexpr std::int32_t kKv    = 2;
constexpr std::int32_t kCells = 64;
constexpr std::int32_t kPages = 3;
constexpr std::int32_t kRows  = 130; // cached rows, not a whole number of chunks
constexpr std::int32_t kPos   = kRows; // column t sits at kPos + t
constexpr std::int32_t kColumns[] = {1, 2, 4, 6, 16};
// Both routes size their split-K scratch the same way the wrapper does: one partial per
// (column, KV head, chunk, group slot) and 256 floats of accumulator per partial.
constexpr std::int32_t kTileColumns       = 32;
constexpr std::int32_t kChunkInt8Columns  = 4;
constexpr std::int32_t kPartialGroupSlots = 16;

std::int32_t kPartials(std::int32_t columns, std::int32_t chunks) {
    return static_cast<std::int32_t>(static_cast<std::size_t>(columns) * kKv * chunks *
                                     kPartialGroupSlots);
}

constexpr KvCacheStorage kStorages[] = {
    KvCacheStorage::Fp8E4M3Row256,
    KvCacheStorage::Int8Group64,
    KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
    KvCacheStorage::RotatedInt4KeyInt4ValueGroup64,
    KvCacheStorage::RK4V4E8,
    KvCacheStorage::RK2V4E8,
};

const char* storage_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return "rk8v4";
    case KvCacheStorage::RotatedInt4KeyInt4ValueGroup64: return "rk4v4";
    case KvCacheStorage::RK4V4E8: return "rk4v4-e8";
    case KvCacheStorage::RK2V4E8: return "rk2v4-e8";
    default: return "?";
    }
}

// A small deterministic generator for code bytes and scales; the op only reads them.
std::uint32_t next(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

struct Case {
    std::vector<double> out;
    bool ran = false;
    std::string error;
};

Case run_route(KvCacheStorage storage, std::int32_t tokens, bool tiled, bool include_chunk) {
    const PagedKVStorageLayout layout = paged_kv_storage_layout(storage, kWidth);
    const std::size_t rows = static_cast<std::size_t>(kCells) * kKv * kPages;
    const std::size_t k_code_bytes =
        static_cast<std::size_t>(layout.key.data_leading_extent) * rows *
        dtype_size(layout.key.data_dtype);
    const std::size_t v_code_bytes =
        static_cast<std::size_t>(layout.value.data_leading_extent) * rows *
        dtype_size(layout.value.data_dtype);
    const std::size_t k_scale_entries =
        static_cast<std::size_t>(layout.key.scale_leading_extent) * rows;
    const std::size_t v_scale_entries =
        static_cast<std::size_t>(layout.value.scale_leading_extent) * rows;

    // Codes span their storage's real range and the scale brings the decoded row back to O(1), which
    // is what a real cache holds: rows of ~1e-3 would make every output ~0 and hide any difference.
    // Whether the bytes are "really" rotated does not matter - both routes decode the same bytes
    // with the same transform, which is what this compares.
    const bool is_fp8 = layout.key.data_dtype == DType::FP8_E4M3FN;
    const auto code_byte = [&](std::uint32_t& state) {
        const std::uint8_t raw = static_cast<std::uint8_t>(next(state) >> 24);
        // E4M3's 0x7F/0xFF are NaN; keep fp8 finite and in the 0.5..1.9 band.
        return is_fp8 ? static_cast<std::uint8_t>(0x30 + (raw % 16)) : raw;
    };
    const float code_scale = is_fp8 ? 1.0F
                           : (storage == KvCacheStorage::Int8Group64 ||
                              storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64)
                                 ? 1.0F / 127.0F
                           : (storage == KvCacheStorage::RK2V4E8) ? 1.0F / 24.0F
                                                                 : 1.0F / 7.0F;
    std::uint32_t state = 0x9a01u;
    std::vector<std::uint8_t> k_codes(k_code_bytes);
    std::vector<std::uint8_t> v_codes(v_code_bytes);
    for (auto& byte : k_codes) { byte = code_byte(state); }
    for (auto& byte : v_codes) { byte = code_byte(state); }
    std::vector<std::uint16_t> k_scales(k_scale_entries);
    std::vector<std::uint16_t> v_scales(v_scale_entries);
    for (std::size_t i = 0; i < k_scales.size(); ++i) {
        const __half half = __float2half_rn(code_scale * (0.9F + 0.2F * static_cast<float>(i % 5) / 4.0F));
        k_scales[i]       = *reinterpret_cast<const std::uint16_t*>(&half);
    }
    for (std::size_t i = 0; i < v_scales.size(); ++i) {
        const __half half = __float2half_rn(code_scale * (0.9F + 0.2F * static_cast<float>((i * 7) % 5) / 4.0F));
        v_scales[i]       = *reinterpret_cast<const std::uint16_t*>(&half);
    }

    std::vector<float> q(static_cast<std::size_t>(kWidth) * kHeads * tokens);
    std::vector<float> new_k(static_cast<std::size_t>(kWidth) * kKv * tokens);
    std::vector<float> new_v(new_k.size());
    fill_uniform(q, 0x9b01u, -1.0F, 1.0F);
    fill_uniform(new_k, 0x9b02u, -1.0F, 1.0F);
    fill_uniform(new_v, 0x9b03u, -1.0F, 1.0F);
    round_to_bf16(q);
    round_to_bf16(new_k);
    round_to_bf16(new_v);

    // Two shapes of selection. The plain one never leaves the cache, so both routes must read the
    // same codes. The in-chunk one ends with the round's own rows, which only the fp8 and int8 dense
    // kernels also read from the cache (the rotated ones take those rows from new_k/new_v by design,
    // which is a codec difference rather than a tiling one and is covered by the model-level check).
    std::vector<std::int32_t> selection(static_cast<std::size_t>(kRows) * tokens, -1);
    const std::int32_t cached = include_chunk ? kRows - tokens : kRows;
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t r = 0; r < kRows; ++r) {
            const std::int32_t index =
                r < cached ? r : kPos + (r - cached);
            selection[static_cast<std::size_t>(r) + static_cast<std::size_t>(kRows) * t] = index;
        }
    }
    std::vector<std::int32_t> positions(tokens);
    for (std::int32_t t = 0; t < tokens; ++t) { positions[t] = kPos + t; }
    std::vector<std::int32_t> table(kPages);
    for (std::int32_t p = 0; p < kPages; ++p) { table[p] = p; }
    const std::int32_t zero = 0;

    const DeviceBuffer q_d      = to_device_bf16(q);
    const DeviceBuffer k_d      = to_device_bf16(new_k);
    const DeviceBuffer v_d      = to_device_bf16(new_v);
    const DeviceBuffer k_code_d = to_device(k_codes);
    const DeviceBuffer v_code_d = to_device(v_codes);
    const DeviceBuffer k_scl_d  = to_device(k_scales);
    const DeviceBuffer v_scl_d  = to_device(v_scales);
    const DeviceBuffer sel_d    = to_device_i32(selection);
    const DeviceBuffer pos_d    = to_device_i32(positions);
    const DeviceBuffer table_d  = to_device_i32(table);
    const DeviceBuffer rows_d   = to_device_i32(std::vector<int>{zero});
    DeviceBuffer out_d(static_cast<std::size_t>(kWidth) * kHeads * tokens * 2);

    // (extent, cells, kv_heads, pages) is the layout the plane offsets assume.
    PagedKVBatchLayerView cache{};
    cache.k_pages = Tensor(k_code_d.p, layout.key.data_dtype,
                           {layout.key.data_leading_extent, kCells, kKv, kPages});
    cache.v_pages = Tensor(v_code_d.p, layout.value.data_dtype,
                           {layout.value.data_leading_extent, kCells, kKv, kPages});
    cache.k_scale_pages = Tensor(k_scl_d.p, layout.key.scale_dtype,
                                 {layout.key.scale_leading_extent, kCells, kKv, kPages});
    cache.v_scale_pages = Tensor(v_scl_d.p, layout.value.scale_dtype,
                                 {layout.value.scale_leading_extent, kCells, kKv, kPages});
    cache.block_tables = Tensor(table_d.p, DType::I32, {kPages});
    cache.head_dim     = kWidth;
    cache.num_kv_heads = kKv;
    cache.storage      = storage;

    Tensor q_t(q_d.p, DType::BF16, {kWidth, kHeads, tokens});
    Tensor k_t(k_d.p, DType::BF16, {kWidth, kKv, tokens});
    Tensor v_t(v_d.p, DType::BF16, {kWidth, kKv, tokens});
    Tensor sel_t(sel_d.p, DType::I32, {kRows, tokens});
    Tensor pos_t(pos_d.p, DType::I32, {tokens});
    Tensor out_t(out_d.p, DType::BF16, {kWidth, kHeads, tokens});
    Tensor rows_t(rows_d.p, DType::I32, {1});

    if (tiled) {
        _putenv_s("NINFER_SPARSE_TILED_ALL", "1");
        _putenv_s("NINFER_SPARSE_PREFILL_DENSE", "");
    } else {
        _putenv_s("NINFER_SPARSE_TILED_ALL", "");
        _putenv_s("NINFER_SPARSE_PREFILL_DENSE", "1");
    }

    WorkspaceArena workspace(std::size_t{64} << 20);
    Case result;
    const float scale = 1.0F / std::sqrt(static_cast<float>(kWidth));
    try {
        if (!tiled) {
            // Reference route: the original dense kernel, one block per (column, head) walking every
            // selected row. The wrapper no longer reaches it for these storages, so the comparison
            // calls the launcher directly instead of flipping a switch the product does not have.
            detail::sparse_attention_launch(q_t, k_t, v_t, sel_t, pos_t, cache, rows_t, kWidth,
                                            kHeads, kKv, tokens, scale, out_t, nullptr);
        } else if (include_chunk && storage == KvCacheStorage::Int8Group64 && tokens <= kChunkInt8Columns) {
            // Production keeps this shape on the int8 chunk route; it reads the round's own rows from
            // the cache, exactly like the tiled one, so the in-chunk comparison is comparable.
            const std::int32_t chunks = (kRows + kCells - 1) / kCells;
            Tensor part_m   = workspace.alloc(DType::FP32, {kPartials(tokens, chunks)});
            Tensor part_l   = workspace.alloc(DType::FP32, {kPartials(tokens, chunks)});
            Tensor part_acc = workspace.alloc(DType::FP32, {kPartials(tokens, chunks) * 256});
            detail::sparse_attention_chunk_int8_launch(q_t, cache, sel_t, pos_t, rows_t, tokens,
                                                       kHeads, kKv, chunks, scale, part_m, part_l,
                                                       part_acc, out_t, nullptr);
        } else {
            // Production tiled route: 32-column tiles, split-K partials in the round workspace.
            const std::int32_t chunks = (kRows + kCells - 1) / kCells;
            const std::int32_t tile   = std::min(tokens, kTileColumns);
            Tensor part_m   = workspace.alloc(DType::FP32, {kPartials(tile, chunks)});
            Tensor part_l   = workspace.alloc(DType::FP32, {kPartials(tile, chunks)});
            Tensor part_acc = workspace.alloc(DType::FP32, {kPartials(tile, chunks) * 256});
            for (std::int32_t first = 0; first < tokens; first += tile) {
                const std::int32_t count = std::min(tile, tokens - first);
                Tensor q_slice   = q_t.slice(2, first, count);
                Tensor sel_slice = sel_t.slice(1, first, count);
                Tensor pos_slice = pos_t.slice(0, first, count);
                Tensor out_slice = out_t.slice(2, first, count);
                detail::sparse_attention_chunk_quant_launch(q_slice, sel_slice, pos_slice, cache,
                                                            rows_t, count, kHeads, kKv, chunks,
                                                            scale, part_m, part_l, part_acc,
                                                            out_slice, nullptr);
            }
        }
        cuda_synchronize();
        result.out = from_device_bf16(out_d, static_cast<std::size_t>(kWidth) * kHeads * tokens);
        result.ran = true;
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    return result;
}

int run_ab() {
    int failures = 0;
    for (const KvCacheStorage storage : kStorages) {
        const PagedKVStorageLayout layout = paged_kv_storage_layout(storage, kWidth);
        if (layout.key.scale_leading_extent == 0) {
            std::cout << "  SKIP " << storage_name(storage) << ": no layout\n";
            continue;
        }
        for (const std::int32_t tokens : kColumns) {
            const Case dense = run_route(storage, tokens, false, false);
            const Case tiled = run_route(storage, tokens, true, false);
            if (!dense.ran || !tiled.ran) {
                ++failures;
                std::cout << "  FAIL " << storage_name(storage) << " columns=" << tokens
                          << " did not run (dense='" << dense.error << "' tiled='" << tiled.error
                          << "')\n";
                continue;
            }
            double max_abs = 0.0;
            double max_rel = 0.0;
            for (std::size_t i = 0; i < dense.out.size(); ++i) {
                const double a    = dense.out[i];
                const double b    = tiled.out[i];
                const double diff = std::abs(a - b);
                max_abs           = std::max(max_abs, diff);
                if (std::abs(b) > 1.0e-3) { max_rel = std::max(max_rel, diff / std::abs(b)); }
            }
            // bf16 output; the two routes reduce the same quantized rows in different orders. The
            // integer codecs reproduce exactly, while fp8's three mantissa bits put one quantum at
            // 2^-3 of the value, so its bound is the codec's own resolution rather than the
            // reassociation noise.
            const double rel_limit =
                storage == KvCacheStorage::Fp8E4M3Row256 ? 7.0e-2 : 5.0e-2;
            const double abs_limit =
                storage == KvCacheStorage::Fp8E4M3Row256 ? 1.0e-1 : 5.0e-2;
            const bool ok = max_abs <= abs_limit && max_rel <= rel_limit;
            if (!ok) { ++failures; }
            double max_out = 0.0;
            for (const double v : tiled.out) { max_out = std::max(max_out, std::abs(v)); }
            std::cout << "  " << (ok ? "ok  " : "FAIL") << " " << storage_name(storage)
                      << " columns=" << tokens << " max_abs=" << max_abs << " max_rel=" << max_rel
                      << " max_out=" << max_out << "\n";
        }
    }
    return failures;
}

int run_in_chunk() {
    int failures = 0;
    // int8 only: its dense split kernel takes the chunk's own rows from the cache, exactly like the
    // tiled path, so the two are comparing the same bytes. The fp8 split kernel takes them from the
    // raw bf16 new_k/new_v instead, which makes that comparison a codec difference (up to half the
    // value at e4m3's resolution) rather than a tiling one; the model-level check covers it.
    for (const KvCacheStorage storage : {KvCacheStorage::Int8Group64}) {
        for (const std::int32_t tokens : kColumns) {
            const Case dense = run_route(storage, tokens, false, true);
            const Case tiled = run_route(storage, tokens, true, true);
            if (!dense.ran || !tiled.ran) {
                ++failures;
                std::cout << "  FAIL " << storage_name(storage) << " in-chunk columns=" << tokens
                          << " did not run\n";
                continue;
            }
            double max_abs = 0.0;
            double max_rel = 0.0;
            for (std::size_t i = 0; i < dense.out.size(); ++i) {
                const double a    = dense.out[i];
                const double b    = tiled.out[i];
                const double diff = std::abs(a - b);
                max_abs           = std::max(max_abs, diff);
                if (std::abs(b) > 1.0e-3) { max_rel = std::max(max_rel, diff / std::abs(b)); }
            }
            const double rel_limit = storage == KvCacheStorage::Fp8E4M3Row256 ? 7.0e-2 : 5.0e-2;
            const double abs_limit = storage == KvCacheStorage::Fp8E4M3Row256 ? 1.0e-1 : 5.0e-2;
            const bool ok = max_abs <= abs_limit && max_rel <= rel_limit;
            if (!ok) { ++failures; }
            std::cout << "  " << (ok ? "ok  " : "FAIL") << " " << storage_name(storage)
                      << " in-chunk columns=" << tokens << " max_abs=" << max_abs
                      << " max_rel=" << max_rel << "\n";
        }
    }
    return failures;
}

} // namespace

int main() {
    const int failures = run_ab() + run_in_chunk();
    if (failures == 0) { std::cout << "OK sparse_attention_quant_ab\n"; }
    return failures == 0 ? 0 : 1;
}
