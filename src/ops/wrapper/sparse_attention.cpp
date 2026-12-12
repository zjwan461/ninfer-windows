#include "ninfer/ops/sparse_attention.h"

#include "ops/launcher/sparse_attention.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require_bf16(const Tensor& tensor, const char* label) {
    if (tensor.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(label) + " must be bf16");
    }
}

void require_sparse_storage(const PagedKVBatchLayerView& cache, const char* op) {
    switch (cache.storage) {
    case KvCacheStorage::BFloat16:
        if (cache.k_pages.dtype != DType::BF16 || cache.v_pages.dtype != DType::FP16) {
            throw std::invalid_argument(std::string(op) +
                                        ": bf16 storage needs bf16 keys and fp16 values");
        }
        return;
    case KvCacheStorage::Fp8E4M3Row256:
        if ((cache.k_pages.dtype != DType::FP8_E4M3FN && cache.k_pages.dtype != DType::U8) ||
            (cache.v_pages.dtype != DType::FP8_E4M3FN && cache.v_pages.dtype != DType::U8) ||
            cache.k_scale_pages.dtype != DType::FP16 ||
            cache.v_scale_pages.dtype != DType::FP16) {
            throw std::invalid_argument(std::string(op) +
                                        ": fp8 storage needs e4m3 codes and fp16 scales");
        }
        return;
    case KvCacheStorage::Int8Group64:
        if (cache.k_pages.dtype != DType::I8 || cache.v_pages.dtype != DType::I8 ||
            cache.k_scale_pages.dtype != DType::FP16 ||
            cache.v_scale_pages.dtype != DType::FP16) {
            throw std::invalid_argument(std::string(op) +
                                        ": int8 storage needs i8 codes and fp16 scales");
        }
        return;
    case KvCacheStorage::Nvfp4Group16:
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8 ||
            cache.k_scale_pages.dtype != DType::U8 || cache.v_scale_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) +
                                        ": nvfp4 storage needs packed e2m1 codes and e4m3 scales");
        }
        return;
    case KvCacheStorage::Fp8KeyNvfp4Value:
        if ((cache.k_pages.dtype != DType::FP8_E4M3FN && cache.k_pages.dtype != DType::U8) ||
            cache.k_scale_pages.dtype != DType::FP16 || cache.v_pages.dtype != DType::U8 ||
            cache.v_scale_pages.dtype != DType::U8) {
            throw std::invalid_argument(
                std::string(op) + ": k8v4 storage needs fp8 keys and packed nvfp4 values");
        }
        return;
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        if (cache.k_pages.dtype != DType::I8 || cache.v_pages.dtype != DType::U8 ||
            cache.k_scale_pages.dtype != DType::FP16 ||
            cache.v_scale_pages.dtype != DType::FP16) {
            throw std::invalid_argument(
                std::string(op) + ": rk8v4 storage needs i8 keys, packed i4 values and fp16 scales");
        }
        return;
    case KvCacheStorage::RotatedInt4KeyInt4ValueGroup64:
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8 ||
            cache.k_scale_pages.dtype != DType::FP16 ||
            cache.v_scale_pages.dtype != DType::FP16) {
            throw std::invalid_argument(
                std::string(op) + ": rk4v4 storage needs packed i4 keys/values and fp16 scales");
        }
        return;
    case KvCacheStorage::RK4V4E8:
        // The E8 lattice shapes the encoder only: the stored codes are the same packed i4 pairs.
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8 ||
            cache.k_scale_pages.dtype != DType::FP16 ||
            cache.v_scale_pages.dtype != DType::FP16) {
            throw std::invalid_argument(
                std::string(op) + ": rk4v4-e8 storage needs packed i4 keys/values and fp16 scales");
        }
        return;
    case KvCacheStorage::RK2V4E8:
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8 ||
            cache.k_scale_pages.dtype != DType::FP16 ||
            cache.v_scale_pages.dtype != DType::FP16) {
            throw std::invalid_argument(
                std::string(op) + ": rk2v4-e8 storage needs 2-bit E8-root keys, packed i4 values "
                                  "and fp16 scales");
        }
        return;
    default:
        throw std::invalid_argument(std::string(op) +
                                    ": only bf16, fp8, int8, nvfp4, k8v4, rk8v4, rk4v4, "
                                    "rk4v4-e8 and rk2v4-e8 KV storage are supported");
    }
}

} // namespace

void kv_cache_append(const Tensor& new_k, const Tensor& new_v, const Tensor& positions,
                     const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                     cudaStream_t stream) {
    require_bf16(new_k, "kv_cache_append new_k");
    require_bf16(new_v, "kv_cache_append new_v");
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument("kv_cache_append positions must be i32");
    }
    if (cache.storage != KvCacheStorage::BFloat16 &&
        (cache.k_scale_pages.data == nullptr || cache.v_scale_pages.data == nullptr)) {
        throw std::invalid_argument("kv_cache_append: quantized cache scales are not bound");
    }
    require_sparse_storage(cache, "kv_cache_append");
    const std::int32_t width    = new_k.ne[0];
    const std::int32_t kv_heads = new_k.ne[1];
    const std::int32_t tokens   = new_k.ne[2];
    if (tokens <= 0 || positions.ne[0] != tokens) {
        throw std::invalid_argument("kv_cache_append: positions length does not match the chunk");
    }
    if (new_v.ne[0] != width || new_v.ne[1] != kv_heads || new_v.ne[2] != tokens) {
        throw std::invalid_argument("kv_cache_append: K/V chunk shape mismatch");
    }
    if (cache.head_dim != width || cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument("kv_cache_append: cache geometry does not match the chunk");
    }
    if (cache.k_pages.data == nullptr || cache.v_pages.data == nullptr ||
        cache.block_tables.data == nullptr || table_rows.data == nullptr) {
        throw std::invalid_argument("kv_cache_append: cache is not bound");
    }
    if (table_rows.dtype != DType::I32) {
        throw std::invalid_argument("kv_cache_append: table rows must be i32");
    }
    detail::kv_cache_append_launch(new_k, new_v, positions, cache, table_rows, width, kv_heads,
                                   tokens, stream);
}

std::size_t sparse_attention_scratch_bytes(std::int32_t rows, std::int32_t tokens,
                                           std::int32_t kv_heads, std::int32_t head_dim) {
    constexpr std::int32_t kCells    = 64;
    constexpr std::int32_t kMaxGroup = 16;
    if (rows <= 0 || tokens <= 0 || kv_heads <= 0) { return 0; }
    const std::int32_t chunks = (rows + kCells - 1) / kCells;
    const std::size_t slots = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(kv_heads) *
                              static_cast<std::size_t>(chunks) *
                              static_cast<std::size_t>(kMaxGroup);
    const std::size_t head = static_cast<std::size_t>(head_dim) > 0
                                 ? static_cast<std::size_t>(head_dim)
                                 : 256U;
    // m, l, then acc (slots * head_dim), all FP32.
    return (slots * 2U + slots * head) * sizeof(float);
}

void sparse_attention(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                      const Tensor& selection, const Tensor& positions,
                      AttentionHeadGeometry geometry, float scale,
                      const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                      WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                      const SparseAttentionScratch* scratch) {
    require_bf16(q, "sparse_attention q");
    require_bf16(new_k, "sparse_attention new_k");
    require_bf16(new_v, "sparse_attention new_v");
    require_bf16(out, "sparse_attention out");
    if (selection.dtype != DType::I32 || positions.dtype != DType::I32) {
        throw std::invalid_argument("sparse_attention: selection and positions must be i32");
    }
    const std::int32_t width  = q.ne[0];
    const std::int32_t heads  = q.ne[1];
    const std::int32_t tokens = q.ne[2];
    if (width <= 0 || width > 256 || heads <= 0 || tokens <= 0) {
        throw std::invalid_argument("sparse_attention: unsupported head geometry");
    }
    if (geometry.head_dim != width || geometry.query_heads != heads) {
        throw std::invalid_argument("sparse_attention: geometry does not match q");
    }
    if (heads % geometry.kv_heads != 0) {
        throw std::invalid_argument("sparse_attention: kv heads must divide query heads");
    }
    if (new_k.ne[0] != width || new_k.ne[1] != geometry.kv_heads || new_k.ne[2] != tokens ||
        new_v.ne[0] != width || new_v.ne[1] != geometry.kv_heads || new_v.ne[2] != tokens) {
        throw std::invalid_argument("sparse_attention: K/V chunk shape mismatch");
    }
    if (out.ne[0] != width || out.ne[1] != heads || out.ne[2] != tokens) {
        throw std::invalid_argument("sparse_attention: out shape mismatch");
    }
    if (selection.ne[1] != tokens || positions.ne[0] != tokens) {
        throw std::invalid_argument("sparse_attention: selection/positions length mismatch");
    }
    require_sparse_storage(cache, "sparse_attention");
    if (cache.storage != KvCacheStorage::BFloat16 &&
        (cache.k_scale_pages.data == nullptr || cache.v_scale_pages.data == nullptr)) {
        throw std::invalid_argument("sparse_attention: quantized cache scales are not bound");
    }
    if (cache.head_dim != width || cache.num_kv_heads != geometry.kv_heads) {
        throw std::invalid_argument("sparse_attention: cache geometry does not match the op");
    }
    if (::getenv("NINFER_DUMP_VERIFY") != nullptr) {
        static int calls = 0;
        if (tokens <= 8 && calls < 8) {
            ++calls;
            std::fprintf(stderr, "[sp-attn] tokens=%d rows=%d heads=%d kv=%d bf16=%d\n", tokens,
                         selection.ne[0], heads, geometry.kv_heads,
                         cache.storage == KvCacheStorage::BFloat16 ? 1 : 0);
        }
    }
    detail::kv_cache_append_launch(new_k, new_v, positions, cache, table_rows, width,
                                   geometry.kv_heads, tokens, stream);
    // One block per (query, head) leaves the GPU idle on a decode round; the cells are cut into
    // chunks so a block serves a whole chunk and every query head that shares its KV head.
    // Must match the kernel's kChunkCells / kChunkMaxGroup.
    constexpr std::int32_t kCells    = 64;
    constexpr std::int32_t kMaxGroup = 16;
    const std::int32_t rows          = selection.ne[0];
    const std::int32_t group         = heads / geometry.kv_heads;
    // A prompt (many queries) can go through the single-pass kernel: one block per (query, KV head)
    // walks its whole selection, so there is no split-K scratch and no merge launch. Opt-in because
    // it measures at parity with the chunked path - the gain has to come from the tensor-core MMAs
    // (step two), and until then the default path stays the one that has been exercised most.
    if (tokens >= 8 && cache.storage == KvCacheStorage::BFloat16 && width == 256 && rows >= 128 &&
        group > 0 && group <= kMaxGroup && ::getenv("NINFER_PROMPT_ATTN") != nullptr) {
        detail::sparse_attention_prompt_launch(
            q, new_k, new_v, selection, positions, cache, table_rows, tokens, heads,
            geometry.kv_heads, scale, out, stream,
            ::getenv("NINFER_PROMPT_ATTN_MMA") != nullptr);
        return;
    }
    if (cache.storage == KvCacheStorage::BFloat16 && width == 256 && rows >= 2 * kCells &&
        group > 0 && group <= kMaxGroup) {
        // One chunked launch per token tile keeps the bump-arena partials bounded while a
        // prefill chunk (hundreds of queries) still gets `chunks` blocks per query instead of the
        // single serial block-per-query gather.  The kernel indexes tokens relative to the slice
        // so the tile is just a pointer offset on every token-major tensor.
        constexpr std::int32_t kTile = 32;
        const std::int32_t chunks    = (rows + kCells - 1) / kCells;
        const std::int32_t tile      = std::min(tokens, kTile);
        const std::size_t slots      = static_cast<std::size_t>(tile) *
                                  static_cast<std::size_t>(geometry.kv_heads) *
                                  static_cast<std::size_t>(chunks) *
                                  static_cast<std::size_t>(kMaxGroup);
        const std::size_t partial_bytes = static_cast<std::size_t>(slots) * sizeof(float);
        const std::size_t acc_bytes     = partial_bytes * 256;
        const std::size_t q_bytes =
            static_cast<std::size_t>(tokens) * heads * width * sizeof(std::uint16_t);
        const std::size_t kv_bytes =
            static_cast<std::size_t>(tokens) * geometry.kv_heads * width * sizeof(std::uint16_t);
        const std::size_t selection_bytes =
            static_cast<std::size_t>(tokens) * rows * sizeof(std::int32_t);
        const std::size_t positions_bytes = static_cast<std::size_t>(tokens) * sizeof(std::int32_t);
        const auto overlaps = [](const void* p, std::size_t n, const void* q, std::size_t m) {
            const auto a = reinterpret_cast<std::uintptr_t>(p);
            const auto b = reinterpret_cast<std::uintptr_t>(q);
            return a < b + m && b < a + n;
        };
        // The partials come from caller-owned memory when there is any. Carving them out of the bump
        // arena meant they could land inside `q`, `new_k`, `out` and friends - the arena also holds
        // attention roots - and the retry loop that dodged that made the addresses depend on how many
        // retries it took, which a captured graph cannot survive.
        Tensor part_m;
        Tensor part_l;
        Tensor part_acc;
        if (scratch != nullptr && scratch->partials != nullptr && scratch->bytes >= acc_bytes + 2 * partial_bytes) {
            auto* base = reinterpret_cast<std::uint8_t*>(scratch->partials);
            part_m   = Tensor{base, DType::FP32, {static_cast<std::int32_t>(slots)}};
            part_l   = Tensor{base + partial_bytes, DType::FP32, {static_cast<std::int32_t>(slots)}};
            part_acc = Tensor{base + 2 * partial_bytes, DType::FP32,
                              {static_cast<std::int32_t>(slots * 256)}};
            if (overlaps(part_m.data, acc_bytes + 2 * partial_bytes, q.data, q_bytes) ||
                overlaps(part_acc.data, acc_bytes, out.data, q_bytes)) {
                throw std::invalid_argument("sparse_attention: scratch aliases an operand");
            }
        } else {
            part_m   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
            part_l   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
            part_acc = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
            const auto clashes = [&](const Tensor& t, std::size_t bytes) {
                return overlaps(part_m.data, partial_bytes, t.data, bytes) ||
                       overlaps(part_l.data, partial_bytes, t.data, bytes) ||
                       overlaps(part_acc.data, acc_bytes, t.data, bytes);
            };
            while (clashes(q, q_bytes) || clashes(new_k, kv_bytes) || clashes(new_v, kv_bytes) ||
                   clashes(selection, selection_bytes) || clashes(positions, positions_bytes) ||
                   clashes(out, q_bytes)) {
                part_m   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
                part_l   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
                part_acc = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
            }
        }
        const std::size_t q_stride   = sizeof(std::uint16_t) * static_cast<std::size_t>(heads) * width;
        const std::size_t kv_stride  = sizeof(std::uint16_t) * static_cast<std::size_t>(geometry.kv_heads) * width;
        const std::size_t sel_stride = sizeof(std::int32_t) * static_cast<std::size_t>(rows);
        const std::size_t pos_stride = sizeof(std::int32_t);
        auto* q_base   = static_cast<std::uint8_t*>(q.data);
        auto* k_base   = static_cast<std::uint8_t*>(new_k.data);
        auto* v_base   = static_cast<std::uint8_t*>(new_v.data);
        auto* sel_base = static_cast<std::uint8_t*>(selection.data);
        auto* pos_base = static_cast<std::uint8_t*>(positions.data);
        auto* out_base       = static_cast<std::uint8_t*>(out.data);
        for (std::int32_t first = 0; first < tokens; first += tile) {
            const std::int32_t count = std::min(tile, tokens - first);
            Tensor q_t{q_base + static_cast<std::size_t>(first) * q_stride, DType::BF16,
                       {width, heads, count}};
            Tensor k_t{k_base + static_cast<std::size_t>(first) * kv_stride, DType::BF16,
                       {width, geometry.kv_heads, count}};
            Tensor v_t{v_base + static_cast<std::size_t>(first) * kv_stride, DType::BF16,
                       {width, geometry.kv_heads, count}};
            Tensor sel_t{sel_base + static_cast<std::size_t>(first) * sel_stride,
                         DType::I32, {rows, count}};
            Tensor pos_t{pos_base + static_cast<std::size_t>(first) * pos_stride,
                         DType::I32, {count}};
            Tensor out_t{out_base + static_cast<std::size_t>(first) * q_stride, DType::BF16,
                         {width, heads, count}};
            detail::sparse_attention_chunk_launch(q_t, k_t, v_t, sel_t, pos_t, cache, table_rows,
                                                  count, heads, geometry.kv_heads, chunks, scale,
                                                  part_m, part_l, part_acc, out_t, stream);
        }
        return;
    }
    // Quantized KV in a prefill chunk goes through the same tiled split-K shape as bf16, with the
    // load dequantizing the codes. The dense route walks every selection row inside one block with a
    // 256-thread reduction and eight barriers per row, which is latency-bound: at a 10k-token prompt
    // it measured 118 ms/layer against bf16's 6 ms. NINFER_SPARSE_PREFILL_DENSE keeps the old route
    // for A/B.
    if ((cache.storage == KvCacheStorage::Fp8E4M3Row256 ||
         cache.storage == KvCacheStorage::Int8Group64 ||
         cache.storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
         cache.storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64 ||
         cache.storage == KvCacheStorage::RK4V4E8 ||
         cache.storage == KvCacheStorage::RK2V4E8) &&
        width == 256 && rows >= 2 * kCells && group > 0 && group <= kMaxGroup &&
        // A decode round (one column) and a prefill chunk (many) take the tiled route; a 2-7 column
        // verify window keeps the dense one. Admitting the window measured 2.5x faster with CUDA
        // graphs off, but on the serving path it silently kills MTP: the same 3423-token cold prompt
        // drafted 87 and accepted 0 through the tiled window, and 17 of 40 through the dense one, with
        // the final text unchanged - the drafts are sensitive to logits the greedy output does not
        // see. Correctness of the speculative loop wins over the eager-path speed.
        (tokens >= 8 || (tokens == 1 && ::getenv("NINFER_SPARSE_TILED_DECODE") != nullptr)) &&
        ::getenv("NINFER_SPARSE_PREFILL_DENSE") == nullptr) {
        constexpr std::int32_t kTile = 32;
        const std::int32_t chunks    = (rows + kCells - 1) / kCells;
        const std::int32_t tile      = std::min(tokens, kTile);
        const std::size_t slots      = static_cast<std::size_t>(tile) *
                                  static_cast<std::size_t>(geometry.kv_heads) *
                                  static_cast<std::size_t>(chunks) *
                                  static_cast<std::size_t>(kMaxGroup);
        const std::size_t partial_bytes = static_cast<std::size_t>(slots) * sizeof(float);
        const std::size_t acc_bytes     = partial_bytes * 256;
        const std::size_t q_bytes =
            static_cast<std::size_t>(tokens) * heads * width * sizeof(std::uint16_t);
        const std::size_t selection_bytes =
            static_cast<std::size_t>(tokens) * rows * sizeof(std::int32_t);
        const std::size_t positions_bytes = static_cast<std::size_t>(tokens) * sizeof(std::int32_t);
        const auto overlaps = [](const void* p, std::size_t n, const void* q, std::size_t m) {
            const auto a = reinterpret_cast<std::uintptr_t>(p);
            const auto b = reinterpret_cast<std::uintptr_t>(q);
            return a < b + m && b < a + n;
        };
        Tensor part_m   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_l   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_acc = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
        const auto clashes = [&](const Tensor& t, std::size_t bytes) {
            return overlaps(part_m.data, partial_bytes, t.data, bytes) ||
                   overlaps(part_l.data, partial_bytes, t.data, bytes) ||
                   overlaps(part_acc.data, acc_bytes, t.data, bytes);
        };
        while (clashes(q, q_bytes) || clashes(selection, selection_bytes) ||
               clashes(positions, positions_bytes) || clashes(out, q_bytes)) {
            part_m   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
            part_l   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
            part_acc = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
        }
        const std::size_t q_stride   = sizeof(std::uint16_t) * static_cast<std::size_t>(heads) * width;
        const std::size_t sel_stride = sizeof(std::int32_t) * static_cast<std::size_t>(rows);
        const std::size_t pos_stride = sizeof(std::int32_t);
        auto* q_base   = static_cast<std::uint8_t*>(q.data);
        auto* sel_base = static_cast<std::uint8_t*>(selection.data);
        auto* pos_base = static_cast<std::uint8_t*>(positions.data);
        auto* out_base = static_cast<std::uint8_t*>(out.data);
        for (std::int32_t first = 0; first < tokens; first += tile) {
            const std::int32_t count = std::min(tile, tokens - first);
            Tensor q_t{q_base + static_cast<std::size_t>(first) * q_stride, DType::BF16,
                       {width, heads, count}};
            Tensor sel_t{sel_base + static_cast<std::size_t>(first) * sel_stride, DType::I32,
                         {rows, count}};
            Tensor pos_t{pos_base + static_cast<std::size_t>(first) * pos_stride, DType::I32,
                         {count}};
            Tensor out_t{out_base + static_cast<std::size_t>(first) * q_stride, DType::BF16,
                         {width, heads, count}};
            detail::sparse_attention_chunk_quant_launch(q_t, sel_t, pos_t, cache, table_rows, count,
                                                        heads, geometry.kv_heads, chunks, scale,
                                                        part_m, part_l, part_acc, out_t, stream);
        }
        return;
    }
    if (cache.storage == KvCacheStorage::Int8Group64 && width == 256 && tokens <= 4 &&
        rows >= 2 * kCells && group > 0 && group <= kMaxGroup) {
        const std::int32_t chunks = (rows + kCells - 1) / kCells;
        const std::size_t slots   = static_cast<std::size_t>(tokens) *
                                  static_cast<std::size_t>(geometry.kv_heads) *
                                  static_cast<std::size_t>(chunks) *
                                  static_cast<std::size_t>(kMaxGroup);
        Tensor part_m      = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_l      = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_acc    = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
        // The decode workspace is a bump arena that also holds the attention roots, so a freshly
        // allocated partials block can land inside `out`.  Writing the partials there makes the
        // merge read values another block already overwrote, which showed up as a
        // one-run-in-three drift.  Advance the cursor until every partials block is disjoint from
        // `out`.
        const std::size_t out_bytes =
            static_cast<std::size_t>(out.ne[0]) * static_cast<std::size_t>(out.ne[1]) *
            static_cast<std::size_t>(out.ne[2]) * sizeof(std::uint16_t);
        const std::size_t partial_bytes = static_cast<std::size_t>(slots) * sizeof(float);
        const std::size_t acc_bytes = partial_bytes * 256;
        const auto overlaps = [](const void* p, std::size_t n, const void* q, std::size_t m) {
            const auto a = reinterpret_cast<std::uintptr_t>(p);
            const auto b = reinterpret_cast<std::uintptr_t>(q);
            return a < b + m && b < a + n;
        };
        const std::size_t q_bytes =
            static_cast<std::size_t>(tokens) * heads * width * sizeof(std::uint16_t);
        const std::size_t kv_bytes =
            static_cast<std::size_t>(tokens) * geometry.kv_heads * width * sizeof(std::uint16_t);
        const std::size_t selection_bytes =
            static_cast<std::size_t>(tokens) * selection.ne[0] * sizeof(std::int32_t);
        const std::size_t positions_bytes = static_cast<std::size_t>(tokens) * sizeof(std::int32_t);
        const auto clashes = [&](const Tensor& t, std::size_t bytes) {
            return overlaps(part_m.data, partial_bytes, t.data, bytes) ||
                   overlaps(part_l.data, partial_bytes, t.data, bytes) ||
                   overlaps(part_acc.data, acc_bytes, t.data, bytes);
        };
        while (clashes(q, q_bytes) || clashes(new_k, kv_bytes) || clashes(new_v, kv_bytes) ||
               clashes(selection, selection_bytes) || clashes(positions, positions_bytes) ||
               clashes(out, out_bytes)) {
            part_m   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
            part_l   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
            part_acc = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
        }        detail::sparse_attention_chunk_int8_launch(q, cache, selection, positions, table_rows, tokens,
                                                   heads, geometry.kv_heads, chunks, scale, part_m,
                                                   part_l, part_acc, out, stream);
        return;
    }    if (std::getenv("NINFER_SPLIT_KV") != nullptr && (cache.storage == KvCacheStorage::Fp8E4M3Row256 ||
         cache.storage == KvCacheStorage::Int8Group64) &&
        width == 256 && tokens <= 4 && rows >= 2 * kCells) {
        const std::int32_t splits = (rows + kCells - 1) / kCells;
        const std::size_t slots =
            static_cast<std::size_t>(tokens) * static_cast<std::size_t>(heads) *
            static_cast<std::size_t>(splits);
        Tensor part_m   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_l   = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_acc = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
        detail::sparse_attention_quant_split_launch(
            q, new_k, new_v, selection, positions, cache, table_rows, width, heads,
            geometry.kv_heads, tokens, splits, scale, part_m, part_l, part_acc, out, stream);
        return;
    }
    detail::sparse_attention_launch(q, new_k, new_v, selection, positions, cache, table_rows, width,
                                    heads, geometry.kv_heads, tokens, scale, out, stream);
}

} // namespace ninfer::ops
