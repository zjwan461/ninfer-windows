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

void sparse_attention(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                      const Tensor& selection, const Tensor& positions,
                      AttentionHeadGeometry geometry, float scale,
                      const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                      WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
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
    detail::kv_cache_append_launch(new_k, new_v, positions, cache, table_rows, width,
                                   geometry.kv_heads, tokens, stream);
    // One block per (query, head) leaves the GPU idle on a decode round; the cells are cut into
    // chunks so a block serves a whole chunk and every query head that shares its KV head.
    // Must match the kernel's kChunkCells / kChunkMaxGroup.
    constexpr std::int32_t kCells    = 64;
    constexpr std::int32_t kMaxGroup = 16;
    const std::int32_t rows          = selection.ne[0];
    const std::int32_t group         = heads / geometry.kv_heads;
    if (cache.storage == KvCacheStorage::BFloat16 && width == 256 && tokens <= 4 &&
        rows >= 2 * kCells && group > 0 && group <= kMaxGroup) {
        const std::int32_t chunks = (rows + kCells - 1) / kCells;
        const std::size_t slots   = static_cast<std::size_t>(tokens) *
                                  static_cast<std::size_t>(geometry.kv_heads) *
                                  static_cast<std::size_t>(chunks) *
                                  static_cast<std::size_t>(kMaxGroup);
        Tensor part_m      = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_l      = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_acc    = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
        detail::sparse_attention_chunk_launch(q, new_k, new_v, selection, positions, cache,
                                              table_rows, tokens, heads, geometry.kv_heads, chunks,
                                              scale, part_m, part_l, part_acc, out, stream);
        return;
    }
    if (std::getenv("NINFER_INT8_CHUNK") != nullptr && cache.storage == KvCacheStorage::Int8Group64 && width == 256 && tokens <= 4 &&
        rows >= 2 * kCells && group > 0 && group <= kMaxGroup) {
        const std::int32_t chunks = (rows + kCells - 1) / kCells;
        const std::size_t slots   = static_cast<std::size_t>(tokens) *
                                  static_cast<std::size_t>(geometry.kv_heads) *
                                  static_cast<std::size_t>(chunks) *
                                  static_cast<std::size_t>(kMaxGroup);
        Tensor part_m      = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_l      = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
        Tensor part_acc    = workspace.alloc(DType::FP32, {static_cast<std::int32_t>(slots * 256)});
        detail::sparse_attention_chunk_int8_launch(q, cache, selection, positions, table_rows, tokens,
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
