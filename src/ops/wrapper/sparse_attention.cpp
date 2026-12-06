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

} // namespace

void kv_cache_append(const Tensor& new_k, const Tensor& new_v, const Tensor& positions,
                     const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                     cudaStream_t stream) {
    require_bf16(new_k, "kv_cache_append new_k");
    require_bf16(new_v, "kv_cache_append new_v");
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument("kv_cache_append positions must be i32");
    }
    if (cache.storage != KvCacheStorage::BFloat16) {
        throw std::invalid_argument("kv_cache_append: only the bf16 cache storage is supported");
    }
    if (cache.k_pages.dtype != DType::BF16 || cache.v_pages.dtype != DType::FP16) {
        throw std::invalid_argument(
            "kv_cache_append: cache planes must be bf16 keys and fp16 values");
    }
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
    (void)workspace;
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
    if (cache.storage != KvCacheStorage::BFloat16) {
        throw std::invalid_argument("sparse_attention: only the bf16 cache storage is supported");
    }
    if (cache.k_pages.dtype != DType::BF16 || cache.v_pages.dtype != DType::FP16) {
        throw std::invalid_argument("sparse_attention: cache planes must be bf16 keys and fp16 values");
    }
    if (cache.head_dim != width || cache.num_kv_heads != geometry.kv_heads) {
        throw std::invalid_argument("sparse_attention: cache geometry does not match the op");
    }
    detail::kv_cache_append_launch(new_k, new_v, positions, cache, table_rows, width,
                                   geometry.kv_heads, tokens, stream);
    detail::sparse_attention_launch(q, new_k, new_v, selection, positions, cache, table_rows, width,
                                    heads, geometry.kv_heads, tokens, scale, out, stream);
}

} // namespace ninfer::ops