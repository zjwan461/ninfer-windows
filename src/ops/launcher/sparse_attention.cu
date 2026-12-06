#include "ops/launcher/sparse_attention.h"

#include "ops/kernel/sparse_attention.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}

constexpr int kThreads = 256;

} // namespace

void kv_cache_append_launch(const Tensor& new_k, const Tensor& new_v, const Tensor& positions,
                            const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                            std::int32_t width, std::int32_t kv_heads, std::int32_t tokens,
                            cudaStream_t stream) {
    require(tokens > 0, "kv_cache_append: empty chunk");
    require(new_k.ne[0] == width && new_k.ne[1] == kv_heads && new_k.ne[2] == tokens,
            "kv_cache_append: new_k shape mismatch");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(kv_heads));
    kv_cache_append_bf16_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(new_k.data), static_cast<const __nv_bfloat16*>(new_v.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<__nv_bfloat16*>(cache.k_pages.data),
        static_cast<__half*>(cache.v_pages.data),
        static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
        static_cast<const std::int32_t*>(table_rows.data), width, kv_heads, tokens);
}

void sparse_attention_launch(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                             const Tensor& selection, const Tensor& positions,
                             const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                             std::int32_t width, std::int32_t heads, std::int32_t kv_heads,
                             std::int32_t tokens, float scale, Tensor& out, cudaStream_t stream) {
    require(width > 0 && width <= kThreads, "sparse_attention: head width outside [1, 256]");
    require(selection.ne[0] > 0, "sparse_attention: empty selection");
    const std::int32_t rows = selection.ne[0];
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    sparse_attention_bf16_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(new_k.data),
        static_cast<const __nv_bfloat16*>(new_v.data),
        static_cast<const std::int32_t*>(selection.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const __nv_bfloat16*>(cache.k_pages.data),
        static_cast<const __half*>(cache.v_pages.data),
        static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
        static_cast<const std::int32_t*>(table_rows.data), rows, tokens, heads, kv_heads, width,
        scale, static_cast<__nv_bfloat16*>(out.data));
}

} // namespace ninfer::ops::detail
