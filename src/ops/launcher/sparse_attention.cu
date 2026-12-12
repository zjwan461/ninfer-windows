#include "ops/launcher/sparse_attention.h"

#include "ops/kv_cache/append/launch.h"
#include "ops/kernel/sparse_attention.cuh"
#include "ops/kernel/sparse_attention_quant.cuh"
#include "ops/kernel/sparse_attention_rot64.cuh"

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
    if (cache.storage != KvCacheStorage::BFloat16) {
        kv_cache_append_batch_launch(new_k, new_v, positions, Tensor{}, table_rows, cache, stream);
        return;
    }
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(kv_heads));
    kv_cache_append_bf16_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(new_k.data), static_cast<const __nv_bfloat16*>(new_v.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<__nv_bfloat16*>(cache.k_pages.data),
        static_cast<__half*>(cache.v_pages.data),
        static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
        static_cast<const std::int32_t*>(table_rows.data),
        (table_rows.ne[0] > 1 && table_rows.ne[0] == tokens) ? 1 : 0, width, kv_heads, tokens);
}

void sparse_attention_chunk_launch(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                                   const Tensor& selection, const Tensor& positions,
                                   const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                                   std::int32_t tokens, std::int32_t heads,
                                   std::int32_t kv_heads, std::int32_t chunks, float scale,
                                   Tensor& part_m, Tensor& part_l, Tensor& part_acc, Tensor& out,
                                   cudaStream_t stream) {
    const std::int32_t rows = selection.ne[0];
    // 0 keeps every column on row 0 (single-sequence round); 1 gives each column its own row.
    const std::int32_t row_stride =
        (table_rows.ne[0] > 1 && table_rows.ne[0] == tokens) ? 1 : 0;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(kv_heads),
                    static_cast<unsigned>(chunks));
    const std::int32_t group = heads / kv_heads;
    const auto launch = [&]<int kGroup>() {
        sparse_attention_chunk_kernel<kGroup, ChunkKvMode::Bf16><<<grid, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(new_k.data),
            static_cast<const __nv_bfloat16*>(new_v.data),
            static_cast<const std::int32_t*>(selection.data),
            static_cast<const std::int32_t*>(positions.data),
            cache.k_pages.data,
            cache.v_pages.data,
            nullptr,
            nullptr,
            static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
            static_cast<const std::int32_t*>(table_rows.data), row_stride, rows, tokens, heads, kv_heads,
            chunks, scale, static_cast<float*>(part_m.data), static_cast<float*>(part_l.data),
            static_cast<float*>(part_acc.data));
    };
    switch (group) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 4: launch.template operator()<4>(); break;
    case 6: launch.template operator()<6>(); break;
    case 8: launch.template operator()<8>(); break;
    case 12: launch.template operator()<12>(); break;
    case 16: launch.template operator()<16>(); break;
    default: throw std::invalid_argument("sparse_attention: unsupported query-head group");
    }
    const dim3 merge_grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    sparse_attention_merge_kernel<<<merge_grid, kThreads, 0, stream>>>(
        static_cast<const float*>(part_m.data), static_cast<const float*>(part_l.data),
        static_cast<const float*>(part_acc.data), heads, chunks, kv_heads, tokens,
        static_cast<__nv_bfloat16*>(out.data));
}

void sparse_attention_chunk_quant_launch(const Tensor& q, const Tensor& selection,
                                         const Tensor& positions, const PagedKVBatchLayerView& cache,
                                         const Tensor& table_rows, std::int32_t tokens,
                                         std::int32_t heads, std::int32_t kv_heads,
                                         std::int32_t chunks, float scale, Tensor& part_m,
                                         Tensor& part_l, Tensor& part_acc, Tensor& out,
                                         cudaStream_t stream) {
    const std::int32_t rows = selection.ne[0];
    // 0 keeps every column on row 0 (single-sequence round); 1 gives each column its own row.
    const std::int32_t row_stride =
        (table_rows.ne[0] > 1 && table_rows.ne[0] == tokens) ? 1 : 0;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(kv_heads),
                    static_cast<unsigned>(chunks));
    const std::int32_t group = heads / kv_heads;
    // The chunk kernel only writes the split-K partials; without this the caller's output tensor is
    // never written at all.
    const auto finish = [&] {
        const dim3 merge_grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
        sparse_attention_merge_kernel<<<merge_grid, kThreads, 0, stream>>>(
            static_cast<const float*>(part_m.data), static_cast<const float*>(part_l.data),
            static_cast<const float*>(part_acc.data), heads, chunks, kv_heads, tokens,
            static_cast<__nv_bfloat16*>(out.data));
    };
    const auto launch = [&]<int kGroup, ChunkKvMode kMode>() {
        sparse_attention_chunk_kernel<kGroup, kMode><<<grid, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), nullptr, nullptr,
            static_cast<const std::int32_t*>(selection.data),
            static_cast<const std::int32_t*>(positions.data), cache.k_pages.data,
            cache.v_pages.data, cache.k_scale_pages.data, cache.v_scale_pages.data,
            static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
            static_cast<const std::int32_t*>(table_rows.data), row_stride, rows, tokens, heads,
            kv_heads, chunks, scale, static_cast<float*>(part_m.data),
            static_cast<float*>(part_l.data), static_cast<float*>(part_acc.data));
    };
    const bool fp8      = cache.storage == KvCacheStorage::Fp8E4M3Row256;
    const bool rotated  = cache.storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64 ||
                         cache.storage == KvCacheStorage::RotatedInt4KeyInt4ValueGroup64 ||
                         cache.storage == KvCacheStorage::RK4V4E8 ||
                         cache.storage == KvCacheStorage::RK2V4E8;
    if (rotated) {
        const bool rk8v4    = cache.storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64;
        const bool rk2v4e8  = cache.storage == KvCacheStorage::RK2V4E8;
        const auto launch_rotated = [&]<int kGroup, ChunkKvMode kMode>() {
            sparse_attention_chunk_kernel<kGroup, kMode><<<grid, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), nullptr, nullptr,
                static_cast<const std::int32_t*>(selection.data),
                static_cast<const std::int32_t*>(positions.data), cache.k_pages.data,
                cache.v_pages.data, cache.k_scale_pages.data, cache.v_scale_pages.data,
                static_cast<const std::int32_t*>(cache.block_tables.data),
                cache.block_tables.ne[0], static_cast<const std::int32_t*>(table_rows.data),
                row_stride, rows, tokens, heads, kv_heads, chunks, scale,
                static_cast<float*>(part_m.data), static_cast<float*>(part_l.data),
                static_cast<float*>(part_acc.data));
        };
        if (rk2v4e8) {
            switch (group) {
            case 1: launch_rotated.template operator()<1, ChunkKvMode::Rk2v4E8>(); break;
            case 2: launch_rotated.template operator()<2, ChunkKvMode::Rk2v4E8>(); break;
            case 4: launch_rotated.template operator()<4, ChunkKvMode::Rk2v4E8>(); break;
            case 8: launch_rotated.template operator()<8, ChunkKvMode::Rk2v4E8>(); break;
            case 16: launch_rotated.template operator()<16, ChunkKvMode::Rk2v4E8>(); break;
            default: throw std::invalid_argument("sparse_attention: unsupported group");
            }
        } else if (rk8v4) {
            switch (group) {
            case 1: launch_rotated.template operator()<1, ChunkKvMode::Rk8v4>(); break;
            case 2: launch_rotated.template operator()<2, ChunkKvMode::Rk8v4>(); break;
            case 4: launch_rotated.template operator()<4, ChunkKvMode::Rk8v4>(); break;
            case 8: launch_rotated.template operator()<8, ChunkKvMode::Rk8v4>(); break;
            case 16: launch_rotated.template operator()<16, ChunkKvMode::Rk8v4>(); break;
            default: throw std::invalid_argument("sparse_attention: unsupported group");
            }
        } else {
            switch (group) {
            case 1: launch_rotated.template operator()<1, ChunkKvMode::Rk4v4>(); break;
            case 2: launch_rotated.template operator()<2, ChunkKvMode::Rk4v4>(); break;
            case 4: launch_rotated.template operator()<4, ChunkKvMode::Rk4v4>(); break;
            case 8: launch_rotated.template operator()<8, ChunkKvMode::Rk4v4>(); break;
            case 16: launch_rotated.template operator()<16, ChunkKvMode::Rk4v4>(); break;
            default: throw std::invalid_argument("sparse_attention: unsupported group");
            }
        }
        finish();
        return;
    }
    if (fp8) {
        switch (group) {
        case 1: launch.template operator()<1, ChunkKvMode::Fp8>(); break;
        case 2: launch.template operator()<2, ChunkKvMode::Fp8>(); break;
        case 4: launch.template operator()<4, ChunkKvMode::Fp8>(); break;
        case 8: launch.template operator()<8, ChunkKvMode::Fp8>(); break;
        case 16: launch.template operator()<16, ChunkKvMode::Fp8>(); break;
        default: throw std::invalid_argument("sparse_attention: unsupported group for fp8 chunk");
        }
    } else {
        switch (group) {
        case 1: launch.template operator()<1, ChunkKvMode::Int8>(); break;
        case 2: launch.template operator()<2, ChunkKvMode::Int8>(); break;
        case 4: launch.template operator()<4, ChunkKvMode::Int8>(); break;
        case 8: launch.template operator()<8, ChunkKvMode::Int8>(); break;
        case 16: launch.template operator()<16, ChunkKvMode::Int8>(); break;
        default: throw std::invalid_argument("sparse_attention: unsupported group for int8 chunk");
        }
    }
    finish();
}
void sparse_attention_launch(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                             const Tensor& selection, const Tensor& positions,
                             const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                             std::int32_t width, std::int32_t heads, std::int32_t kv_heads,
                             std::int32_t tokens, float scale, Tensor& out, cudaStream_t stream) {
    require(width > 0 && width <= kThreads, "sparse_attention: head width outside [1, 256]");
    require(selection.ne[0] > 0, "sparse_attention: empty selection");
    const std::int32_t rows = selection.ne[0];
    // 0 keeps every column on row 0 (single-sequence round); 1 gives each column its own row.
    const std::int32_t row_stride =
        (table_rows.ne[0] > 1 && table_rows.ne[0] == tokens) ? 1 : 0;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    if (cache.storage != KvCacheStorage::BFloat16) {
        const auto* k_codes  = static_cast<const std::uint8_t*>(cache.k_pages.data);
        const auto* v_codes  = static_cast<const std::uint8_t*>(cache.v_pages.data);
        const auto* k_scale  = static_cast<const std::uint8_t*>(cache.k_scale_pages.data);
        const auto* v_scale  = static_cast<const std::uint8_t*>(cache.v_scale_pages.data);
        const auto* tables   = static_cast<const std::int32_t*>(cache.block_tables.data);
        const auto* rows_ptr = static_cast<const std::int32_t*>(table_rows.data);
        const auto* sel      = static_cast<const std::int32_t*>(selection.data);
        const auto* pos      = static_cast<const std::int32_t*>(positions.data);
        const auto launch = [&]<SparseKvMode Mode>() {
            sparse_attention_quant_kernel<Mode><<<grid, kThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(new_k.data),
                static_cast<const __nv_bfloat16*>(new_v.data), sel, pos, k_codes, v_codes,
                k_scale, v_scale, tables, cache.block_tables.ne[0], rows_ptr, row_stride, rows, tokens, heads,
                kv_heads, width, scale, static_cast<__nv_bfloat16*>(out.data));
        };
        switch (cache.storage) {
        case KvCacheStorage::Fp8E4M3Row256: launch.template operator()<SparseKvMode::Fp8>(); break;
        case KvCacheStorage::Int8Group64: launch.template operator()<SparseKvMode::Int8>(); break;
        case KvCacheStorage::Nvfp4Group16: launch.template operator()<SparseKvMode::Nvfp4>(); break;
        case KvCacheStorage::Fp8KeyNvfp4Value: launch.template operator()<SparseKvMode::K8v4>(); break;
        case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        case KvCacheStorage::RotatedInt4KeyInt4ValueGroup64:
        case KvCacheStorage::RK4V4E8:
        case KvCacheStorage::RK2V4E8: {
            require(width == 256, "sparse_attention: rk8v4/rk4v4 need head width 256");
            const bool int8_key = cache.storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64;
            const bool e8_root  = cache.storage == KvCacheStorage::RK2V4E8;
            const auto launch_rotated = [&]<bool KInt8, bool KE8Root>() {
                sparse_attention_rot64_kernel<KInt8, KE8Root><<<grid, kThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(q.data),
                    static_cast<const __nv_bfloat16*>(new_k.data),
                    static_cast<const __nv_bfloat16*>(new_v.data), sel, pos, k_codes, v_codes,
                    static_cast<const __half*>(cache.k_scale_pages.data),
                    static_cast<const __half*>(cache.v_scale_pages.data), tables,
                    cache.block_tables.ne[0], rows_ptr, row_stride, rows, tokens, heads, kv_heads, width, scale,
                    static_cast<__nv_bfloat16*>(out.data));
            };
            if (e8_root) {
                launch_rotated.template operator()<false, true>();
            } else if (int8_key) {
                launch_rotated.template operator()<true, false>();
            } else {
                launch_rotated.template operator()<false, false>();
            }
            break;
        }
        default: throw std::invalid_argument("sparse_attention: unsupported KV-cache storage");
        }
        return;
    }
    sparse_attention_bf16_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(new_k.data),
        static_cast<const __nv_bfloat16*>(new_v.data),
        static_cast<const std::int32_t*>(selection.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const __nv_bfloat16*>(cache.k_pages.data),
        static_cast<const __half*>(cache.v_pages.data),
        static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
        static_cast<const std::int32_t*>(table_rows.data), row_stride, rows, tokens, heads, kv_heads, width,
        scale, static_cast<__nv_bfloat16*>(out.data));
}


void sparse_attention_quant_split_launch(const Tensor& q, const Tensor& new_k,
                                         const Tensor& new_v, const Tensor& selection,
                                         const Tensor& positions,
                                         const PagedKVBatchLayerView& cache,
                                         const Tensor& table_rows, std::int32_t width,
                                         std::int32_t heads, std::int32_t kv_heads,
                                         std::int32_t tokens, std::int32_t splits, float scale,
                                         Tensor& part_m, Tensor& part_l, Tensor& part_acc,
                                         Tensor& out, cudaStream_t stream) {
    require(splits > 0, "sparse_attention: empty split count");
    const std::int32_t rows = selection.ne[0];
    // 0 keeps every column on row 0 (single-sequence round); 1 gives each column its own row.
    const std::int32_t row_stride =
        (table_rows.ne[0] > 1 && table_rows.ne[0] == tokens) ? 1 : 0;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads),
                    static_cast<unsigned>(splits));
    const auto* k_codes  = static_cast<const std::uint8_t*>(cache.k_pages.data);
    const auto* v_codes  = static_cast<const std::uint8_t*>(cache.v_pages.data);
    const auto* k_scale  = static_cast<const std::uint8_t*>(cache.k_scale_pages.data);
    const auto* v_scale  = static_cast<const std::uint8_t*>(cache.v_scale_pages.data);
    const auto* tables   = static_cast<const std::int32_t*>(cache.block_tables.data);
    const auto* rows_ptr = static_cast<const std::int32_t*>(table_rows.data);
    const auto* sel      = static_cast<const std::int32_t*>(selection.data);
    const auto* pos      = static_cast<const std::int32_t*>(positions.data);
    const auto launch = [&]<SparseKvMode Mode>() {
        sparse_attention_quant_split_kernel<Mode><<<grid, kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(new_k.data),
            static_cast<const __nv_bfloat16*>(new_v.data), sel, pos, k_codes, v_codes, k_scale,
            v_scale, tables, cache.block_tables.ne[0], rows_ptr, row_stride, rows, tokens, heads, kv_heads,
            width, splits, scale, static_cast<float*>(part_m.data),
            static_cast<float*>(part_l.data), static_cast<float*>(part_acc.data));
    };
    switch (cache.storage) {
    case KvCacheStorage::Fp8E4M3Row256: launch.template operator()<SparseKvMode::Fp8>(); break;
    case KvCacheStorage::Int8Group64: launch.template operator()<SparseKvMode::Int8>(); break;
    default: throw std::invalid_argument("sparse_attention: split path needs fp8 or int8 storage");
    }
    const dim3 merge_grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    sparse_attention_quant_merge_kernel<<<merge_grid, kThreads, 0, stream>>>(
        static_cast<const float*>(part_m.data), static_cast<const float*>(part_l.data),
        static_cast<const float*>(part_acc.data), heads, splits, tokens, width,
        static_cast<__nv_bfloat16*>(out.data));
}

void sparse_attention_chunk_int8_launch(const Tensor& q, const PagedKVBatchLayerView& cache,
                                        const Tensor& selection, const Tensor& positions,
                                        const Tensor& table_rows, std::int32_t tokens,
                                        std::int32_t heads, std::int32_t kv_heads,
                                        std::int32_t chunks, float scale, Tensor& part_m,
                                        Tensor& part_l, Tensor& part_acc, Tensor& out,
                                        cudaStream_t stream) {
    const std::int32_t rows = selection.ne[0];
    // 0 keeps every column on row 0 (single-sequence round); 1 gives each column its own row.
    const std::int32_t row_stride =
        (table_rows.ne[0] > 1 && table_rows.ne[0] == tokens) ? 1 : 0;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(kv_heads),
                    static_cast<unsigned>(chunks));
    sparse_attention_chunk_int8_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const std::uint8_t*>(cache.k_pages.data),
        static_cast<const std::uint8_t*>(cache.v_pages.data),
        static_cast<const std::uint8_t*>(cache.k_scale_pages.data),
        static_cast<const std::uint8_t*>(cache.v_scale_pages.data),
        static_cast<const std::int32_t*>(selection.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
        static_cast<const std::int32_t*>(table_rows.data), row_stride, rows, tokens, heads, kv_heads, chunks,
        scale, static_cast<float*>(part_m.data), static_cast<float*>(part_l.data),
        static_cast<float*>(part_acc.data));
    const dim3 merge_grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    sparse_attention_merge_kernel<<<merge_grid, kThreads, 0, stream>>>(
        static_cast<const float*>(part_m.data), static_cast<const float*>(part_l.data),
        static_cast<const float*>(part_acc.data), heads, chunks, kv_heads, tokens,
        static_cast<__nv_bfloat16*>(out.data));
}
} // namespace ninfer::ops::detail

namespace ninfer::ops::detail {

void sparse_attention_prompt_launch(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                                    const Tensor& selection, const Tensor& positions,
                                    const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                                    std::int32_t tokens, std::int32_t heads,
                                    std::int32_t kv_heads, float scale, Tensor& out,
                                    cudaStream_t stream, bool use_mma) {
    const std::int32_t rows  = selection.ne[0];
    const std::int32_t row_stride =
        (table_rows.ne[0] > 1 && table_rows.ne[0] == tokens) ? 1 : 0;
    const std::int32_t group = heads / kv_heads;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(kv_heads));
    const auto launch = [&]<int kGroup, bool kMma>() {
        const std::size_t smem = static_cast<std::size_t>(kGroup) * kChunkHeadDim * sizeof(float) +
                                 static_cast<std::size_t>(kGroup) *
                                     static_cast<std::size_t>(rows) * sizeof(float) +
                                 static_cast<std::size_t>(rows) * sizeof(std::int64_t) +
                                 static_cast<std::size_t>((rows + 15) & ~15) +
                                 (kMma ? 2 * 16 * kChunkHeadDim * sizeof(__half) : 0);
        cudaFuncSetAttribute(sparse_attention_prompt_kernel<kGroup, kMma>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
        sparse_attention_prompt_kernel<kGroup, kMma><<<grid, kChunkThreads, smem, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(new_k.data),
            static_cast<const __nv_bfloat16*>(new_v.data),
            static_cast<const std::int32_t*>(selection.data),
            static_cast<const std::int32_t*>(positions.data),
            static_cast<const __nv_bfloat16*>(cache.k_pages.data),
            static_cast<const __half*>(cache.v_pages.data),
            static_cast<const std::int32_t*>(cache.block_tables.data), cache.block_tables.ne[0],
            static_cast<const std::int32_t*>(table_rows.data), row_stride, rows, tokens, heads, kv_heads, scale,
            static_cast<__nv_bfloat16*>(out.data));
    };
    const auto dispatch = [&]<int kGroup>() {
        if (use_mma) { launch.template operator()<kGroup, true>(); }
        else { launch.template operator()<kGroup, false>(); }
    };
    if (group == 1) { dispatch.template operator()<1>(); }
    else if (group == 2) { dispatch.template operator()<2>(); }
    else if (group == 4) { dispatch.template operator()<4>(); }
    else if (group == 6) { dispatch.template operator()<6>(); }
    else if (group == 8) { dispatch.template operator()<8>(); }
}

} // namespace ninfer::ops::detail
