#pragma once

#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void kv_cache_append_launch(const Tensor& new_k, const Tensor& new_v, const Tensor& positions,
                            const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                            std::int32_t width, std::int32_t kv_heads, std::int32_t tokens,
                            cudaStream_t stream);

void sparse_attention_launch(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                             const Tensor& selection, const Tensor& positions,
                             const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                             std::int32_t width, std::int32_t heads, std::int32_t kv_heads,
                             std::int32_t tokens, float scale, Tensor& out, cudaStream_t stream);

// Chunked path for the bf16 cache with a 256-wide head: per (token, KV head, chunk) partials in
// `part_m`/`part_l` ([tokens, kv_heads, chunks, 16]) and `part_acc` (same, then 256 floats each).
// Single-pass prompt attention: one block per (query, KV head), no split-K scratch, no merge.
void sparse_attention_prompt_launch(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                                    const Tensor& selection, const Tensor& positions,
                                    const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                                    std::int32_t tokens, std::int32_t heads,
                                    std::int32_t kv_heads, float scale, Tensor& out,
                                    cudaStream_t stream, bool use_mma = false);

void sparse_attention_chunk_launch(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                                   const Tensor& selection, const Tensor& positions,
                                   const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                                   std::int32_t tokens, std::int32_t heads,
                                   std::int32_t kv_heads, std::int32_t chunks, float scale,
                                   Tensor& part_m, Tensor& part_l, Tensor& part_acc, Tensor& out,
                                   cudaStream_t stream);

// Chunked path for the int8-group64 cache: the same partial layout, every cell decoded from the
// appended paged cache.
void sparse_attention_chunk_quant_launch(const Tensor& q, const Tensor& selection,
                                        const Tensor& positions, const PagedKVBatchLayerView& cache,
                                        const Tensor& table_rows, std::int32_t tokens,
                                        std::int32_t heads, std::int32_t kv_heads,
                                        std::int32_t chunks, float scale, Tensor& part_m,
                                        Tensor& part_l, Tensor& part_acc, Tensor& out,
                                        cudaStream_t stream);
void sparse_attention_chunk_int8_launch(const Tensor& q, const PagedKVBatchLayerView& cache,
                                        const Tensor& selection, const Tensor& positions,
                                        const Tensor& table_rows, std::int32_t tokens,
                                        std::int32_t heads, std::int32_t kv_heads,
                                        std::int32_t chunks, float scale, Tensor& part_m,
                                        Tensor& part_l, Tensor& part_acc, Tensor& out,
                                        cudaStream_t stream);

// Split path for the quantized cache (fp8/int8, 256-wide head): one block per (token, head,
// row split); partials in `part_m`/`part_l` ([tokens, heads, splits]) and `part_acc`
// (same, then `width` floats each).
void sparse_attention_quant_split_launch(const Tensor& q, const Tensor& new_k,
                                         const Tensor& new_v, const Tensor& selection,
                                         const Tensor& positions,
                                         const PagedKVBatchLayerView& cache,
                                         const Tensor& table_rows, std::int32_t width,
                                         std::int32_t heads, std::int32_t kv_heads,
                                         std::int32_t tokens, std::int32_t splits, float scale,
                                         Tensor& part_m, Tensor& part_l, Tensor& part_acc,
                                         Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail