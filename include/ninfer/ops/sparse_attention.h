#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/attention_geometry.h"

#include <cuda_runtime_api.h>

namespace ninfer::ops {

/**
 * Append one chunk of BF16 K/V rows into a paged BF16 cache.
 *
 * new_k/new_v are contiguous BF16 [head_dim, kv_heads, tokens] chunk-local planes; positions is
 * contiguous device I32 [tokens] holding each token's absolute cache position. Every addressed
 * cache row is overwritten with the chunk row; the block table must map every touched page.
 */
void kv_cache_append(const Tensor& new_k, const Tensor& new_v, const Tensor& positions,
                     const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                     cudaStream_t stream);

/**
 * Causal attention restricted to the per-query token selection of the QSA indexer.
 *
 * q is contiguous BF16 [head_dim, heads, tokens]; new_k/new_v are contiguous BF16
 * [head_dim, kv_heads, tokens] with positions the absolute cache positions of those tokens.
 * selection is contiguous device I32 [rows, tokens] where row r for query t holds an absolute
 * token position in [0, position[t]] or -1 for an unused slot; rows are the indexer's budget
 * plus tail. The op first appends the chunk rows into the BF16 paged cache, then attends over
 * exactly the selected positions: positions belonging to the current chunk are read from new_k/
 * new_v, older positions from the cache. Selection positions must not exceed the query position.
 * q/out, new_k/new_v, cache planes, positions, selection and workspace do not overlap; out is
 * contiguous BF16 [head_dim, heads, tokens] and is completely overwritten (zero when a query
 * selected nothing).
 *
 * The weight of every selected position is exp(scale * q·k - max) within its own query's set,
 * normalized by the sum over the same set; -1 slots contribute nothing.
 */
// Split-K partials. `scratch` is optional, caller-owned and must live as long as the call: a
// captured graph bakes these addresses, so a caller that captures must supply it and size it for the
// widest call it will make (`sparse_attention_scratch_bytes`). Without it the buffer is carved from
// `workspace`, which is fine eagerly and cannot be captured.
struct SparseAttentionScratch {
    float* partials = nullptr;  // [slots] for m, [slots] for l, [slots * head_dim] for acc
    std::size_t bytes = 0;
};

// Bytes the split-K partials need for a call with this geometry and selection width. One allocation
// serves every call that fits it.
[[nodiscard]] std::size_t sparse_attention_scratch_bytes(std::int32_t rows, std::int32_t tokens,
                                                         std::int32_t kv_heads,
                                                         std::int32_t head_dim);

void sparse_attention(const Tensor& q, const Tensor& new_k, const Tensor& new_v,
                      const Tensor& selection, const Tensor& positions,
                      AttentionHeadGeometry geometry, float scale,
                      const PagedKVBatchLayerView& cache, const Tensor& table_rows,
                      WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                      const SparseAttentionScratch* scratch = nullptr);

} // namespace ninfer::ops