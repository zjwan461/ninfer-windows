#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// QSA indexer support ops. Token-major tensors: element (channel, index) lives at
// index*channels + channel, i.e. ne[0] is the fastest (channel) extent and ne[1] the columns.

// cos/sin tables for `tokens` positions: [rotary, tokens] FP32, with the two halves of `rotary`
// holding identical values (the reference pools (k, cos, sin) and rotates by the pooled cos/sin).
void indexer_cos_sin(const Tensor& positions, float theta, std::int32_t rotary, Tensor& cos,
                     Tensor& sin, cudaStream_t stream);

// Copies `columns` consecutive columns of `src` starting at `src_offset` into `dst` at
// `dst_offset`; every channel of `src` is copied.
void indexer_copy_columns(const Tensor& src, std::int32_t src_offset, std::int32_t columns,
                          Tensor& dst, std::int32_t dst_offset, cudaStream_t stream);

// out[channel, g] = mean of `group` consecutive columns of x starting at g*group.
void indexer_group_mean(const Tensor& x, std::int32_t group, Tensor& out, cudaStream_t stream);

// Rotary embedding with explicit cos/sin tables. Each contiguous `rotate` block of x is rotated on
// its first `rotary` channels (partial rotary); channels past `rotary` inside a block are copied.
void indexer_rope_apply(const Tensor& x, std::int32_t rotate, std::int32_t rotary,
                        const Tensor& cos, const Tensor& sin, Tensor& out, cudaStream_t stream);

// scores[g, t] = relu(sum over heads and channels of q[head*head_dim+c, t] * k[c, g]) * scale,
// q is [heads*head_dim, tokens] FP32-computable BF16 input, k is [head_dim, groups] BF16.
// `groups_step` is device memory holding the live pool count; `grid_groups` is the capacity the grid
// was sized for, so the launch shape does not follow the request. Both are optional - a caller that
// passes neither gets the count from the score tensor's shape.
void indexer_scores(const Tensor& q, const Tensor& k, Tensor& scores, std::int32_t heads,
                    std::int32_t head_dim, float scale, cudaStream_t stream,
                    const std::int32_t* groups_step = nullptr, std::int32_t grid_groups = 0,
                    std::int32_t group_offset = 0, std::int32_t column_stride = 0);

// Per column (query) top-k selection over the rows (groups) of `scores` [groups, tokens] FP32.
// selection is I32 [k, tokens] holding the selected row indices, ordered by descending value except
// where values tie.
void indexer_topk(const Tensor& scores, std::int32_t k, Tensor& selection, cudaStream_t stream);

// FP32 group mean for cos/sin tables.
void indexer_group_mean_f32(const Tensor& x, std::int32_t group, Tensor& out,
                            cudaStream_t stream);

// Copies the first element of every `group` columns (the group-start token's cos/sin).
void indexer_group_first(const Tensor& x, std::int32_t group, Tensor& out, cudaStream_t stream);

// Unit-offset RMSNorm over each `head_dim` head followed by partial rope on the first `rotary`
// channels of every head. x/out are [heads*head_dim, tokens] BF16, weight is [head_dim] BF16,
// cos/sin are [rotary, tokens] FP32.
void indexer_norm_rope(const Tensor& x, const Tensor& weight, const Tensor& cos,
                       const Tensor& sin, std::int32_t heads, std::int32_t rotary, float eps,
                       Tensor& out, cudaStream_t stream);

// Per-column top-k over pools complete at the query's absolute `positions[token]`; selection is
// I32 [k, tokens] with -1 padding. `scores` may hold a *slice* of the pool, in which case
// `group_offset` is the absolute index of its first row and the selection indices stay absolute.
void indexer_topk_masked(const Tensor& scores, const Tensor& positions, std::int32_t ratio,
                         std::int32_t k, Tensor& selection, cudaStream_t stream,
                         const std::int32_t* groups_step = nullptr, std::int32_t group_offset = 0,
                         std::int32_t column_stride = 0);

// values[r, t] = scores[selection[r, t] - group_offset, t], or -inf where selection is negative or
// outside the slice. Recovers the scores of a slice's candidates so two selections can be merged.
void indexer_gather_selected(const Tensor& scores, const Tensor& selection, std::int32_t group_offset,
                             Tensor& values, cudaStream_t stream, std::int32_t column_stride = 0);

// Merges two per-column candidate lists into the best `k` of their union: `a`/`b` are I32 [k, tokens]
// selections with their FP32 [k, tokens] scores, negative entries meaning "empty". The output keeps
// descending value order and resolves ties to the lower pool index, matching indexer_topk_masked.
void indexer_topk_merge(const Tensor& a_indices, const Tensor& a_values, const Tensor& b_indices,
                        const Tensor& b_values, std::int32_t k, Tensor& out_indices,
                        Tensor& out_values, cudaStream_t stream);

// Expands the per-query pool selection into physical token indices: every selected pool
// (`rank < budget`, value >= 0) contributes its `ratio` tokens, the incomplete pool of the
// query's own position contributes the tokens `last_complete*ratio .. position`, and the rest of
// `out` is -1. `pools` is I32 [budget, tokens], `out` is I32 [budget + ratio, tokens].
void indexer_selection(const Tensor& pools, const Tensor& positions, std::int32_t ratio,
                       std::int32_t budget, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
