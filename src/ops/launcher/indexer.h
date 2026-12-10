#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void indexer_cos_sin_launch(const Tensor& positions, float theta, std::int32_t rotary, Tensor& cos,
                            Tensor& sin, cudaStream_t stream);

void indexer_copy_columns_f32_launch(const Tensor& src, std::int32_t src_offset,
                                     std::int32_t columns, Tensor& dst, std::int32_t dst_offset,
                                     cudaStream_t stream);

void indexer_copy_columns_launch(const Tensor& src, std::int32_t src_offset, std::int32_t columns,
                                 Tensor& dst, std::int32_t dst_offset, cudaStream_t stream);

void indexer_group_mean_launch(const Tensor& x, std::int32_t group, Tensor& out,
                               cudaStream_t stream);

void indexer_rope_apply_launch(const Tensor& x, std::int32_t rotate, std::int32_t rotary,
                               const Tensor& cos, const Tensor& sin, Tensor& out,
                               cudaStream_t stream);

void indexer_scores_launch(const Tensor& q, const Tensor& k, Tensor& scores, std::int32_t heads,
                           std::int32_t head_dim, std::int32_t tokens, std::int32_t groups,
                           float scale, cudaStream_t stream,
                           const std::int32_t* groups_step = nullptr,
                           std::int32_t grid_groups = 0);

void indexer_topk_launch(const Tensor& scores, std::int32_t k, Tensor& selection,
                         cudaStream_t stream);

void indexer_group_mean_f32_launch(const Tensor& x, std::int32_t group, Tensor& out,
                                   cudaStream_t stream);

void indexer_group_first_launch(const Tensor& x, std::int32_t group, Tensor& out,
                                cudaStream_t stream);

void indexer_norm_rope_launch(const Tensor& x, const Tensor& weight, const Tensor& cos,
                              const Tensor& sin, std::int32_t heads, std::int32_t head_dim,
                              std::int32_t rotary, float eps, Tensor& out, cudaStream_t stream);

void indexer_topk_masked_launch(const Tensor& scores, const Tensor& positions, std::int32_t ratio,
                                std::int32_t k, Tensor& selection, cudaStream_t stream,
                                const std::int32_t* groups_step = nullptr);

void indexer_selection_launch(const Tensor& pools, const Tensor& positions, std::int32_t ratio,
                              std::int32_t budget, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail