#include "ops/launcher/indexer.h"

#include "ops/kernel/indexer.cuh"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kBlock = 256;

std::int32_t ceil_div(std::int32_t value, std::int32_t divisor) {
    return (value + divisor - 1) / divisor;
}

} // namespace

void indexer_cos_sin_launch(const Tensor& positions, float theta, std::int32_t rotary, Tensor& cos,
                            Tensor& sin, cudaStream_t stream) {
    const std::int32_t tokens = positions.ne[0];
    indexer_cos_sin_kernel<<<tokens, rotary / 2, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data), static_cast<float*>(cos.data),
        static_cast<float*>(sin.data), rotary, tokens, theta);
}

void indexer_copy_columns_launch(const Tensor& src, std::int32_t src_offset, std::int32_t columns,
                                 Tensor& dst, std::int32_t dst_offset, cudaStream_t stream) {
    const std::int32_t channels = src.ne[0];
    const std::int64_t elements = static_cast<std::int64_t>(channels) * columns;
    indexer_copy_columns_kernel<<<static_cast<std::int32_t>(ceil_div(
                                      static_cast<std::int32_t>(elements), kBlock)),
                                  kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src.data), src_offset, columns,
        static_cast<__nv_bfloat16*>(dst.data), dst_offset, channels, src.ne[1], dst.ne[1],
        elements);
}

void indexer_copy_columns_f32_launch(const Tensor& src, std::int32_t src_offset,
                                     std::int32_t columns, Tensor& dst, std::int32_t dst_offset,
                                     cudaStream_t stream) {
    const std::int32_t channels = src.ne[0];
    const std::int64_t total    = static_cast<std::int64_t>(columns) * channels;
    if (total == 0) { return; }
    constexpr int kThreads = 256;
    const int blocks       = static_cast<int>((total + kThreads - 1) / kThreads);
    indexer_copy_columns_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<const float*>(src.data), src_offset, static_cast<float*>(dst.data), dst_offset,
        columns, channels);
}
void indexer_group_mean_launch(const Tensor& x, std::int32_t group, Tensor& out,
                               cudaStream_t stream) {
    const std::int32_t groups = out.ne[1];
    indexer_group_mean_kernel<<<groups, x.ne[0], 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), x.ne[0],
        group, groups);
}

void indexer_rope_apply_launch(const Tensor& x, std::int32_t rotate, std::int32_t rotary,
                               const Tensor& cos, const Tensor& sin, Tensor& out,
                               cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    const std::int32_t half   = rotary / 2;
    const std::int64_t total  = static_cast<std::int64_t>(x.ne[0]) * tokens;
    cudaMemcpyAsync(out.data, x.data, static_cast<std::size_t>(total) * sizeof(std::uint16_t),
                    cudaMemcpyDeviceToDevice, stream);
    const dim3 grid(static_cast<unsigned>(ceil_div(half, kBlock)), static_cast<unsigned>(tokens));
    indexer_rope_apply_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const float*>(cos.data),
        static_cast<const float*>(sin.data), static_cast<__nv_bfloat16*>(out.data), rotate, half,
        tokens);
}

void indexer_scores_launch(const Tensor& q, const Tensor& k, Tensor& scores, std::int32_t heads,
                           std::int32_t head_dim, std::int32_t tokens, std::int32_t groups,
                           float scale, cudaStream_t stream, const std::int32_t* groups_step,
                           std::int32_t grid_groups, std::int32_t group_offset,
                           std::int32_t column_stride) {
    const auto* q_data = static_cast<const __nv_bfloat16*>(q.data);
    const auto* k_data = static_cast<const __nv_bfloat16*>(k.data);
    // `tokens >= 8` used to keep a decode round (one column) on the fallback, which launches one
    // block per group with a single thread each - 617 blocks of one thread for a decode step against
    // 20 blocks of 256 here. The tiled path needs only that a tile fits in shared memory, and the
    // per-token guard inside the kernel already handles a partial tile.
    if (head_dim == kScoresHeadDim && heads > 0 && heads <= kScoresMaxHeads && tokens >= 1 &&
        groups >= 8 &&
        (static_cast<std::size_t>(heads) + 1) * kScoresTile * kScoresHeadDim *
                sizeof(__nv_bfloat16) <=
            48 * 1024) {
        const std::size_t smem_bytes =
            (static_cast<std::size_t>(heads) + 1) * kScoresTile * kScoresHeadDim *
            sizeof(__nv_bfloat16);
        const std::int32_t span = grid_groups > 0 ? grid_groups : groups;
        const dim3 grid(static_cast<unsigned>((tokens + kScoresTile - 1) / kScoresTile),
                        static_cast<unsigned>((span + kScoresTile - 1) / kScoresTile));
        indexer_scores_tiled_kernel<<<grid, 256, smem_bytes, stream>>>(
            q_data, k_data, static_cast<float*>(scores.data), heads, tokens, groups, scale,
            groups_step, group_offset);
        return;
    }
    const dim3 grid(static_cast<unsigned>(groups), static_cast<unsigned>(tokens));
    indexer_scores_kernel<<<grid, 1, 0, stream>>>(
        q_data, k_data, static_cast<float*>(scores.data), heads, head_dim, tokens, groups, scale,
        group_offset, groups_step, column_stride > 0 ? column_stride : groups);
}

void indexer_topk_launch(const Tensor& scores, std::int32_t k, Tensor& selection,
                         cudaStream_t stream) {
    const std::int32_t tokens = scores.ne[1];
    indexer_topk_kernel<<<tokens, kBlock, 0, stream>>>(
        static_cast<const float*>(scores.data), scores.ne[0], tokens, k,
        static_cast<std::int32_t*>(selection.data));
}

void indexer_group_mean_f32_launch(const Tensor& x, std::int32_t group, Tensor& out,
                                   cudaStream_t stream) {
    const std::int32_t channels = x.ne[0];
    const std::int32_t groups   = out.ne[1];
    indexer_group_mean_f32_kernel<<<groups, channels, 0, stream>>>(
        static_cast<const float*>(x.data), static_cast<float*>(out.data), channels, group, groups);
}

void indexer_group_first_launch(const Tensor& x, std::int32_t group, Tensor& out,
                                cudaStream_t stream) {
    const std::int32_t channels = x.ne[0];
    const std::int32_t groups   = out.ne[1];
    const dim3 grid(static_cast<unsigned>(groups));
    indexer_group_first_f32_kernel<<<grid, static_cast<unsigned>(channels), 0, stream>>>(
        static_cast<const float*>(x.data), static_cast<float*>(out.data), channels, group, groups);
}

void indexer_norm_rope_launch(const Tensor& x, const Tensor& weight, const Tensor& cos,
                              const Tensor& sin, std::int32_t heads, std::int32_t head_dim,
                              std::int32_t rotary, float eps, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(heads));
    indexer_norm_rope_kernel<<<grid, head_dim, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const float*>(cos.data), static_cast<const float*>(sin.data),
        static_cast<__nv_bfloat16*>(out.data), head_dim, rotary, tokens, eps);
}

void indexer_topk_masked_launch(const Tensor& scores, const Tensor& positions, std::int32_t ratio,
                                std::int32_t k, Tensor& selection, cudaStream_t stream,
                                const std::int32_t* groups_step, std::int32_t group_offset,
                                std::int32_t column_stride) {
    const std::int32_t tokens = scores.ne[1];
    // The selection scans the whole pool inside one block per column, and a decode round has one
    // column: the block's thread count, not its grid, is what bounds that scan. A wide round has one
    // block per column already, so it keeps the narrow block.
    const std::int32_t threads = tokens <= 4 ? std::int32_t{1024} : kBlock;
    indexer_topk_masked_radix_kernel<<<tokens, threads, 0, stream>>>(
        static_cast<const float*>(scores.data), static_cast<const std::int32_t*>(positions.data),
        ratio, scores.ne[0], tokens, k, static_cast<std::int32_t*>(selection.data), groups_step,
        group_offset, column_stride > 0 ? column_stride : scores.ne[0]);
}

void indexer_gather_selected_launch(const Tensor& scores, const Tensor& selection,
                                    std::int32_t group_offset, Tensor& values,
                                    cudaStream_t stream, std::int32_t column_stride) {
    const std::int32_t tokens = scores.ne[1];
    const std::int32_t k      = selection.ne[0];
    indexer_gather_selected_kernel<<<tokens, kBlock, 0, stream>>>(
        static_cast<const float*>(scores.data), static_cast<const std::int32_t*>(selection.data),
        scores.ne[0], k, group_offset, static_cast<float*>(values.data),
        column_stride > 0 ? column_stride : scores.ne[0]);
}

void indexer_topk_merge_launch(const Tensor& a_indices, const Tensor& a_values,
                               const Tensor& b_indices, const Tensor& b_values, std::int32_t k,
                               Tensor& out_indices, Tensor& out_values, cudaStream_t stream) {
    const std::int32_t tokens = a_indices.ne[1];
    indexer_topk_merge_kernel<<<tokens, 1, 0, stream>>>(
        static_cast<const std::int32_t*>(a_indices.data), static_cast<const float*>(a_values.data),
        static_cast<const std::int32_t*>(b_indices.data), static_cast<const float*>(b_values.data),
        k, static_cast<std::int32_t*>(out_indices.data), static_cast<float*>(out_values.data));
}

void indexer_selection_launch(const Tensor& pools, const Tensor& positions, std::int32_t ratio,
                              std::int32_t budget, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = out.ne[1];
    indexer_selection_kernel<<<tokens, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(pools.data), static_cast<const std::int32_t*>(positions.data),
        ratio, budget, out.ne[0], static_cast<std::int32_t*>(out.data));
}
} // namespace ninfer::ops::detail