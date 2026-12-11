#include "ninfer/ops/indexer.h"

#include "ops/launcher/indexer.h"

#include "core/device.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require_bf16(const Tensor& tensor, const char* label) {
    if (tensor.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(label) + " must be bf16");
    }
}

void require_f32(const Tensor& tensor, const char* label) {
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(std::string(label) + " must be f32");
    }
}

} // namespace

void indexer_cos_sin(const Tensor& positions, float theta, std::int32_t rotary, Tensor& cos,
                     Tensor& sin, cudaStream_t stream) {
    if (positions.dtype != DType::I32 || positions.ne[1] != 1) {
        throw std::invalid_argument("indexer_cos_sin: positions must be i32 [tokens]");
    }
    if (rotary <= 0 || (rotary % 2) != 0) {
        throw std::invalid_argument("indexer_cos_sin: rotary must be even and positive");
    }
    require_f32(cos, "indexer_cos_sin cos");
    require_f32(sin, "indexer_cos_sin sin");
    if (cos.ne[0] != rotary || cos.ne[1] != positions.ne[0] || sin.ne[0] != cos.ne[0] ||
        sin.ne[1] != cos.ne[1]) {
        throw std::invalid_argument("indexer_cos_sin: cos/sin must be f32 [rotary, tokens]");
    }
    detail::indexer_cos_sin_launch(positions, theta, rotary, cos, sin, stream);
}

void indexer_copy_columns(const Tensor& src, std::int32_t src_offset, std::int32_t columns,
                          Tensor& dst, std::int32_t dst_offset, cudaStream_t stream) {
    if (src.dtype != dst.dtype || (src.dtype != DType::BF16 && src.dtype != DType::FP32)) {
        throw std::invalid_argument("indexer_copy_columns: src and dst must share bf16 or f32");
    }
    if (src.ne[0] != dst.ne[0] || src_offset < 0 || columns < 0 || src_offset + columns > src.ne[1] ||
        dst_offset < 0 || dst_offset + columns > dst.ne[1]) {
        throw std::invalid_argument("indexer_copy_columns: shape or range mismatch");
    }
    if (src.dtype == DType::FP32) {
        // Batched: one kernel instead of one memcpy per column (the FP32 key cache is copied every
        // full-attention layer of every chunk, so a per-column loop is tens of thousands of copies).
        detail::indexer_copy_columns_f32_launch(src, src_offset, columns, dst, dst_offset, stream);
        return;
    }
    detail::indexer_copy_columns_launch(src, src_offset, columns, dst, dst_offset, stream);
}

void indexer_group_mean(const Tensor& x, std::int32_t group, Tensor& out, cudaStream_t stream) {
    require_bf16(x, "indexer_group_mean x");
    require_bf16(out, "indexer_group_mean out");
    if (group <= 0 || x.ne[1] % group != 0 || out.ne[0] != x.ne[0] || out.ne[1] != x.ne[1] / group) {
        throw std::invalid_argument("indexer_group_mean: shape mismatch");
    }
    detail::indexer_group_mean_launch(x, group, out, stream);
}

void indexer_rope_apply(const Tensor& x, std::int32_t rotate, std::int32_t rotary,
                        const Tensor& cos, const Tensor& sin, Tensor& out, cudaStream_t stream) {
    require_bf16(x, "indexer_rope_apply x");
    require_bf16(out, "indexer_rope_apply out");
    require_f32(cos, "indexer_rope_apply cos");
    require_f32(sin, "indexer_rope_apply sin");
    if (rotate <= 0 || rotary <= 0 || rotary > rotate || (rotary % 2) != 0 ||
        x.ne[0] % rotate != 0 || out.ne[0] != x.ne[0] || out.ne[1] != x.ne[1] ||
        cos.ne[0] != rotary || cos.ne[1] != x.ne[1] || sin.ne[0] != cos.ne[0] ||
        sin.ne[1] != cos.ne[1]) {
        throw std::invalid_argument("indexer_rope_apply: shape mismatch");
    }
    detail::indexer_rope_apply_launch(x, rotate, rotary, cos, sin, out, stream);
}

void indexer_scores(const Tensor& q, const Tensor& k, Tensor& scores, std::int32_t heads,
                    std::int32_t head_dim, float scale, cudaStream_t stream,
                    const std::int32_t* groups_step, std::int32_t grid_groups,
                    std::int32_t group_offset, std::int32_t column_stride) {
    require_bf16(q, "indexer_scores q");
    require_bf16(k, "indexer_scores k");
    require_f32(scores, "indexer_scores scores");
    const std::int32_t tokens = q.ne[1];
    const std::int32_t groups = k.ne[1];
    if (heads <= 0 || head_dim <= 0 || q.ne[0] != heads * head_dim || k.ne[0] != head_dim ||
        scores.ne[0] != groups || scores.ne[1] != tokens) {
        throw std::invalid_argument("indexer_scores: shape mismatch");
    }
    detail::indexer_scores_launch(q, k, scores, heads, head_dim, tokens, groups, scale, stream,
                                  groups_step, grid_groups, group_offset, column_stride);
}

void indexer_topk(const Tensor& scores, std::int32_t k, Tensor& selection, cudaStream_t stream) {
    require_f32(scores, "indexer_topk scores");
    if (selection.dtype != DType::I32 || k <= 0 || k > scores.ne[0] || selection.ne[0] != k ||
        selection.ne[1] != scores.ne[1]) {
        throw std::invalid_argument("indexer_topk: selection must be i32 [k, tokens]");
    }
    detail::indexer_topk_launch(scores, k, selection, stream);
}

void indexer_group_mean_f32(const Tensor& x, std::int32_t group, Tensor& out,
                            cudaStream_t stream) {
    require_f32(x, "indexer_group_mean_f32 x");
    require_f32(out, "indexer_group_mean_f32 out");
    if (group <= 0 || x.ne[1] % group != 0 || out.ne[0] != x.ne[0] ||
        out.ne[1] != x.ne[1] / group) {
        throw std::invalid_argument("indexer_group_mean_f32: shape mismatch");
    }
    detail::indexer_group_mean_f32_launch(x, group, out, stream);
}

void indexer_group_first(const Tensor& x, std::int32_t group, Tensor& out, cudaStream_t stream) {
    require_f32(x, "indexer_group_first x");
    require_f32(out, "indexer_group_first out");
    if (group <= 0 || x.ne[1] % group != 0 || out.ne[0] != x.ne[0] || out.ne[1] != x.ne[1] / group) {
        throw std::invalid_argument("indexer_group_first: shape mismatch");
    }
    detail::indexer_group_first_launch(x, group, out, stream);
}

void indexer_norm_rope(const Tensor& x, const Tensor& weight, const Tensor& cos,
                       const Tensor& sin, std::int32_t heads, std::int32_t rotary, float eps,
                       Tensor& out, cudaStream_t stream) {
    require_bf16(x, "indexer_norm_rope x");
    require_bf16(weight, "indexer_norm_rope weight");
    require_bf16(out, "indexer_norm_rope out");
    require_f32(cos, "indexer_norm_rope cos");
    require_f32(sin, "indexer_norm_rope sin");
    const std::int32_t head_dim = weight.ne[0];
    const std::int32_t tokens   = x.ne[1];
    if (heads <= 0 || head_dim <= 0 || x.ne[0] != heads * head_dim || out.ne[0] != x.ne[0] ||
        out.ne[1] != tokens || rotary <= 0 || rotary > head_dim || (rotary % 2) != 0 ||
        cos.ne[0] != rotary || cos.ne[1] != tokens || sin.ne[0] != cos.ne[0] ||
        sin.ne[1] != cos.ne[1] || !(eps > 0.0f)) {
        throw std::invalid_argument("indexer_norm_rope: shape mismatch");
    }
    detail::indexer_norm_rope_launch(x, weight, cos, sin, heads, head_dim, rotary, eps, out,
                                     stream);
}

void indexer_topk_masked(const Tensor& scores, const Tensor& positions, std::int32_t ratio,
                         std::int32_t k, Tensor& selection, cudaStream_t stream,
                         const std::int32_t* groups_step, std::int32_t group_offset,
                         std::int32_t column_stride) {
    require_f32(scores, "indexer_topk_masked scores");
    if (positions.dtype != DType::I32 || selection.dtype != DType::I32) {
        throw std::invalid_argument("indexer_topk_masked: positions/selection must be i32");
    }
    if (ratio <= 0 || positions.ne[0] != scores.ne[1] || k <= 0 || k > scores.ne[0] ||
        selection.ne[0] != k || selection.ne[1] != scores.ne[1]) {
        throw std::invalid_argument("indexer_topk_masked: shape mismatch");
    }
    detail::indexer_topk_masked_launch(scores, positions, ratio, k, selection, stream, groups_step,
                                     group_offset, column_stride);
}

void indexer_gather_selected(const Tensor& scores, const Tensor& selection,
                             std::int32_t group_offset, Tensor& values, cudaStream_t stream,
                             std::int32_t column_stride) {
    require_f32(scores, "indexer_gather_selected scores");
    if (selection.dtype != DType::I32 || values.dtype != DType::FP32) {
        throw std::invalid_argument("indexer_gather_selected: selection/values must be i32/f32");
    }
    if (scores.ne[1] != selection.ne[1] || selection.ne[0] != values.ne[0] ||
        selection.ne[1] != values.ne[1]) {
        throw std::invalid_argument("indexer_gather_selected: shape mismatch");
    }
    detail::indexer_gather_selected_launch(scores, selection, group_offset, values, stream,
                                           column_stride);
}

void indexer_topk_merge(const Tensor& a_indices, const Tensor& a_values, const Tensor& b_indices,
                        const Tensor& b_values, std::int32_t k, Tensor& out_indices,
                        Tensor& out_values, cudaStream_t stream) {
    if (a_indices.dtype != DType::I32 || b_indices.dtype != DType::I32 ||
        out_indices.dtype != DType::I32 || a_values.dtype != DType::FP32 ||
        b_values.dtype != DType::FP32 || out_values.dtype != DType::FP32) {
        throw std::invalid_argument("indexer_topk_merge: indices/values dtype mismatch");
    }
    if (k <= 0 || a_indices.ne[0] != k || b_indices.ne[0] != k || out_indices.ne[0] != k ||
        a_indices.ne[1] != b_indices.ne[1] || a_indices.ne[1] != out_indices.ne[1]) {
        throw std::invalid_argument("indexer_topk_merge: shape mismatch");
    }
    detail::indexer_topk_merge_launch(a_indices, a_values, b_indices, b_values, k, out_indices,
                                      out_values, stream);
}
void indexer_selection(const Tensor& pools, const Tensor& positions, std::int32_t ratio,
                       std::int32_t budget, Tensor& out, cudaStream_t stream) {
    if (pools.dtype != DType::I32 || positions.dtype != DType::I32 || out.dtype != DType::I32) {
        throw std::invalid_argument("indexer_selection: pools/positions/out must be i32");
    }
    if (ratio <= 0 || budget <= 0 || pools.ne[0] != budget || pools.ne[1] != positions.ne[0] ||
        out.ne[1] != positions.ne[0] || out.ne[0] < budget + ratio) {
        throw std::invalid_argument("indexer_selection: shape mismatch");
    }
    detail::indexer_selection_launch(pools, positions, ratio, budget, out, stream);
}
} // namespace ninfer::ops