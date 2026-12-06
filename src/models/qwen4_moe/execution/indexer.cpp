#include "models/qwen4_moe/execution/indexer.h"

#include "ninfer/ops/indexer.h"
#include "ninfer/ops/linear.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4_moe::execution {

namespace {

Tensor make_columns(WorkspaceArena& workspace, DType dtype, std::int32_t channels,
                     std::int32_t columns) {
    return workspace::matrix(workspace, dtype, channels, columns);
}

} // namespace

IndexerSequence make_indexer_sequence(const QsaConfig& qsa, std::int32_t max_groups,
                                      std::int32_t full_layers, std::int32_t rotary) {
    if (qsa.head_dim <= 0 || max_groups < 0 || full_layers < 0 || rotary <= 0) {
        throw std::invalid_argument("make_indexer_sequence: invalid geometry");
    }
    IndexerSequence sequence;
    sequence.layers.resize(static_cast<std::size_t>(full_layers));
    const std::size_t key_bytes =
        static_cast<std::size_t>(qsa.head_dim) * static_cast<std::size_t>(max_groups) * 2;
    const std::size_t tail_columns = static_cast<std::size_t>(qsa.group_size);
    for (auto& layer : sequence.layers) {
        layer.capacity_groups = max_groups;
        layer.groups          = 0;
        if (max_groups > 0) { layer.keys = DeviceBuffer(key_bytes); }
        layer.tail_k          = DeviceBuffer(static_cast<std::size_t>(qsa.head_dim) * tail_columns * 2);
        layer.tail_cos        = DeviceBuffer(static_cast<std::size_t>(rotary) * tail_columns * 4);
        layer.tail_sin        = DeviceBuffer(static_cast<std::size_t>(rotary) * tail_columns * 4);
        layer.tail            = 0;
    }
    return sequence;
}

void indexer_prefill(const IndexerParameters& parameters, const QsaConfig& qsa, float theta,
                     std::int32_t rotary, float eps, const Tensor& hidden, const Tensor& positions,
                     IndexerLayerCache& cache, Tensor& selection, WorkspaceArena& workspace,
                     cudaStream_t stream) {
    const std::int32_t tokens = hidden.ne[1];
    const std::int32_t ratio  = qsa.group_size;
    if (tokens <= 0 || ratio <= 0) {
        throw std::invalid_argument("indexer_prefill: invalid token count");
    }
    const std::int32_t carried = cache.tail;
    const std::int32_t total   = carried + tokens;
    const std::int32_t pools   = total / ratio;
    const std::int32_t head_dim = qsa.head_dim;
    const std::int32_t heads    = qsa.query_heads;

    // Grow the compressed-key cache on demand: a sequence never reserves a 1M-token table up
    // front.
    if (cache.capacity_groups < cache.groups + pools) {
        const std::int32_t grown = std::max(cache.groups + pools, 1024);
        DeviceBuffer keys(static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(grown) * 2);
        if (cache.groups > 0) {
            cudaMemcpyAsync(keys.p, cache.keys.p,
                            static_cast<std::size_t>(cache.groups) * head_dim * 2,
                            cudaMemcpyDeviceToDevice, stream);
        }
        cache.keys            = std::move(keys);
        cache.capacity_groups = grown;
    }

    // Project and normalize this chunk's query rows.
    Tensor q = make_columns(workspace, DType::BF16, heads * head_dim, tokens);
    Tensor k = make_columns(workspace, DType::BF16, head_dim, tokens);
    ops::linear(hidden, parameters.query.weight, q, ops::LinearPolicy::A16Only, workspace, stream);
    ops::linear(hidden, parameters.key.weight, k, ops::LinearPolicy::A16Only, workspace, stream);

    Tensor cos = make_columns(workspace, DType::FP32, rotary, tokens);
    Tensor sin = make_columns(workspace, DType::FP32, rotary, tokens);
    ops::indexer_cos_sin(positions, theta, rotary, cos, sin, stream);

    Tensor query = make_columns(workspace, DType::BF16, heads * head_dim, tokens);
    ops::indexer_norm_rope(q, parameters.query_norm, cos, sin, heads, rotary, eps, query, stream);

    // Merge the carried partial pool with the new chunk so pools stay aligned with
    // the absolute token stream.
    Tensor k_all   = make_columns(workspace, DType::BF16, head_dim, total);
    Tensor cos_all = make_columns(workspace, DType::FP32, rotary, total);
    Tensor sin_all = make_columns(workspace, DType::FP32, rotary, total);
    if (carried > 0) {
        Tensor tail_k(cache.tail_k.p, DType::BF16, {head_dim, carried});
        Tensor tail_cos(cache.tail_cos.p, DType::FP32, {rotary, carried});
        Tensor tail_sin(cache.tail_sin.p, DType::FP32, {rotary, carried});
        ops::indexer_copy_columns(tail_k, 0, carried, k_all, 0, stream);
        ops::indexer_copy_columns(tail_cos, 0, carried, cos_all, 0, stream);
        ops::indexer_copy_columns(tail_sin, 0, carried, sin_all, 0, stream);
    }
    ops::indexer_copy_columns(k, 0, tokens, k_all, carried, stream);
    ops::indexer_copy_columns(cos, 0, tokens, cos_all, carried, stream);
    ops::indexer_copy_columns(sin, 0, tokens, sin_all, carried, stream);

    if (pools == 0) {
        // Not even one complete pool yet: carry every token and leave the selection empty.
        cache.tail = total;
        Tensor tail_k(cache.tail_k.p, DType::BF16, {head_dim, ratio});
        Tensor tail_cos(cache.tail_cos.p, DType::FP32, {rotary, ratio});
        Tensor tail_sin(cache.tail_sin.p, DType::FP32, {rotary, ratio});
        ops::indexer_copy_columns(k_all, 0, total, tail_k, 0, stream);
        ops::indexer_copy_columns(cos_all, 0, total, tail_cos, 0, stream);
        ops::indexer_copy_columns(sin_all, 0, total, tail_sin, 0, stream);
        cudaMemsetAsync(selection.data, 0xFF, selection.bytes(), stream);
        return;
    }

    Tensor k_pool   = make_columns(workspace, DType::BF16, head_dim, pools);
    Tensor cos_pool = make_columns(workspace, DType::FP32, rotary, pools);
    Tensor sin_pool = make_columns(workspace, DType::FP32, rotary, pools);
    Tensor k_used   = k_all.slice(1, 0, pools * ratio);
    Tensor cos_used = cos_all.slice(1, 0, pools * ratio);
    Tensor sin_used = sin_all.slice(1, 0, pools * ratio);
    ops::indexer_group_mean(k_used, ratio, k_pool, stream);
    // The reference rotates the pooled key with the group-start token's cos/sin (not a mean).
    ops::indexer_group_first(cos_used, ratio, cos_pool, stream);
    ops::indexer_group_first(sin_used, ratio, sin_pool, stream);

    Tensor key = make_columns(workspace, DType::BF16, head_dim, pools);
    ops::indexer_norm_rope(k_pool, parameters.key_norm, cos_pool, sin_pool, 1, rotary, eps, key,
                           stream);

    Tensor cache_view(cache.keys.p, DType::BF16, {head_dim, cache.capacity_groups});
    ops::indexer_copy_columns(key, 0, pools, cache_view, cache.groups, stream);
    cache.groups += pools;

    // Carry the incomplete tail of the merged stream.
    const std::int32_t tail = total % ratio;
    if (tail > 0) {
        Tensor tail_k(cache.tail_k.p, DType::BF16, {head_dim, ratio});
        Tensor tail_cos(cache.tail_cos.p, DType::FP32, {rotary, ratio});
        Tensor tail_sin(cache.tail_sin.p, DType::FP32, {rotary, ratio});
        ops::indexer_copy_columns(k_all, pools * ratio, tail, tail_k, 0, stream);
        ops::indexer_copy_columns(cos_all, pools * ratio, tail, tail_cos, 0, stream);
        ops::indexer_copy_columns(sin_all, pools * ratio, tail, tail_sin, 0, stream);
    }
    cache.tail = tail;

    const std::int32_t budget_groups = qsa.budget / ratio;
    const std::int32_t top_groups    = std::min(budget_groups, cache.groups);
    Tensor used   = cache_view.slice(1, 0, cache.groups);
    Tensor scores = make_columns(workspace, DType::FP32, cache.groups, tokens);
    ops::indexer_scores(query, used, scores, heads, head_dim,
                        1.0f / std::sqrt(static_cast<float>(head_dim)), stream);
    Tensor pool_selection = make_columns(workspace, DType::I32, top_groups, tokens);
    ops::indexer_topk_masked(scores, positions, ratio, top_groups, pool_selection, stream);
    ops::indexer_selection(pool_selection, positions, ratio, top_groups, selection, stream);
}

} // namespace ninfer::models::qwen4_moe::execution
