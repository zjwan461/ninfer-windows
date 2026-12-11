#include "models/qwen4_moe/execution/indexer.h"

#include <cstdio>
#include <cstdlib>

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
    prepare_indexer_sequence(sequence, qsa, full_layers, rotary, max_groups);

    for (auto& layer : sequence.layers) {
        layer.capacity_groups = max_groups;
        layer.max_groups      = max_groups;
        layer.groups          = 0;
        if (max_groups > 0) {
            layer.keys = DeviceBuffer(static_cast<std::size_t>(qsa.head_dim) *
                                      static_cast<std::size_t>(max_groups) * 2);
        }
    }
    return sequence;
}

void prepare_indexer_sequence(IndexerSequence& sequence, const QsaConfig& qsa,
                              std::int32_t full_layers, std::int32_t rotary,
                              std::int32_t max_groups) {
    if (qsa.head_dim <= 0 || qsa.group_size <= 0 || full_layers < 0 || rotary <= 0) {
        throw std::invalid_argument("prepare_indexer_sequence: invalid geometry");
    }
    const std::size_t tail_columns = static_cast<std::size_t>(qsa.group_size);
    if (static_cast<std::int32_t>(sequence.layers.size()) != full_layers) {
        sequence.layers.clear();
        sequence.layers.resize(static_cast<std::size_t>(full_layers));
    }
    for (auto& layer : sequence.layers) {
        if (layer.head_dim != 0 &&
            (layer.head_dim != qsa.head_dim || layer.rotary != rotary ||
             layer.ratio != qsa.group_size)) {
            throw std::logic_error("prepare_indexer_sequence: cache geometry changed");
        }
        layer.head_dim = qsa.head_dim;
        layer.rotary   = rotary;
        layer.ratio    = qsa.group_size;
        if (layer.tail_k.p == nullptr) {
            layer.tail_k = DeviceBuffer(static_cast<std::size_t>(qsa.head_dim) * tail_columns * 2);
            layer.tail_cos = DeviceBuffer(static_cast<std::size_t>(rotary) * tail_columns * 4);
            layer.tail_sin = DeviceBuffer(static_cast<std::size_t>(rotary) * tail_columns * 4);
            layer.tail     = 0;
            layer.token_k =
                DeviceBuffer(static_cast<std::size_t>(qsa.head_dim) * kIndexerHistoryTokens * 2);
            layer.token_cos =
                DeviceBuffer(static_cast<std::size_t>(rotary) * kIndexerHistoryTokens * 4);
            layer.token_sin =
                DeviceBuffer(static_cast<std::size_t>(rotary) * kIndexerHistoryTokens * 4);
            layer.history_frontier   = 0;
            layer.history_valid_from = 0;
        }
        // Size the pool keys from the plan, once. A capture bakes this address, and a decode step must
        // never allocate.
        if (max_groups > 0 && (layer.keys.p == nullptr || layer.capacity_groups < max_groups)) {
            if (layer.groups > 0) {
                throw std::logic_error("prepare_indexer_sequence: cannot resize a live pool cache");
            }
            layer.keys            = DeviceBuffer(static_cast<std::size_t>(qsa.head_dim) *
                                      static_cast<std::size_t>(max_groups) * 2);
            layer.capacity_groups = max_groups;
            layer.max_groups      = max_groups;
        }
    }
    if (sequence.step.p == nullptr) {
        sequence.step = DeviceBuffer(sizeof(std::int32_t) * kIndexerStepCount);
        CUDA_CHECK(cudaMemsetAsync(sequence.step.p, 0, sequence.step.bytes, nullptr));
    }
    if (sequence.step_host == nullptr) {
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, sizeof(std::int32_t) * kIndexerStepCount,
                          cudaHostAllocPortable) != cudaSuccess) {
            throw std::runtime_error("prepare_indexer_sequence: cannot pin the step buffer");
        }
        sequence.step_host = static_cast<std::int32_t*>(raw);
        sequence.step_host[kIndexerStepGroups] = 0;
    }
}

void reset_indexer_sequence(IndexerSequence& sequence) noexcept {
    sequence.sparse_allowed = true;
    for (auto& layer : sequence.layers) {
        layer.groups             = 0;
        layer.tail               = 0;
        layer.history_frontier   = 0;
        layer.history_valid_from = 0;
    }
}

void copy_indexer_sequence(const IndexerSequence& source, IndexerSequence& destination,
                           cudaStream_t stream) {
    if (source.layers.size() != destination.layers.size()) {
        throw std::logic_error("copy_indexer_sequence: layer count mismatch");
    }
    if (destination.step.p == nullptr) {
        destination.step = DeviceBuffer(sizeof(std::int32_t) * kIndexerStepCount);
        CUDA_CHECK(cudaMemsetAsync(destination.step.p, 0, destination.step.bytes, stream));
    }
    if (destination.step_host == nullptr) {
        // Its own mirror: the two sequences advance independently, and a shared one would upload
        // whichever lane wrote last.
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, sizeof(std::int32_t) * kIndexerStepCount,
                          cudaHostAllocPortable) != cudaSuccess) {
            throw std::runtime_error("copy_indexer_sequence: cannot pin the step buffer");
        }
        destination.step_host = static_cast<std::int32_t*>(raw);
    }
    destination.step_host[kIndexerStepGroups] = source.layers.empty()
                                                    ? 0
                                                    : source.layers.front().groups;
    for (std::size_t index = 0; index < source.layers.size(); ++index) {
        const auto& from = source.layers[index];
        auto& to         = destination.layers[index];
        if (to.head_dim != from.head_dim || to.rotary != from.rotary || to.ratio != from.ratio) {
            throw std::logic_error("copy_indexer_sequence: cache geometry mismatch");
        }
        to.groups = from.groups;
        to.tail   = from.tail;
        if (from.groups > 0) {
            const std::size_t bytes = static_cast<std::size_t>(from.head_dim) *
                                      static_cast<std::size_t>(from.groups) * 2;
            if (to.capacity_groups < from.groups) {
                to.keys            = DeviceBuffer(bytes);
                to.capacity_groups = from.groups;
            }
            cudaMemcpyAsync(to.keys.p, from.keys.p, bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (from.tail > 0) {
            if (from.tail > from.ratio) {
                throw std::logic_error("copy_indexer_sequence: carried tail exceeds one pool");
            }
            const std::size_t key_bytes = static_cast<std::size_t>(from.head_dim) *
                                          static_cast<std::size_t>(from.ratio) * 2;
            const std::size_t system_bytes = static_cast<std::size_t>(from.rotary) *
                                             static_cast<std::size_t>(from.ratio) * 4;
            cudaMemcpyAsync(to.tail_k.p, from.tail_k.p, key_bytes, cudaMemcpyDeviceToDevice,
                            stream);
            cudaMemcpyAsync(to.tail_cos.p, from.tail_cos.p, system_bytes, cudaMemcpyDeviceToDevice,
                            stream);
            cudaMemcpyAsync(to.tail_sin.p, from.tail_sin.p, system_bytes, cudaMemcpyDeviceToDevice,
                            stream);
        }
        if (from.token_k.p != nullptr && from.token_k.bytes != 0) {
            if (to.token_k.bytes != from.token_k.bytes) {
                to.token_k   = DeviceBuffer(from.token_k.bytes);
                to.token_cos = DeviceBuffer(from.token_cos.bytes);
                to.token_sin = DeviceBuffer(from.token_sin.bytes);
            }
            cudaMemcpyAsync(to.token_k.p, from.token_k.p, from.token_k.bytes,
                            cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(to.token_cos.p, from.token_cos.p, from.token_cos.bytes,
                            cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(to.token_sin.p, from.token_sin.p, from.token_sin.bytes,
                            cudaMemcpyDeviceToDevice, stream);
        }
        to.history_frontier   = from.history_frontier;
        to.history_valid_from = from.history_valid_from;
    }
}

bool rewind_indexer_sequence(IndexerSequence& sequence, std::int32_t positions,
                             cudaStream_t stream) {
    if (positions < 0) { return false; }
    for (auto& layer : sequence.layers) {
        if (layer.ratio <= 0) { return false; }
        if (positions > layer.history_frontier) { return false; }
        const std::int32_t groups = positions / layer.ratio;
        const std::int32_t tail   = positions - groups * layer.ratio;
        if (tail > 0) {
            const std::int32_t first = positions - tail;
            if (first < layer.history_valid_from) { return false; }
            if (layer.token_k.p == nullptr) { return false; }
            Tensor ring_k(layer.token_k.p, DType::BF16, {layer.head_dim, kIndexerHistoryTokens});
            Tensor ring_cos(layer.token_cos.p, DType::FP32, {layer.rotary, kIndexerHistoryTokens});
            Tensor ring_sin(layer.token_sin.p, DType::FP32, {layer.rotary, kIndexerHistoryTokens});
            Tensor tail_k(layer.tail_k.p, DType::BF16, {layer.head_dim, layer.ratio});
            Tensor tail_cos(layer.tail_cos.p, DType::FP32, {layer.rotary, layer.ratio});
            Tensor tail_sin(layer.tail_sin.p, DType::FP32, {layer.rotary, layer.ratio});
            const std::int32_t slot = first % kIndexerHistoryTokens;
            const std::int32_t run  = std::min(tail, kIndexerHistoryTokens - slot);
            ops::indexer_copy_columns(ring_k, slot, run, tail_k, 0, stream);
            ops::indexer_copy_columns(ring_cos, slot, run, tail_cos, 0, stream);
            ops::indexer_copy_columns(ring_sin, slot, run, tail_sin, 0, stream);
            if (tail > run) {
                ops::indexer_copy_columns(ring_k, 0, tail - run, tail_k, run, stream);
                ops::indexer_copy_columns(ring_cos, 0, tail - run, tail_cos, run, stream);
                ops::indexer_copy_columns(ring_sin, 0, tail - run, tail_sin, run, stream);
            }
        }
        layer.groups = groups;
        layer.tail   = tail;
    }
    return true;
}


namespace {

// Where the indexer's time actually goes: scores, top-k, or the selection expansion. Recorded without
// synchronising and resolved at exit (see the note in text.cpp).
struct IndexerProfile {
    static constexpr std::size_t kPool = 16384;
    std::vector<cudaEvent_t> pool;
    std::vector<cudaEvent_t> marks;
    bool on = ::getenv("NINFER_PROFILE_INDEXER") != nullptr;
    IndexerProfile() {
        if (!on) { return; }
        pool.resize(kPool, nullptr);
        for (auto& e : pool) { cudaEventCreate(&e); }
    }
    void mark(cudaStream_t stream) {
        if (!on || marks.size() >= pool.size()) { return; }
        cudaEvent_t e = pool[marks.size()];
        cudaEventRecord(e, stream);
        marks.push_back(e);
    }
    ~IndexerProfile() {
        if (!on || marks.size() < 6) { return; }
        double part[3] = {0.0, 0.0, 0.0};
        std::size_t pairs = 0;
        for (std::size_t i = 0; i + 1 < marks.size(); i += 2) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, marks[i], marks[i + 1]) != cudaSuccess) { continue; }
            part[(i / 2) % 3] += static_cast<double>(ms);
            ++pairs;
        }
        const double calls = static_cast<double>(pairs / 3);
        if (calls <= 0.0) { return; }
        std::fprintf(stderr,
                     "[iprof] scores %.3f  topk %.3f  selection %.3f  ms/call  (calls=%.0f)\n",
                     part[0] / calls, part[1] / calls, part[2] / calls, calls);
    }
};

IndexerProfile& indexer_profile() {
    static IndexerProfile profiler;
    return profiler;
}

// Pinned source for the per-step upload. Pinned because a plain pageable H2D copy is not capturable;
// one buffer is enough since the copy is consumed in stream order.
std::int32_t* step_scratch_host() {
    static std::int32_t* host = [] {
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, sizeof(std::int32_t) * kIndexerStepCount,
                          cudaHostAllocPortable) != cudaSuccess) {
            return static_cast<std::int32_t*>(nullptr);
        }
        return static_cast<std::int32_t*>(raw);
    }();
    return host;
}

} // namespace

void indexer_prefill(const IndexerParameters& parameters, const QsaConfig& qsa, float theta,
                     std::int32_t rotary, float eps, const Tensor& hidden, const Tensor& positions,
                     std::int32_t start_position, IndexerLayerCache& cache, Tensor& selection,
                     WorkspaceArena& workspace, cudaStream_t stream,
                     const std::int32_t* groups_step, std::int32_t* groups_step_host) {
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
    // `keys` is sized from the plan capacity at prepare time, so this never allocates. It used to
    // grow on demand, which is a `cudaMalloc` inside a decode step - illegal while a graph is being
    // captured, and a topology change the first time a long request arrives.
    if (cache.capacity_groups < cache.groups + pools) {
        throw std::logic_error("indexer_prefill: pool cache is smaller than the plan capacity");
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

    // Keep the token ring current: a resume frontier inside this chunk rebuilds its carried
    // partial pool from these columns, so the pools of the resumed chunk stay anchored to the
    // same absolute token positions the original sequence used.
    {
        const std::int32_t kept  = std::min(total, kIndexerHistoryTokens);
        const std::int32_t begin = start_position - carried;
        const std::int32_t first = begin + total - kept;
        Tensor ring_k(cache.token_k.p, DType::BF16, {head_dim, kIndexerHistoryTokens});
        Tensor ring_cos(cache.token_cos.p, DType::FP32, {rotary, kIndexerHistoryTokens});
        Tensor ring_sin(cache.token_sin.p, DType::FP32, {rotary, kIndexerHistoryTokens});
        const std::int32_t slot = ((first % kIndexerHistoryTokens) + kIndexerHistoryTokens) %
                                  kIndexerHistoryTokens;
        const std::int32_t run = std::min(kept, kIndexerHistoryTokens - slot);
        ops::indexer_copy_columns(k_all, total - kept, run, ring_k, slot, stream);
        ops::indexer_copy_columns(cos_all, total - kept, run, ring_cos, slot, stream);
        ops::indexer_copy_columns(sin_all, total - kept, run, ring_sin, slot, stream);
        if (kept > run) {
            ops::indexer_copy_columns(k_all, total - kept + run, kept - run, ring_k, 0, stream);
            ops::indexer_copy_columns(cos_all, total - kept + run, kept - run, ring_cos, 0, stream);
            ops::indexer_copy_columns(sin_all, total - kept + run, kept - run, ring_sin, 0, stream);
        }
        cache.history_frontier = std::max(cache.history_frontier, begin + total);
        cache.history_valid_from =
            std::max(cache.history_valid_from, cache.history_frontier - kIndexerHistoryTokens);
    }

    Tensor cache_view(cache.keys.p, DType::BF16, {head_dim, cache.capacity_groups});
    // A step that completes no pool still has to produce a selection. Returning an all -1 selection
    // here made three of every four decode steps attend to nothing at all - the sparse branch ran,
    // found no cell, and wrote zeros - while a verify round that appends four columns at once always
    // completes a pool and therefore never showed it. Only the pooling below is conditional.
    if (pools > 0) {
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
        ops::indexer_copy_columns(key, 0, pools, cache_view, cache.groups, stream);
        cache.groups += pools;
    }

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

    // Shapes are the plan's capacity, never the live count: a captured graph bakes them, and a step
    // that appends one token changes the live count every time. The live count reaches the kernels
    // through `groups_step`, which is what actually masks the pools that exist so far.
    const std::int32_t budget_groups = qsa.budget / ratio;
    const std::int32_t top_groups    = std::min(budget_groups, cache.capacity_groups);
    IndexerProfile& ip = indexer_profile();
    if (groups_step != nullptr) {
        // Pinned host write then a plain H2D copy: capturable, and it re-reads this source on replay.
        std::int32_t* host = groups_step_host != nullptr ? groups_step_host : step_scratch_host();
        if (host == nullptr) {
            throw std::logic_error("indexer_prefill: no pinned host buffer for the step upload");
        }
        host[kIndexerStepGroups] = cache.groups;
        CUDA_CHECK(cudaMemcpyAsync(const_cast<std::int32_t*>(groups_step),
                                   host + kIndexerStepGroups, sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    // The score plane is (pool groups x columns) FP32. Sizing it to the whole pool capacity is what
    // makes the route capture-eligible, but a prefill chunk multiplies that capacity by up to a
    // thousand columns: at a 262144-token context and 1024 columns the plane is 256 MiB, larger than
    // the whole prefill workspace. Score the pool in slices instead and merge the per-slice
    // selections; a slice is a top-k over a subset, so any globally selected pool is in its own
    // slice's selection and merging keeps the result exact. A decode round (one column) keeps the
    // single-shot shape, which is the one a captured graph replays.
    constexpr std::size_t kScorePlaneBudgetBytes = std::size_t{32} << 20;
    constexpr std::int32_t kMinSliceGroups       = 1024;
    // Diagnostic/test hook: force the slice budget so the sliced and single-shot routes can be
    // compared on the same input. Unset means the production budget above.
    std::size_t score_budget_bytes = kScorePlaneBudgetBytes;
    if (const char* override_bytes = ::getenv("NINFER_INDEXER_SLICE_BYTES")) {
        const long long parsed = std::atoll(override_bytes);
        if (parsed > 0) { score_budget_bytes = static_cast<std::size_t>(parsed); }
    }
    const std::int32_t per_column_bytes = static_cast<std::int32_t>(sizeof(float)) * tokens;
    const std::int32_t slice_budget_groups =
        per_column_bytes > 0
            ? static_cast<std::int32_t>(score_budget_bytes /
                                              static_cast<std::size_t>(per_column_bytes))
            : cache.capacity_groups;
    // The last slice must still hold `top_groups` rows: the masked top-k rejects a k larger than
    // its score plane. Shrink the slice count until it does - fewer, slightly larger slices.
    std::int32_t slices =
        std::max(1, (cache.capacity_groups + std::max(1, slice_budget_groups) - 1) /
                        std::max(1, slice_budget_groups));
    std::int32_t slice_groups = cache.capacity_groups;
    while (slices > 1) {
        const std::int32_t candidate_slice =
            (cache.capacity_groups + slices - 1) / slices;
        const std::int32_t tail =
            cache.capacity_groups - (slices - 1) * candidate_slice;
        if (candidate_slice >= kMinSliceGroups && tail >= top_groups) {
            slice_groups = candidate_slice;
            break;
        }
        --slices;
    }
    if (slices <= 1) { slices = 1; slice_groups = cache.capacity_groups; }

    Tensor scores = make_columns(workspace, DType::FP32,
                                 slices > 1 ? slice_groups : cache.capacity_groups, tokens);
    Tensor pool_selection = make_columns(workspace, DType::I32, top_groups, tokens);
    if (slices <= 1) {
        ip.mark(stream);
        ops::indexer_scores(query, cache_view, scores, heads, head_dim,
                            1.0f / std::sqrt(static_cast<float>(head_dim)), stream, groups_step,
                            cache.capacity_groups);
        ip.mark(stream);
        ops::indexer_topk_masked(scores, positions, ratio, top_groups, pool_selection, stream,
                                 groups_step);
        ip.mark(stream);
    } else {
        // Best selection so far, and one slice's candidates. Both are fixed shapes.
        Tensor best_values = make_columns(workspace, DType::FP32, top_groups, tokens);
        Tensor candidate   = make_columns(workspace, DType::I32, top_groups, tokens);
        Tensor candidate_values = make_columns(workspace, DType::FP32, top_groups, tokens);
        Tensor merged_indices   = make_columns(workspace, DType::I32, top_groups, tokens);
        Tensor merged_values    = make_columns(workspace, DType::FP32, top_groups, tokens);
        for (std::int32_t slice = 0; slice < slices; ++slice) {
            const std::int32_t offset = slice * slice_groups;
            const std::int32_t span   = std::min(slice_groups, cache.capacity_groups - offset);
            Tensor keys_slice(static_cast<std::uint8_t*>(cache_view.data) +
                                  static_cast<std::int64_t>(offset) * head_dim * 2,
                              DType::BF16, {head_dim, span});
            // The last slice is shorter than the buffer; the view carries its real extent so
            // the keys view and the score view agree.
            Tensor score_slice(scores.data, DType::FP32, {span, tokens});
            ops::indexer_scores(query, keys_slice, score_slice, heads, head_dim,
                                1.0f / std::sqrt(static_cast<float>(head_dim)), stream, groups_step,
                                span, offset);
            ops::indexer_topk_masked(score_slice, positions, ratio, top_groups, candidate, stream,
                                     groups_step, offset);
            ops::indexer_gather_selected(score_slice, candidate, offset, candidate_values, stream,
                                         scores.ne[0]);
            if (slice == 0) {
                std::swap(pool_selection, candidate);
                std::swap(best_values, candidate_values);
                continue;
            }
            ops::indexer_topk_merge(pool_selection, best_values, candidate, candidate_values,
                                    top_groups, merged_indices, merged_values, stream);
            std::swap(pool_selection, merged_indices);
            std::swap(best_values, merged_values);
        }
        ip.mark(stream);
    }
    ip.mark(stream);
    ops::indexer_selection(pool_selection, positions, ratio, top_groups, selection, stream);
    ip.mark(stream);
    // Diagnostic: the pool count and the cells a verify column actually gets decide whether it can
    // see the tokens the dense path gives it. Host sync is acceptable under the switch only.
    static int dump_rounds = 0;
    const char* dump_at = ::getenv("NINFER_DUMP_AT");
    const std::int32_t want = dump_at != nullptr ? std::atoi(dump_at) : -1;
    if (::getenv("NINFER_DUMP_SELECTION") != nullptr && tokens <= 8 && dump_rounds < 400) {
        ++dump_rounds;
        const std::int32_t rows = selection.ne[0];
        std::vector<std::int32_t> all(static_cast<std::size_t>(rows) * static_cast<std::size_t>(tokens));
        std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens), 0);
        cudaMemcpyAsync(pos.data(), positions.data, pos.size() * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(all.data(), selection.data, all.size() * 4, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        if (want >= 0 && pos[0] != want) { return; }
        std::fprintf(stderr, "[indexer] start=%d groups=%d tail=%d top=%d tokens=%d rows=%d pooled=%d\n",
                     start_position, cache.groups, cache.tail, top_groups, tokens, rows,
                     cache.groups * ratio);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::int32_t* col = all.data() + static_cast<std::size_t>(t) * rows;
            std::int32_t used = 0;
            while (used < rows && col[used] >= 0) { ++used; }
            std::fprintf(stderr, "[indexer]  p%d used=%d head:", pos[t], used);
            for (std::int32_t k = 0; k < 4 && k < used; ++k) { std::fprintf(stderr, " %d", col[k]); }
            std::fprintf(stderr, " tail:");
            for (std::int32_t k = used > 6 ? used - 6 : 0; k < used; ++k) {
                std::fprintf(stderr, " %d", col[k]);
            }
            std::fprintf(stderr, "\n");
        }
    }
}

} // namespace ninfer::models::qwen4_moe::execution
