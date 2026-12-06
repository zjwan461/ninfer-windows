#pragma once
#include "models/qwen4_moe/program/internal.h"

#include "core/cyclic_kv_cache.h"
#include "models/qwen4_moe/program/planning/startup.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace ninfer::models::qwen4_moe::detail {

struct DFlashPersistentState {
    CyclicKVCache& local;
    std::optional<qwen4_moe::PagedKVCache> full;
    Tensor prefill_features;
    Tensor prefill_positions;
    Tensor pending_features;

    DFlashPersistentState(DeviceSpan backing, const DFlashPersistentLayout& layout,
                          CyclicKVCache& local_state);

    [[nodiscard]] CyclicKVCacheLayerView local_layer(std::uint32_t layer) const;
    [[nodiscard]] PagedKVBatchLayerView full_batch_layer(std::uint32_t layer) const;
    void save_rewrite_checkpoint(std::int32_t source_slot, std::int32_t destination_slot,
                                 cudaStream_t stream);
};

} // namespace ninfer::models::qwen4_moe::detail
