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

} // namespace ninfer::ops::detail