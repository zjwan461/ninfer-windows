#pragma once

// ninfer::ops::detail - the projection of a PartProjectionWeights (ninfer/ops/weight_input.h) into
// its outputs, shared by the GDN and attention input projections.
//
// A fused parent has one stored format, so a projection whose tensors do not share one (GGUF block
// formats give every tensor its own type) cannot be multiplied as one matrix. Each part is then
// multiplied on its own by the same Linear that serves a standalone matrix, and writes its rows.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/weight_input.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

// Whether every part is a GGUF block matrix. Parts may mix GGUF and native formats: each part is
// multiplied by its own Linear, so nothing requires one activation quantization for all of them.
[[nodiscard]] bool gguf_parts(const PartProjectionWeights& weights);

// Rows [row, row + weight.n) of outputs[part.output] (each a BF16 [rows, T] matrix) take the part's
// product.
void project_parts(const Tensor& x, const PartProjectionWeights& weights,
                   std::span<Tensor* const> outputs, WorkspaceArena& workspace, cudaStream_t stream);

[[nodiscard]] std::size_t project_parts_workspace_bytes(const PartProjectionWeights& weights,
                                                        std::int32_t min_tokens,
                                                        std::int32_t max_tokens);

} // namespace ninfer::ops::detail