#pragma once

#include "core/dtype.h"
#include "core/qtype.h"

#include <cstdint>

namespace ninfer {

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4 = 2,
    RowScale            = 3,
    TernaryRowK128      = 4,
    // Rows of whole ggml blocks, as a GGUF stores them: row_bytes = (K / block elements) * block
    // bytes, no padding, no plane split, no added scales.
    GgufBlocks = 5,
};

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4_G64_FP16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;
    // INT32 [K] input gather of a GGUF matrix whose stored columns are a permutation of its input's:
    // column c multiplies input element input_columns[c]. Null for every other matrix.
    const std::int32_t* input_columns = nullptr;
    // Ternary (T2/T5) only: BF16 +-1 [k] Prism sign vector of a weight stored in the rotated basis.
    // The logical weight is W' H S: a projection multiplies W' by the 1024-block normalized
    // Walsh-Hadamard rotation (1/32) H (signs * x) of its input (ninfer/ops/hadamard.h); an
    // embedding table's logical row is signs * (1/32) H z' of its stored row z'.
    const void* input_signs = nullptr;
};

} // namespace ninfer
