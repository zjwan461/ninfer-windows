#pragma once

// Volta has no route in this port. The tree these kernels came from routes MoE products through an
// FP16 cuBLAS path on sm_70 (its ggml_bridge_sm70.cuh); this engine has neither the Volta kernels nor
// cuBLAS, so ggml_bridge.cu's moe_matrix_sm70() answers false everywhere and the launch below is
// never called. It exists only so the per-type units' NINFER_GGUF_SM70_MATRIX_INSTANCE macro still
// instantiates, which keeps ggml_vec_*.cu identical to the tree they were copied from.

#include "ggml_bridge_vec_launch.cuh"

namespace ninfer::ops::gguf::detail {

template <ggml_type type>
void moe_matrix_sm70_launch(const void* const* experts, std::int64_t row_bytes, int rows, int k,
                            int k_padded, const MoeRouting& routing, int max_active, int pairs,
                            const void* activation, float* out, cudaStream_t stream) {
    (void)experts;
    (void)row_bytes;
    (void)rows;
    (void)k;
    (void)k_padded;
    (void)routing;
    (void)max_active;
    (void)pairs;
    (void)activation;
    (void)out;
    (void)stream;
}

} // namespace ninfer::ops::gguf::detail

#define NINFER_GGUF_SM70_MATRIX_INSTANCE(TYPE)                                                     \
    template void ninfer::ops::gguf::detail::moe_matrix_sm70_launch<TYPE>(                         \
        const void* const*, std::int64_t, int, int, int, const ninfer::ops::gguf::MoeRouting&,     \
        int, int, const void*, float*, cudaStream_t);