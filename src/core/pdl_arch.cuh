#pragma once

// Programmatic dependent launch, in the multi-architecture form the copied GGUF kernels were written
// against (core/pdl_arch.cuh in the tree they came from): the device side issues the grid dependency
// instructions only in sm_90+ images, and a launch takes the programmatic attribute only on an
// sm_90+ device inside a CUDA Graph capture.
//
// This port builds one architecture and its native routes use core/pdl.cuh's single-architecture
// form, so every launch here is a plain launch: arch_dependent() is false, which is exactly the
// state the copied kernels already handle (arch_enter() returns at once, launch_arch() adds no
// attribute). Nothing in the GGUF products depends on the attribute for correctness -- it only lets
// the next captured kernel start launching earlier.

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace ninfer::pdl {

__device__ __forceinline__ void arch_enter() {}

__device__ __forceinline__ void arch_enter_glue() {}

[[nodiscard]] inline bool arch_dependent(cudaStream_t stream) {
    (void)stream;
    return false;
}

template <class... KernelArgs, class... CallArgs>
inline void launch_arch(dim3 grid, dim3 block, std::size_t smem, cudaStream_t stream,
                        void (*kernel)(KernelArgs...), CallArgs&&... args) {
    kernel<<<grid, block, smem, stream>>>(std::forward<CallArgs>(args)...);
}

} // namespace ninfer::pdl