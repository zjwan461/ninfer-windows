#pragma once

// ninfer::ops - PLE (per-layer embedding) kernels for the Qwen4 text model.

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

// One CTA reduces one (stream, token) gate over the hidden extent.
template <int Block>
__launch_bounds__(Block) __global__
    void ple_gate_kernel(const __nv_bfloat16* key, const __nv_bfloat16* query, float* gate,
                         std::int32_t hidden, std::int32_t channels, std::int32_t tokens) {
    const std::int32_t stream = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t token  = static_cast<std::int32_t>(blockIdx.x);
    if (token >= tokens) { return; }
    // Tensors are token-major: element (channel, token) lives at token * channels + channel.
    const std::int64_t base =
        static_cast<std::int64_t>(token) * channels + static_cast<std::int64_t>(stream) * hidden;
    float sum               = 0.0f;
    for (std::int32_t d = static_cast<std::int32_t>(threadIdx.x); d < hidden; d += Block) {
        const float k = __bfloat162float(key[base + d]);
        const float q = __bfloat162float(query[base + d]);
        sum += k * q;
    }
    __shared__ float scratch[Block];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = Block / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) { scratch[threadIdx.x] += scratch[threadIdx.x + stride]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float scaled    = scratch[0] / sqrtf(static_cast<float>(hidden));
        const float magnitude = sqrtf(fmaxf(fabsf(scaled), 1e-6f));
        // torch.sign(0) is zero, so an exactly zero dot produces a zero gate rather than +1e-3.
        const float sign      = scaled > 0.0f ? 1.0f : (scaled < 0.0f ? -1.0f : 0.0f);
        gate[static_cast<std::int64_t>(stream) * tokens + token] = sign * magnitude;
    }
}

// Pointwise gate application: gated[cH+d,t] = sigmoid(gate[c,t]) * value[d,t].
__launch_bounds__(256) __global__
    void ple_scale_kernel(const __nv_bfloat16* value, const float* gate, __nv_bfloat16* gated,
                          std::int32_t hidden, std::int32_t channels, std::int32_t tokens,
                          std::int64_t elements) {
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < elements; index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const std::int64_t t      = index / channels;
        const std::int64_t c      = index % channels;
        const std::int64_t d      = c % hidden;
        const std::int64_t stream = c / hidden;
        const float g             = gate[stream * tokens + t];
        const float scale              = 1.0f / (1.0f + expf(-g));
        gated[index] = __float2bfloat16_rn(
            scale * __bfloat162float(value[static_cast<std::int64_t>(t) * hidden + d]));
    }
}

// Dilated depthwise causal convolution with the SiLU activation, added to the un-normalized gate.
// `state` holds the previous (K-1)*D normalized values; the chunk that overflows the state window
// is dropped exactly like the reference conv state.
template <int Block>
__launch_bounds__(Block) __global__
    void ple_conv_kernel(const __nv_bfloat16* gated, const __nv_bfloat16* normed,
                         const __nv_bfloat16* weight, const __nv_bfloat16* state,
                         __nv_bfloat16* out, std::int32_t dilation, std::int32_t channels,
                         std::int32_t tokens, std::int32_t state_length) {
    const std::int32_t channel = static_cast<std::int32_t>(blockIdx.y) * Block + threadIdx.x;
    const std::int32_t token   = static_cast<std::int32_t>(blockIdx.x);
    if (channel >= channels || token >= tokens) { return; }
    constexpr std::int32_t kKernel = 4;
    float accumulator              = 0.0f;
    for (std::int32_t k = 0; k < kKernel; ++k) {
        const std::int32_t source = token - (kKernel - 1 - k) * dilation;
        float value               = 0.0f;
        if (source >= 0) {
            value = __bfloat162float(
                normed[static_cast<std::int64_t>(source) * channels + channel]);
        } else {
            const std::int32_t slot = state_length + source;
            if (slot >= 0) { value = __bfloat162float(state[static_cast<std::int64_t>(channel) * state_length + slot]); }
        }
        accumulator += __bfloat162float(weight[static_cast<std::int64_t>(k) * channels + channel]) * value;
    }
    const float activated = accumulator * (1.0f / (1.0f + expf(-accumulator)));
    const std::int64_t index = static_cast<std::int64_t>(token) * channels + channel;
    out[index] = __float2bfloat16_rn(__bfloat162float(gated[index]) + activated);
}

// Copies the tail of the chunk into the conv state.
__launch_bounds__(256) __global__
    void ple_conv_state_update_kernel(const __nv_bfloat16* normed, __nv_bfloat16* state,
                                      std::int32_t channels, std::int32_t tokens,
                                      std::int32_t state_length) {
    for (std::int32_t channel = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         channel < channels; channel += static_cast<std::int32_t>(blockDim.x) * gridDim.x) {
        for (std::int32_t slot = 0; slot < state_length; ++slot) {
            const std::int32_t source = tokens - state_length + slot;
            float value               = 0.0f;
            if (source >= 0) {
                value = __bfloat162float(
                    normed[static_cast<std::int64_t>(source) * channels + channel]);
            }
            state[static_cast<std::int64_t>(channel) * state_length + slot] = __float2bfloat16_rn(value);
        }
    }
}

} // namespace ninfer::ops
// Appends a round's normalized columns to a rewound-history ring. The ring slot comes from the
// token's *device* position, so the op is capture-safe: a CUDA Graph may replay it at any
// frontier. `kept` never exceeds the ring width, so no two tokens map to the same slot.
__launch_bounds__(256) __global__
    void ple_history_record_kernel(const __nv_bfloat16* normed, const std::int32_t* positions,
                                   __nv_bfloat16* history, std::int32_t channels,
                                   std::int32_t tokens, std::int32_t history_columns) {
    const std::int32_t kept        = tokens < history_columns ? tokens : history_columns;
    const std::int32_t first_token = tokens - kept;
    const std::int32_t column      = static_cast<std::int32_t>(blockIdx.y);
    if (column >= kept) { return; }
    const std::int32_t token = first_token + column;
    std::int32_t slot        = positions[token] % history_columns;
    if (slot < 0) { slot += history_columns; }
    const __nv_bfloat16* source = normed + static_cast<std::int64_t>(token) * channels;
    __nv_bfloat16* target       = history + static_cast<std::int64_t>(slot) * channels;
    for (std::int32_t channel = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         channel < channels;
         channel += static_cast<std::int32_t>(blockDim.x) * gridDim.x) {
        target[channel] = source[channel];
    }
}

// Rebuilds the conv state after speculative verification: restore the pre-round snapshot, then
// fold the licensed tokens (columns 1..count-1 of the round). Column 0 repeats the pending
// anchor that the previous round already folded, so folding it again would duplicate one token
// in the state and drift every following round.
__launch_bounds__(256) __global__
    void ple_conv_state_commit_kernel(const __nv_bfloat16* snapshot, const __nv_bfloat16* record,
                                      const std::int32_t* counts, __nv_bfloat16* state,
                                      std::int32_t channels, std::int32_t state_length) {
    const std::int32_t count = counts[0];
    if (count <= 1) { return; }
    for (std::int32_t channel = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         channel < channels; channel += static_cast<std::int32_t>(blockDim.x) * gridDim.x) {
        __nv_bfloat16 window[16];
        for (std::int32_t slot = 0; slot < state_length; ++slot) {
            window[slot] = snapshot[static_cast<std::int64_t>(channel) * state_length + slot];
        }
        for (std::int32_t token = 0; token < count; ++token) {
            for (std::int32_t slot = 0; slot + 1 < state_length; ++slot) {
                window[slot] = window[slot + 1];
            }
            window[state_length - 1] =
                record[static_cast<std::int64_t>(token) * channels + channel];
        }
        for (std::int32_t slot = 0; slot < state_length; ++slot) {
            state[static_cast<std::int64_t>(channel) * state_length + slot] = window[slot];
        }
    }
}