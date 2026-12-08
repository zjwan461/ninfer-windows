#include "ninfer/ops/hyper_mix_gated.h"

#include "ops/launcher/hyper_mix_gated.h"

#include <stdexcept>

namespace ninfer::ops {

void hyper_mix_gated(const Tensor& weights, const Tensor& streams, Tensor& mixed,
                     std::int32_t streams_count, cudaStream_t stream) {
    if (streams_count <= 0) {
        throw std::invalid_argument("hyper_mix_gated: streams_count must be positive");
    }
    if (weights.dtype != DType::BF16 || streams.dtype != DType::BF16 ||
        mixed.dtype != DType::BF16) {
        throw std::invalid_argument("hyper_mix_gated: all tensors must be BF16");
    }
    if (weights.data == nullptr || streams.data == nullptr || mixed.data == nullptr ||
        !weights.is_contiguous() || !streams.is_contiguous() || !mixed.is_contiguous()) {
        throw std::invalid_argument("hyper_mix_gated: tensors must be non-null and contiguous");
    }
    const std::int64_t hidden = mixed.ne[0];
    const std::int64_t tokens = mixed.ne[1];
    if (weights.ne[0] != streams_count * hidden || weights.ne[1] != tokens ||
        streams.ne[0] != streams_count * hidden || streams.ne[1] != tokens) {
        throw std::invalid_argument("hyper_mix_gated: incompatible tensor extents");
    }
    if (weights.data == mixed.data || streams.data == mixed.data ||
        weights.data == streams.data) {
        throw std::invalid_argument("hyper_mix_gated: tensors must not alias");
    }
    detail::hyper_mix_gated_launch(weights, streams, mixed, streams_count, stream);
}

} // namespace ninfer::ops