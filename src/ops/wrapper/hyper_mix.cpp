#include "ninfer/ops/hyper_mix.h"

#include "ops/launcher/hyper_mix.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require_bf16(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::BF16 || !tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument(std::string("hyper_mix: ") + name +
                                    " must be a non-null contiguous BF16 tensor");
    }
}

} // namespace

void hyper_mix(const Tensor& weights, const Tensor& streams, Tensor& mixed,
               std::int32_t streams_count, cudaStream_t stream) {
    require_bf16(weights, "weights");
    require_bf16(streams, "streams");
    require_bf16(mixed, "mixed");
    if (streams_count < 1) {
        throw std::invalid_argument("hyper_mix: streams_count must be positive");
    }
    if (mixed.ne[2] != 1 || mixed.ne[3] != 1 || weights.ne[2] != 1 || weights.ne[3] != 1) {
        throw std::invalid_argument("hyper_mix: inputs must be two-dimensional");
    }
    if (weights.ne[0] != streams_count * mixed.ne[0] || weights.ne[1] != mixed.ne[1] ||
        streams.ne[0] != weights.ne[0] || streams.ne[1] != weights.ne[1]) {
        throw std::invalid_argument("hyper_mix: shape mismatch");
    }
    if (mixed.data == weights.data || mixed.data == streams.data) {
        throw std::invalid_argument("hyper_mix: mixed must not alias an input");
    }
    detail::hyper_mix_launch(weights, streams, mixed, streams_count, stream);
}

} // namespace ninfer::ops