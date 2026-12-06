#include "ninfer/ops/hyper_inject.h"

#include "ops/launcher/hyper_inject.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require_bf16(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::BF16 || !tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument(std::string("hyper_inject: ") + name +
                                    " must be a non-null contiguous BF16 tensor");
    }
}

} // namespace

void hyper_inject(const Tensor& residual, const Tensor& mixed, const Tensor& weights, Tensor& out,
                  std::int32_t streams_count, cudaStream_t stream) {
    require_bf16(residual, "residual");
    require_bf16(mixed, "mixed");
    require_bf16(weights, "weights");
    require_bf16(out, "out");
    if (streams_count < 1) {
        throw std::invalid_argument("hyper_inject: streams_count must be positive");
    }
    if (mixed.ne[2] != 1 || mixed.ne[3] != 1 || weights.ne[2] != 1 || weights.ne[3] != 1 ||
        residual.ne[2] != 1 || residual.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("hyper_inject: inputs must be two-dimensional");
    }
    if (residual.ne[0] != streams_count * mixed.ne[0] || residual.ne[1] != mixed.ne[1] ||
        weights.ne[0] != streams_count || weights.ne[1] != mixed.ne[1] ||
        out.ne[0] != residual.ne[0] || out.ne[1] != residual.ne[1]) {
        throw std::invalid_argument("hyper_inject: shape mismatch");
    }
    if (out.data == residual.data || out.data == mixed.data || out.data == weights.data) {
        throw std::invalid_argument("hyper_inject: out must not alias an input");
    }
    detail::hyper_inject_launch(residual, mixed, weights, out, streams_count, stream);
}

} // namespace ninfer::ops