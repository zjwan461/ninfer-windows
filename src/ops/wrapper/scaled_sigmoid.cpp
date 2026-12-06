#include "ninfer/ops/scaled_sigmoid.h"

#include "ops/launcher/scaled_sigmoid.h"

#include <cmath>
#include <stdexcept>

namespace ninfer::ops {

void scaled_sigmoid(Tensor& x, float scale, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.data == nullptr) {
        throw std::invalid_argument("scaled_sigmoid: x must be a non-null contiguous BF16 tensor");
    }
    if (!std::isfinite(scale)) {
        throw std::invalid_argument("scaled_sigmoid: scale must be finite");
    }
    detail::scaled_sigmoid_launch(x, scale, stream);
}

} // namespace ninfer::ops