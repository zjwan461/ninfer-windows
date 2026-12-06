#include "ninfer/ops/mul_scalar.h"

#include "ops/launcher/mul_scalar.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

void mul_scalar(Tensor& x, float scale, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.data == nullptr) {
        throw std::invalid_argument("mul_scalar: x must be a non-null contiguous BF16 tensor");
    }
    if (!std::isfinite(scale)) {
        throw std::invalid_argument("mul_scalar: scale must be finite");
    }
    detail::mul_scalar_launch(x, scale, stream);
}

} // namespace ninfer::ops