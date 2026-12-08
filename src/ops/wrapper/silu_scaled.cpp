#include "ninfer/ops/silu_scaled.h"

#include "ops/launcher/silu_scaled.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

void silu_scaled(Tensor& x, float scale, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.data == nullptr) {
        throw std::invalid_argument("silu_scaled: x must be a non-null contiguous BF16 tensor");
    }
    if (!std::isfinite(scale)) {
        throw std::invalid_argument("silu_scaled: scale must be finite");
    }
    detail::silu_scaled_launch(x, scale, stream);
}

} // namespace ninfer::ops