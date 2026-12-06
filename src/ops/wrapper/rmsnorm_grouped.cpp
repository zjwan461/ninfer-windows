#include "ninfer/ops/rmsnorm_grouped.h"

#include "ops/launcher/rmsnorm_grouped.h"

#include <stdexcept>

namespace ninfer::ops {

void rmsnorm_grouped(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                     Tensor& out, std::int32_t group, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        !x.is_contiguous() || !out.is_contiguous() || x.data == nullptr ||
        weight.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument(
            "rmsnorm_grouped: x, weight and out must be non-null contiguous BF16 tensors");
    }
    if (group <= 0 || !weight.is_contiguous()) {
        throw std::invalid_argument("rmsnorm_grouped: group and weight must be contiguous");
    }
    if (x.numel() != out.numel() || x.numel() % group != 0) {
        throw std::invalid_argument("rmsnorm_grouped: x/out sizes do not tile the group width");
    }
    if (weight.numel() % group != 0) {
        throw std::invalid_argument("rmsnorm_grouped: weight does not tile the group width");
    }
    detail::rmsnorm_grouped_launch(x, weight, eps, unit_offset, out, group, stream);
}

} // namespace ninfer::ops