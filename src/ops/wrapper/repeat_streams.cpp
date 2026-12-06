#include "ninfer/ops/repeat_streams.h"

#include "ops/launcher/repeat_streams.h"

#include <stdexcept>

namespace ninfer::ops {

void repeat_streams(const Tensor& x, Tensor& streams, std::int32_t stream_count,
                    cudaStream_t stream) {
    if (x.dtype != DType::BF16 || streams.dtype != DType::BF16 || !x.is_contiguous() ||
        !streams.is_contiguous() || x.data == nullptr || streams.data == nullptr) {
        throw std::invalid_argument(
            "repeat_streams: x and streams must be non-null contiguous BF16 tensors");
    }
    if (stream_count <= 0 || streams.numel() != stream_count * x.numel()) {
        throw std::invalid_argument("repeat_streams: stream_count does not match the streams size");
    }
    detail::repeat_streams_launch(x, streams, stream);
}

} // namespace ninfer::ops