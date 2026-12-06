#include "models/qwen4_moe/execution/ple_gather.h"

#include "core/device.h"
#include "core/dtype.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_moe::execution {
namespace {

std::uint16_t bf16_bits(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}

float fp16_value(const std::uint8_t* bytes) {
    const std::uint16_t raw = static_cast<std::uint16_t>(bytes[0]) |
                              static_cast<std::uint16_t>(bytes[1]) << 8;
    const std::uint32_t sign = static_cast<std::uint32_t>(raw & 0x8000u) << 16;
    const std::uint32_t exponent = (raw >> 10) & 0x1fu;
    const std::uint32_t fraction = raw & 0x03ffu;
    std::uint32_t bits;
    if (exponent == 0) {
        bits = sign | (fraction << 13); // zero or subnormal
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (fraction << 13);
    } else {
        bits = sign | ((exponent + (127u - 15u)) << 23) | (fraction << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

} // namespace

void ple_gather_host(const PleParameters& table, const std::uint64_t* rows, std::int32_t heads,
                     std::int32_t tokens, std::uint16_t* out) {
    if (rows == nullptr || tokens <= 0 || heads <= 0 || out == nullptr) {
        throw std::invalid_argument("ple_gather: invalid round shape");
    }
    if (table.shards.empty() || table.shard_rows <= 0 || table.shard_width <= 0) {
        throw std::invalid_argument("ple_gather: PLE table has no host shards");
    }
    if (static_cast<std::int32_t>(table.head_offsets.size()) != heads) {
        throw std::invalid_argument("ple_gather: head offsets do not match the head count");
    }
    const std::int32_t width = table.shard_width;
    const std::uint64_t total_rows = static_cast<std::uint64_t>(table.shards.size()) *
                                     static_cast<std::uint64_t>(table.shard_rows);
    const std::uint64_t shard_rows_u = static_cast<std::uint64_t>(table.shard_rows);

    constexpr std::int32_t kGroup = 32;
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t band = 0; band < heads; ++band) {
            const std::uint64_t row = rows[static_cast<std::size_t>(t) * heads + band];
            if (row >= total_rows) {
                throw std::out_of_range("ple_gather: hashed row " + std::to_string(row) +
                                        " leaves the table");
            }
            // The stored table is one flat concatenation of the head tables padded at its end,
            // and the artifact splits it into equal contiguous shards: the shard is the global
            // row divided by the shard height, never a per-head band.
            const std::uint64_t shard_index = row / shard_rows_u;
            const std::uint64_t row_in_shard = row % shard_rows_u;
            const Weight& shard = table.shards[static_cast<std::size_t>(shard_index)];
            // Token-major layout ([tokens, heads * width]) matches the Tensor the staged plan
            // exposes as [heads * width, tokens].
            std::uint16_t* target = out + static_cast<std::size_t>(t) * heads * width +
                                    static_cast<std::size_t>(band) * width;
            if (shard.qtype == QType::BF16) {
                // A bf16 table stores plain rows: the gather is a row copy.
                if (shard.layout != QuantLayout::Contiguous || shard.qdata == nullptr ||
                    shard.k != width) {
                    throw std::invalid_argument("ple_gather: shard is not a bf16 table");
                }
                const std::uint64_t row_bytes = static_cast<std::uint64_t>(width) * 2u;
                if (table.shard_bytes.size() > shard_index &&
                    table.shard_bytes[shard_index] < row_bytes * shard_rows_u) {
                    throw std::out_of_range("ple_gather: shard " + std::to_string(shard_index) +
                                            " is smaller than its geometry");
                }
                const auto* source = static_cast<const std::uint8_t*>(shard.qdata) +
                                     row_in_shard * row_bytes;
                for (std::int32_t d = 0; d < width; ++d) {
                    std::memcpy(target + static_cast<std::size_t>(d),
                                source + static_cast<std::size_t>(d) * 2u, 2);
                }
                continue;
            }
            if (shard.qtype != QType::Q8_G32_FP16 || shard.layout != QuantLayout::RowSplit ||
                shard.qdata == nullptr || shard.scales == nullptr) {
                throw std::invalid_argument("ple_gather: shard is not a q8 RowSplit table");
            }
            if (shard.k != width || shard.group != kGroup) {
                throw std::invalid_argument("ple_gather: shard geometry changed under the table");
            }
            // The stored object must cover the whole code plane plus the scale plane that
            // starts on the next 256-byte boundary; a smaller object means the binding or the
            // per-row mapping is wrong, and reading it would be out of bounds.
            const std::uint64_t code_plane =
                shard_rows_u * static_cast<std::uint64_t>(width);
            const std::uint64_t scale_plane =
                shard_rows_u * static_cast<std::uint64_t>(shard.scale_nb[1]);
            const std::uint64_t required = ((code_plane + 255u) & ~std::uint64_t{255}) + scale_plane;
            if (table.shard_bytes.size() > shard_index &&
                table.shard_bytes[shard_index] < required) {
                throw std::out_of_range("ple_gather: shard " + std::to_string(shard_index) +
                                        " is smaller than its geometry");
            }
            const auto* code = static_cast<const std::uint8_t*>(shard.qdata) +
                               row_in_shard * static_cast<std::uint64_t>(width);
            const auto* scales = static_cast<const std::uint8_t*>(shard.scales) +
                                 row_in_shard * static_cast<std::uint64_t>(shard.scale_nb[1]);
            for (std::int32_t d = 0; d < width; ++d) {
                const std::int8_t value = static_cast<std::int8_t>(code[d]);
                const float scale = fp16_value(scales + static_cast<std::size_t>(d / kGroup) * 2);
                target[static_cast<std::size_t>(d)] =
                    bf16_bits(static_cast<float>(value) * scale);
            }
        }
    }
}

} // namespace ninfer::models::qwen4_moe::execution