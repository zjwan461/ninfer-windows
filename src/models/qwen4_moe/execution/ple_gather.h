#pragma once

#include "models/qwen4_moe/execution/parameters.h"

#include <cstdint>

namespace ninfer::models::qwen4_moe::execution {

// Decodes the hashed n-gram embedding for one round from the host-resident q8 shards.
//
// rows holds [tokens, heads] global row indices, head-major over the whole 16-head table: a row is
// `head_offsets[band] + hash`. Each head owns `shards.size()/heads` consecutive shards, so
// shard = band * shards_per_head + (row - head_offsets[band]) / shard_rows and the local row is
// the remainder. Every row is decoded on the host (q8 groups of 32, fp16 scales) into BF16
// `out[(band*width + column) * tokens + t]`.
//
// `out` is a pinned host buffer of heads*shard_width*tokens elements; the caller copies it to the
// device and keeps it alive until the copy completes (the BLE round staging does both).
void ple_gather_host(const PleParameters& table, const std::uint64_t* rows, std::int32_t heads,
                     std::int32_t tokens, std::uint16_t* out);

} // namespace ninfer::models::qwen4_moe::execution