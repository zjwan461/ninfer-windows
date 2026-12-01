#pragma once

// The one question a launch asks of the current device's route profile (ops/common/device_route.h in
// the tree these kernels came from). This port ships no calibrated per-card profiles, so the answer
// is always empty and every call site takes its default route.

#include <cstdint>
#include <string_view>

namespace ninfer::ops {

// The schedule the current device's profile names for `key` at `width`; empty when there is no
// profile, no entry for the key, or the width lies past the entry's last band.
[[nodiscard]] inline std::string_view device_route_schedule(std::string_view key,
                                                            std::int32_t width) {
    (void)key;
    (void)width;
    return {};
}

} // namespace ninfer::ops