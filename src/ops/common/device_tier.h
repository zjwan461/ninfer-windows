#pragma once

// This port has no calibrated per-device tier tables: ops/common/device_tier.h in the tree these
// GGUF kernels came from names, per card, which route a product takes. Nothing here reads it --
// ggml_bridge.cu includes the header unchanged and takes its device facts from cudaDeviceGetAttribute
// (see ggml_bridge_internal.cuh), so the file exists only to keep the copied includes valid.

namespace ninfer::ops::detail {}