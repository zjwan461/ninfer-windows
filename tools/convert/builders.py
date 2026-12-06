"""Select the checkpoint mapping module by the published architecture name."""

from __future__ import annotations

from typing import Any

_QWEN4 = "Qwen4MoeForConditionalGeneration"


def build_model(base: Any, **kwargs: Any):
    architectures = base.config.get("architectures") or []
    name = architectures[0] if len(architectures) == 1 else ""
    if name == _QWEN4:
        from .qwen4_moe import build_model as build
    else:
        from .qwen3_5 import build_model as build
    return build(base, **kwargs)
