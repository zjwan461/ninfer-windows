"""gguf_blocks_v1: the container's ggml block layout and its format registry."""

from __future__ import annotations

import pytest

from tools.artifact.formats import GGUF_FORMATS, get_format
from tools.artifact.layouts import encoded_size, gguf_blocks_geometry

# ggml-common.h's block shapes, restated here so a registry typo fails this test rather than a load.
BLOCK_SHAPES = {
    "gguf_q8_0": (8, 32, 34),
    "gguf_q2_k": (10, 256, 84),
    "gguf_q4_k": (12, 256, 144),
    "gguf_q6_k": (14, 256, 210),
    "gguf_iq1_s": (19, 256, 50),
    "gguf_iq1_m": (29, 256, 56),
    "gguf_iq2_xxs": (16, 256, 66),
    "gguf_iq2_xs": (17, 256, 74),
    "gguf_iq2_s": (22, 256, 82),
    "gguf_iq3_xxs": (18, 256, 98),
    "gguf_iq3_s": (21, 256, 110),
    "gguf_iq4_xs": (23, 256, 136),
}


def test_registry_matches_ggml_type_ids_and_block_shapes():
    assert set(GGUF_FORMATS) == set(BLOCK_SHAPES)
    for name, (ggml_type, elements, block_bytes) in BLOCK_SHAPES.items():
        spec = get_format(name)
        assert (spec.ggml_type, spec.block_elements, spec.block_bytes) == (
            ggml_type,
            elements,
            block_bytes,
        )


@pytest.mark.parametrize("name", sorted(BLOCK_SHAPES))
def test_geometry_is_rows_of_whole_blocks(name):
    _, elements, block_bytes = BLOCK_SHAPES[name]
    k = 5120  # a Qwen3.8-27B projection's K: a whole number of 256-value blocks, and of 32 for Q8_0
    n = 512
    geometry = gguf_blocks_geometry(name, (n, k))
    assert geometry.blocks_per_row == k // elements
    assert geometry.row_bytes == k // elements * block_bytes
    assert geometry.payload_bytes == n * geometry.row_bytes
    assert encoded_size("gguf_blocks_v1", name, (n, k)) == geometry.payload_bytes


def test_geometry_refuses_a_partial_block():
    with pytest.raises(ValueError):
        gguf_blocks_geometry("gguf_iq3_s", (4, 5120 + 128))


def test_layout_accepts_only_block_formats():
    with pytest.raises(ValueError):
        encoded_size("gguf_blocks_v1", "q4_g64_fp16", (512, 5120))
    with pytest.raises(ValueError):
        encoded_size("row_split_k128_v1", "gguf_iq3_s", (512, 5120))
    # The other layouts cannot name a ggml block format either.
    assert get_format("gguf_iq3_s").row_bytes(5120) == 2200
