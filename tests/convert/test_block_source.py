"""A GGUF source's ggml block rows: exact bytes out of the file, per block format."""

from __future__ import annotations

import pytest
import torch

from tools.artifact.formats import get_format
from tools.convert.sources.gguf_reader import GgufStore
from tools.convert.sources.prism_checkpoint import block_rows

from .gguf_fixtures import build_gguf

SHAPES = {
    "gguf_q8_0": (8, 32, 34),
    "gguf_q2_k": (10, 256, 84),
    "gguf_q4_k": (12, 256, 144),
    "gguf_iq1_s": (19, 256, 50),
    "gguf_iq1_m": (29, 256, 56),
    "gguf_iq2_xxs": (16, 256, 66),
    "gguf_iq2_xs": (17, 256, 74),
    "gguf_iq2_s": (22, 256, 82),
    "gguf_iq3_xxs": (18, 256, 98),
    "gguf_iq3_s": (21, 256, 110),
    "gguf_iq4_xs": (23, 256, 136),
}


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_block_rows_are_the_files_own_bytes(tmp_path, name):
    ggml_type, elements, block_bytes = SHAPES[name]
    spec = get_format(name)
    k, n = elements * 2, 3
    row_bytes = k // elements * block_bytes
    raw = bytes((i * 29 + 7) & 0xFF for i in range(n * row_bytes))
    path = tmp_path / "blocks.gguf"
    path.write_bytes(build_gguf({}, [("blk.0.w.weight", (k, n), ggml_type, raw)]))
    with GgufStore(path) as store:
        rows = block_rows(store, "blk.0.w.weight", spec, row_bytes, 0, n)
        assert rows.dtype == torch.uint8
        assert rows.shape == (n, row_bytes)
        assert rows.numpy().tobytes() == raw
        middle = block_rows(store, "blk.0.w.weight", spec, row_bytes, 1, 2)
        assert middle.numpy().tobytes() == raw[row_bytes : 2 * row_bytes]


def test_block_rows_refuses_a_mismatched_format(tmp_path):
    k, n = 512, 2
    raw = bytes(k // 256 * 110 * n)
    path = tmp_path / "blocks.gguf"
    path.write_bytes(build_gguf({}, [("blk.0.w.weight", (k, n), 21, raw)]))
    with GgufStore(path) as store:
        with pytest.raises(ValueError):
            block_rows(store, "blk.0.w.weight", get_format("gguf_iq4_xs"), 2 * 136, 0, n)