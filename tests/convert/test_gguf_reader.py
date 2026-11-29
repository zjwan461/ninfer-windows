from __future__ import annotations

import pytest

from tools.artifact.formats import get_format
from tools.convert.sources.gguf_reader import (
    GgufStore,
    artifact_format,
    block_layout,
)

from .gguf_fixtures import build_gguf


def test_header_metadata_tensor_table_and_bounded_row_reads(tmp_path):
    row0 = bytes(range(28))
    row1 = bytes(range(28, 56))
    raw = build_gguf(
        metadata={
            "general.architecture": (8, "qwen35"),
            "general.file_type": (4, 143),
            "prism.hadamard.sign_widths": (9, (4, (2, 3))),
        },
        tensors=[("blk.0.test.weight", (128, 2), 143, row0 + row1)],
    )
    path = tmp_path / "tiny.gguf"
    path.write_bytes(raw)

    with GgufStore(path) as store:
        assert store.version == 3
        assert store.metadata["general.architecture"] == "qwen35"
        assert store.metadata["general.file_type"] == 143
        assert store.metadata["prism.hadamard.sign_widths"] == [2, 3]
        assert store.tensor_order == ["blk.0.test.weight"]

        info = store.tensor("blk.0.test.weight")
        assert info.shape == (128, 2)
        assert info.type_name == "PTQ1_0"
        assert info.elements == 256

        assert store.row_bytes("blk.0.test.weight") == 28
        assert store.tensor_bytes("blk.0.test.weight") == 56
        assert store.read_tensor_raw("blk.0.test.weight") == row0 + row1
        assert store.read_rows_raw("blk.0.test.weight", 0, 1) == row0
        assert store.read_rows_raw("blk.0.test.weight", 1, 2) == row1
        assert store.read_tensor_raw("blk.0.test.weight", 0, 28) == row0

        with pytest.raises(KeyError):
            store.tensor("missing")
        with pytest.raises(ValueError):
            store.read_rows_raw("blk.0.test.weight", 0, 3)
        with pytest.raises(ValueError):
            store.read_tensor_raw("blk.0.test.weight", 0, 57)


def test_rejects_bad_magic_and_unsupported_version(tmp_path):
    good = build_gguf({}, [("t", (1,), 0, b"\x00\x00\x00\x00")])

    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + good[4:])
    with pytest.raises(ValueError):
        GgufStore(bad_magic)

    bad_version = tmp_path / "bad_version.gguf"
    import struct

    bad_version.write_bytes(good[:4] + struct.pack("<I", 2) + good[8:])
    with pytest.raises(ValueError):
        GgufStore(bad_version)


def test_block_layout_rejects_unregistered_types():
    assert block_layout(143) == (128, 28)
    assert block_layout(142) == (128, 34)
    with pytest.raises(ValueError):
        block_layout(999)


def test_row_bytes_requires_matrix_and_block_aligned_k(tmp_path):
    raw = build_gguf({}, [("vector", (128,), 143, bytes(28)), ("odd", (100, 1), 143, bytes(0))])
    path = tmp_path / "odd.gguf"
    path.write_bytes(raw)
    with GgufStore(path) as store:
        with pytest.raises(ValueError):
            store.row_bytes("vector")
        with pytest.raises(ValueError):
            store.row_bytes("odd")

# The ggml block formats an artifact may hold byte for byte (gguf_blocks_v1): the reader must give
# their rows back unchanged, and name the artifact format that keeps them.
GGML_BLOCK_SHAPES = {
    8: (32, 34),
    10: (256, 84),
    12: (256, 144),
    14: (256, 210),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    29: (256, 56),
}


@pytest.mark.parametrize("ggml_type", sorted(GGML_BLOCK_SHAPES))
def test_every_block_format_reads_its_rows_unchanged(tmp_path, ggml_type):
    elements, block_bytes = GGML_BLOCK_SHAPES[ggml_type]
    k, n = elements * 2, 3
    row_bytes = k // elements * block_bytes
    raw = bytes((i * 37 + 11) & 0xFF for i in range(n * row_bytes))
    path = tmp_path / "blocks.gguf"
    path.write_bytes(build_gguf({}, [("blk.0.test.weight", (k, n), ggml_type, raw)]))
    with GgufStore(path) as store:
        assert store.row_bytes("blk.0.test.weight") == row_bytes
        assert store.read_rows_raw("blk.0.test.weight", 0, n) == raw
        assert store.read_rows_raw("blk.0.test.weight", 1, 3) == raw[row_bytes:]


def test_every_block_format_names_its_artifact_format():
    for ggml_type, (elements, block_bytes) in GGML_BLOCK_SHAPES.items():
        name = artifact_format(ggml_type)
        spec = get_format(name)
        assert (spec.ggml_type, spec.block_elements, spec.block_bytes) == (
            ggml_type,
            elements,
            block_bytes,
        )
    with pytest.raises(ValueError):
        artifact_format(2)  # Q4_0 is readable as a source, not storable as blocks

