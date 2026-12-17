"""Launcher logic that must not regress: hardware detection, preset tiers, config checks.

These tests are GPU-free: they feed `nvidia-smi` shaped dictionaries into the pure helpers and
exercise the preset table. The card-model era is over - presets are selected by compute architecture
plus VRAM, so the assertions below pin that contract.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from launcher import config  # noqa: E402


def gpu(name="NVIDIA GeForce RTX 4080 SUPER", cap="8.9", total=32760.0, ok=True):
    return {"ok": ok, "name": name, "compute_cap": cap, "total_mib": total}


def test_arch_comes_from_compute_cap():
    assert config.gpu_arch(gpu(cap="8.9")) == "sm89"
    assert config.gpu_arch(gpu("NVIDIA GeForce RTX 5060 Ti", "12.0", 16311.0)) == "sm120a"
    assert config.gpu_arch(gpu("Tesla V100", "7.0", 16384.0)) == "sm70"


def test_arch_falls_back_to_the_name_when_the_driver_omits_the_capability():
    assert config.gpu_arch(gpu("NVIDIA GeForce RTX 5090", "", 32760.0)) == "sm120a"
    assert config.gpu_arch(gpu("NVIDIA GeForce RTX 4070", "", 12282.0)) == "sm89"
    assert config.gpu_arch(gpu("Some Accelerator", "", 8192.0)) is None


def test_vram_rounds_to_the_nearest_gib():
    # 32760 MiB is a 32 GB card; flooring to 31 would hide every >=32 GB preset.
    assert config.gpu_vram_gb(gpu(total=32760.0)) == 32
    assert config.gpu_vram_gb(gpu(total=16311.0)) == 16
    assert config.gpu_vram_gb(gpu(total=None)) is None


def test_hardware_info_flags_an_architecture_without_a_build():
    info = config.hardware_info(gpu("Tesla V100", "7.0", 16384.0))
    assert info["arch"] == "sm70"
    assert info["supported"] is False
    assert "sm89" in info["note"] and "sm120a" in info["note"]


def test_hardware_info_is_quiet_for_a_supported_card():
    info = config.hardware_info(gpu())
    assert info == {"arch": "sm89", "vram_gb": 32, "supported": True, "note": None}


def test_hardware_info_survives_a_missing_gpu():
    info = config.hardware_info({"ok": False})
    assert info["arch"] is None
    assert info["note"]


@pytest.fixture(scope="module")
def presets():
    return config.builtin_presets(["E:/models", "D:/models"])


def test_presets_are_selected_by_architecture_and_vram_not_card_models(presets):
    names = [preset["name"] for preset in presets]
    assert len(names) == len(set(names)), "preset names must be unique"
    for name in names:
        lowered = name.lower()
        for card in ("4080s", "4090", "5060ti", "4090d"):
            assert card not in lowered, f"{name!r} still names a card model"
    for preset in presets:
        assert preset.get("min_vram_gb") in (16, 24, 32, 48, None), preset["name"]
        assert preset.get("arch") in (None, "sm89", "sm120a"), preset["name"]
        assert preset["values"].get("artifact"), preset["name"]


def test_uncensored_presets_use_entry_paths_and_vram_tiers(presets):
    expected = {
        "Qwen4-35B-A3B Uncensored AD-IQ4_XS（≥32 GB）": (
            "qwen4-35b-a3b-uncensored-AD-IQ4_XS.ninfer", 32,
        ),
        "Qwen4-35B-A3B Uncensored AD-IQ3_S（≥32 GB）": (
            "qwen4-35b-a3b-uncensored-AD-IQ3_S.ninfer", 32,
        ),
        "Qwen4-35B-A3B Uncensored AD-IQ2_XS（≥24 GB）": (
            "qwen4-35b-a3b-uncensored-AD-IQ2_XS.ninfer", 24,
        ),
        "Qwen4-35B-A3B Uncensored AD-Q6_K（≥48 GB）": (
            "qwen4-35b-a3b-uncensored-AD-Q6_K.ninfer", 48,
        ),
        "Qwen4-35B-A3B Uncensored AD-Q8_0（≥48 GB）": (
            "qwen4-35b-a3b-uncensored-AD-Q8_0.ninfer", 48,
        ),
    }
    by_name = {preset["name"]: preset for preset in presets}
    for name, (artifact, tier) in expected.items():
        preset = by_name[name]
        values = preset["values"]
        assert preset["min_vram_gb"] == tier, name
        assert Path(values["artifact"]).name == artifact, name
        # Split artifacts pass the entry only; the engine opens the continuation from its directory.
        assert ".part-" not in artifact, name
        assert values["model_id"] == "qwen4-35b-a3b", name
        assert values["vision"] is True and values["spec"] == "mtp", name
        assert values["ngram_residency"] == "ram", name
        assert values["expert_residency"] == "device", name
        assert not values["config"], name
        assert values["kv_headroom_mib"] == 1024 and values["prefill_chunk"] == 1024, name


def test_every_preset_carries_its_own_engine_choice(presets):
    # Presets leave the engine empty on purpose; the launcher resolves it per architecture.
    for preset in presets:
        assert not str(preset["values"].get("engine_binary") or "").strip(), preset["name"]


def test_suggest_preset_prefers_the_largest_tier_that_fits():
    entries = [
        {"name": "small", "builtin": True, "arch": None, "min_vram_gb": 16},
        {"name": "big", "builtin": True, "arch": None, "min_vram_gb": 32},
        {"name": "huge", "builtin": True, "arch": None, "min_vram_gb": 48},
        {"name": "mine", "builtin": False, "arch": None, "min_vram_gb": 48},
    ]
    assert config.suggest_preset(gpu(total=32760.0), entries) == "big"
    assert config.suggest_preset(gpu(total=16311.0), entries) == "small"


def test_suggest_preset_skips_other_architectures():
    entries = [
        {"name": "sm120-only", "builtin": True, "arch": "sm120a", "min_vram_gb": 16},
        {"name": "any", "builtin": True, "arch": None, "min_vram_gb": 16},
    ]
    assert config.suggest_preset(gpu(), entries) == "any"


def test_validate_rejects_a_bom_prefixed_config(tmp_path):
    bom_config = tmp_path / "bom.ini"
    bom_config.write_bytes(b"\xef\xbb\xbfmodel = x.ninfer\n")
    values = config.default_values(None)
    values["config"] = str(bom_config)
    errors, _ = config.validate(config.normalize(values)[0])
    assert any("BOM" in error for error in errors)


def test_validate_clean_config_passes(tmp_path):
    clean = tmp_path / "clean.ini"
    clean.write_bytes(b"model = x.ninfer\n")
    model = tmp_path / "x.ninfer"
    model.write_bytes(b"")
    # The CI runner has no build tree, so default_engine_binary() finds nothing and validate()
    # would report a missing engine. Pin one so the test only exercises the config check.
    engine = tmp_path / "ninfer-serve.exe"
    engine.write_bytes(b"")
    values = config.default_values(None)
    values["engine_binary"] = str(engine)
    values["config"] = str(clean)
    values["artifact"] = str(model)
    errors, _ = config.validate(config.normalize(values)[0])
    assert errors == []


def _build_split_artifact(root: Path) -> Path:
    from tools.artifact.schema import ResourceSpec
    from tools.artifact.writer import ArtifactWriter

    path = root / "split.ninfer"
    payload = bytes(range(256)) * 36  # 9216 字节，足以拆成入口 + 续卷
    with ArtifactWriter(
        path,
        [ResourceSpec("data", len(payload))],
        components={"text": {"config": {}, "resources": {"data": "data"}}},
        bindings={},
        max_file_bytes=8192,
    ) as writer:
        writer.write_object("data", payload)
    return path


def test_split_artifact_continuations_are_checked_and_listed(tmp_path):
    entry = _build_split_artifact(tmp_path)
    info = config.inspect_artifact(str(entry))
    assert info.ok and info.parts and not info.missing_parts
    assert info.size_bytes == sum(item.stat().st_size for item in tmp_path.iterdir())

    engine = tmp_path / "ninfer-serve.exe"
    engine.write_bytes(b"")
    values = config.default_values(str(engine))
    values["artifact"] = str(entry)
    values = config.normalize(values)[0]
    assert config.validate(values)[0] == []

    part = tmp_path / info.parts[0]
    saved = part.read_bytes()
    part.unlink()
    assert config.inspect_artifact(str(entry)).missing_parts == (info.parts[0],)
    errors, _ = config.validate(config.normalize({**values, "artifact": str(entry)})[0])
    assert any(info.parts[0] in error for error in errors)

    part.write_bytes(saved)
    errors, _ = config.validate(config.normalize({**values, "artifact": str(part)})[0])
    assert any("续卷" in error and entry.name in error for error in errors)

    listed = {item["path"]: item for item in config.scan_models([str(tmp_path)])}[str(entry)]
    assert listed["size"] == info.size_bytes
    assert listed["parts"] == len(info.parts)


def test_host_experts_require_one_lane():
    values = config.default_values(None)
    values["expert_residency"] = "host"
    values["max_concurrency"] = 2
    errors, _ = config.validate(config.normalize(values)[0])
    assert any("max-concurrency 1" in error for error in errors)

def test_normalize_keeps_an_empty_engine_empty():
    # Profiles and presets must not persist a machine-specific path; the engine is resolved when
    # the values are listed or used.
    values = config.default_values(None)
    values["engine_binary"] = ""
    normalized, errors = config.normalize(values)
    assert errors == []
    assert normalized["engine_binary"] == ""


def test_resolve_engine_prefers_a_detected_build_over_a_saved_path(monkeypatch, tmp_path):
    saved = tmp_path / "saved.exe"
    saved.write_bytes(b"")
    detected = tmp_path / "build-sm89.exe"
    detected.write_bytes(b"")
    monkeypatch.setattr(config, "default_engine_binary", lambda: str(detected))
    assert config.resolve_engine(str(saved)) == str(detected)


def test_resolve_engine_falls_back_to_a_saved_path_when_no_build_is_detected(monkeypatch, tmp_path):
    saved = tmp_path / "saved.exe"
    saved.write_bytes(b"")
    monkeypatch.setattr(config, "default_engine_binary", lambda: "")
    assert config.resolve_engine(str(saved)) == str(saved)
    assert config.resolve_engine(str(tmp_path / "missing.exe")) == ""


def test_builtin_profiles_do_not_pin_an_engine(monkeypatch, tmp_path):
    store = config.Store(home=tmp_path)
    fake_engine = tmp_path / "build-sm89.exe"
    fake_engine.write_bytes(b"")
    monkeypatch.setattr(config, "default_engine_binary", lambda: str(fake_engine))
    store.save_profile("builtin-one", {"engine_binary": str(tmp_path / "stale-dist.exe")}, builtin=True)
    listed = {profile["name"]: profile for profile in store.list_profiles()}
    assert listed["builtin-one"]["values"]["engine_binary"] == str(fake_engine)
