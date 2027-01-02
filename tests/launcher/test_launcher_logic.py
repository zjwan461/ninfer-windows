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
    memory = {"ok": True, "total_mib": 65536.0, "available_mib": 32768.0}
    info = config.hardware_info(gpu(), memory)
    assert info == {
        "arch": "sm89",
        "vram_gb": 32,
        "ram_gb": 64,
        "ram_available_gb": 32.0,
        "supported": True,
        "note": None,
    }


def test_host_memory_reports_total_and_available():
    assert config.host_ram_gb({"total_mib": 65536.0}) == 64
    assert config.host_ram_available_gb({"available_mib": 24576.0}) == 24.0
    assert config.host_ram_gb(None) is None
    assert config.host_ram_available_gb(None) is None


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
        # The upstream configs state their own card requirement (8 GB Neutrino-2, 12 GB Loyal 6GB,
        # 48 GB Edge0, 96 GB Mistral 5 Flash ...); the fork's hand-written presets keep the
        # 16/24/32/48 tiers. A positive tier is what the hardware filter and suggestion use.
        tier = preset.get("min_vram_gb")
        assert tier is None or (isinstance(tier, int) and tier >= 8), preset["name"]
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
        assert "config" not in values, name
        assert values["kv_headroom_mib"] == 1024 and values["prefill_chunk"] == 1024, name


def test_every_preset_carries_its_own_engine_choice(presets):
    # Presets leave the engine empty on purpose; the launcher resolves it per architecture.
    for preset in presets:
        assert not str(preset["values"].get("engine_binary") or "").strip(), preset["name"]


def test_upstream_catalog_covers_every_engine_model(presets):
    from tools.launcher import upstream_catalog

    by_name = {preset["name"]: preset for preset in presets}
    models = [entry for entry in upstream_catalog.CATALOG if entry["preset"]]
    assert len(models) == len(upstream_catalog.PRESETS) == 80
    for entry in upstream_catalog.CATALOG:
        assert entry["repo"] and entry["filename"] and entry["size_gb"] > 0, entry["label"]
        assert entry["size_bytes"] > 0, entry["label"]
        if entry["preset"]:
            preset = by_name[entry["preset"]]
            assert Path(preset["values"]["artifact"]).name == entry["filename"], entry["label"]
            assert preset["group"] == entry["group"], entry["label"]

    qwen4 = by_name["Qwen4-35B-A3B UD-IQ4_XS（≥24 GB）"]
    values = qwen4["values"]
    assert qwen4["min_vram_gb"] == 24 and qwen4["group"] == "Qwen4-35B-A3B"
    assert values["max_context"] == 262144 and values["kv_dtype"] == "int8"
    assert values["model_id"] == "qwen4-35b-a3b"
    assert values["ngram_table"].endswith("Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer")

    nvfp4 = by_name["Qwen3.6-35B-A3B NVFP4 (sm_120a)（≥24 GB）"]
    assert nvfp4["arch"] == "sm120a" and nvfp4["values"]["gdn_state_fp16"] is True

    neutrino = by_name["Neutrino-2（≥8 GB）"]
    assert neutrino["min_vram_gb"] == 8 and neutrino["values"]["max_context"] == 32768

    for preset in presets:
        assert config.normalize(preset["values"])[1] == [], preset["name"]


def test_upstream_catalog_bundles_required_ngram_tables():
    from tools.launcher import upstream_catalog

    by_key = {entry["key"]: entry for entry in upstream_catalog.CATALOG}
    assert len(by_key) == len(upstream_catalog.CATALOG)
    with_requires = [entry for entry in upstream_catalog.CATALOG if entry.get("requires")]
    assert len(with_requires) == 37
    for entry in with_requires:
        assert entry["kind"] == "model", entry["label"]
        assert entry["requires"], entry["label"]
        for key in entry["requires"]:
            target = by_key[key]
            assert target["kind"] == "table", key
    qwen = by_key["qwen4-35b-a3b-ud-iq1_s"]
    assert qwen["requires"] == ["qwen4-35b-a3b-ngram-bf16"]
    table = by_key["qwen4-35b-a3b-ngram-bf16"]
    assert table["repo"] == "WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all"
    assert table["size_gb"] == 40.96
    assert table["size_bytes"] == 40_960_921_600
    q8 = by_key["qwen4-35b-a3b-ngram-q8_0"]
    iq4 = by_key["qwen4-35b-a3b-ngram-iq4_nl"]
    assert table["table_family"] == q8["table_family"] == iq4["table_family"] == "qwen4-35b-a3b"
    assert table["format"] == "BF16" and q8["format"] == "Q8_0" and iq4["format"] == "IQ4_NL"
    assert q8["size_bytes"] == 21_760_491_520 and iq4["size_bytes"] == 11_520_262_144
    assert iq4["incompatible_tags"] == ["GSQ-RCO"]
    # The downloadable companions are excluded from the main model list by the UI.
    assert not any(entry.get("requires") for entry in upstream_catalog.CATALOG if entry["kind"] != "model")


def test_host_expert_presets_declare_host_memory(presets):
    by_name = {preset["name"]: preset for preset in presets}
    deepseek = by_name["DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ2_XXS（≥24 GB）"]
    assert deepseek["values"]["expert_residency"] == "host"
    assert deepseek["min_ram_gb"] >= 123
    # A MoE whose whole model fits the card has no advisory host-memory floor.
    neutrino = by_name["Neutrino-2（≥8 GB）"]
    assert neutrino.get("min_ram_gb") is None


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


def test_suggest_preset_respects_host_memory():
    entries = [
        {"name": "needs-ram", "builtin": True, "arch": None, "min_vram_gb": 24, "min_ram_gb": 128},
        {"name": "fits-ram", "builtin": True, "arch": None, "min_vram_gb": 24, "min_ram_gb": 32},
    ]
    memory = {"ok": True, "total_mib": 64 * 1024.0, "available_mib": 32 * 1024.0}
    assert config.suggest_preset(gpu(), entries, memory) == "fits-ram"


def test_suggest_preset_prefers_an_installed_artifact(tmp_path):
    installed = tmp_path / "installed.ninfer"
    installed.write_bytes(b"x")
    entries = [
        {"name": "not-downloaded", "builtin": True, "arch": None, "min_vram_gb": 48,
         "values": {"artifact": str(tmp_path / "missing.ninfer")}},
        {"name": "downloaded", "builtin": True, "arch": None, "min_vram_gb": 24,
         "values": {"artifact": str(installed)}},
    ]
    assert config.suggest_preset(gpu(), entries, {"total_mib": 64 * 1024.0}) == "downloaded"


def test_launcher_no_longer_exposes_a_config_file_field(tmp_path):
    assert "config" not in config.FIELD_BY_KEY
    model = tmp_path / "x.ninfer"
    model.write_bytes(b"")
    # The CI runner has no build tree, so default_engine_binary() finds nothing and validate()
    # would report a missing engine. Pin one so the test only exercises the minimal setup.
    engine = tmp_path / "ninfer-serve.exe"
    engine.write_bytes(b"")
    values = config.default_values(None)
    values["engine_binary"] = str(engine)
    values["artifact"] = str(model)
    # A stale "config" key from an old profile is dropped and never reaches the command line.
    values["config"] = str(tmp_path / "ignored.ini")
    normalized = config.normalize(values)[0]
    assert "config" not in normalized
    assert "--config" not in config.build_argv(normalized)
    errors, _ = config.validate(normalized)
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


def _build_artifact(root: Path, name: str, components: dict) -> Path:
    from tools.artifact.schema import ResourceSpec
    from tools.artifact.writer import ArtifactWriter

    path = root / name
    payload = b"x" * 64
    with ArtifactWriter(
        path, [ResourceSpec("data", len(payload))], components=components, bindings={}
    ) as writer:
        writer.write_object("data", payload)
    return path


def test_dspine_is_checked_on_the_drafter_not_on_the_main_artifact(tmp_path):
    # DSpine lives in its own artifact (--draft-model): the main model has no dspine component,
    # so --spec dspine must not be rejected for it, and the drafter is what gets inspected.
    main = _build_artifact(
        tmp_path, "main.ninfer", {"text": {"config": {}, "resources": {"data": "data"}}}
    )
    drafter = _build_artifact(
        tmp_path, "drafter.ninfer", {"dspine": {"config": {}, "resources": {"data": "data"}}}
    )
    engine = tmp_path / "ninfer-serve.exe"
    engine.write_bytes(b"")
    values = config.default_values(str(engine))
    values.update(
        {"artifact": str(main), "spec": "dspine", "draft_model": str(drafter), "draft_tokens": 15}
    )
    errors, _ = config.validate(config.normalize(values)[0])
    assert errors == []

    # Without a draft model the error names the missing --draft-model.
    missing = {key: value for key, value in values.items() if key != "draft_model"}
    errors, _ = config.validate(config.normalize(missing)[0])
    assert any("--draft-model" in error for error in errors)

    # A non-DSpine artifact in --draft-model is rejected by its components.
    errors, _ = config.validate(config.normalize({**values, "draft_model": str(main)})[0])
    assert any("dspine" in error for error in errors)


def test_new_upstream_specs_are_exposed_with_draft_defaults():
    spec = config.FIELD_BY_KEY["spec"]
    for name in ("dmtp", "dfly2", "eagle3"):
        assert name in config.SPECS
        assert spec.choice_info[name]["draft_tokens"] >= 1
    for name in ("dspark", "dfly2", "eagle3"):
        assert name in spec.choices
    # DSpine and DMTP take their drafter from --draft-model, so the field must show for both.
    assert set(config.FIELD_BY_KEY["draft_model"].show_if["values"]) == {"dspine", "dmtp"}
    # The new upstream switches are reachable from the launcher.
    for key, flag in (
        ("fast_prefill", "--fast-prefill"),
        ("prefill_cublas", "--prefill-cublas"),
        ("gguf_shared_scales", "--gguf-shared-scales"),
        ("bos_expert_guard", "--bos-expert-guard"),
        ("draft_confidence", "--draft-confidence"),
        ("lora", "--lora"),
        ("lora_scaled", "--lora-scaled"),
        ("lora_init_without_apply", "--lora-init-without-apply"),
        ("kv_recall", "--kv-recall"),
        ("model_io", "--model-io"),
        ("embedding_residency", "--embedding-residency"),
        ("reasoning_loop", "--reasoning-loop"),
    ):
        assert config.FIELD_BY_KEY[key].cli == flag


def test_dmtp_is_checked_on_the_drafter_like_dspine(tmp_path):
    main = _build_artifact(
        tmp_path, "main.ninfer", {"text": {"config": {}, "resources": {"data": "data"}}}
    )
    drafter = _build_artifact(
        tmp_path, "drafter.ninfer", {"dmtp": {"config": {}, "resources": {"data": "data"}}}
    )
    engine = tmp_path / "ninfer-serve.exe"
    engine.write_bytes(b"")
    values = config.default_values(str(engine))
    values.update(
        {"artifact": str(main), "spec": "dmtp", "draft_model": str(drafter), "draft_tokens": 7}
    )
    errors, _ = config.validate(config.normalize(values)[0])
    assert errors == []

    missing = {key: value for key, value in values.items() if key != "draft_model"}
    errors, _ = config.validate(config.normalize(missing)[0])
    assert any("--draft-model" in error for error in errors)

    errors, _ = config.validate(config.normalize({**values, "draft_model": str(main)})[0])
    assert any("dmtp" in error for error in errors)

    errors, _ = config.validate(config.normalize({**values, "draft_tokens": 8})[0])
    assert any("2–7" in error for error in errors)


def _moe_info(**overrides):
    base = dict(
        path="qwen4-35b-a3b-uncensored-AD-IQ4_XS.ninfer",
        ok=True,
        architecture="Qwen4ExpForCausalLM",
        experts=256,
        layers=40,
        attention_layers=10,
        kv_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        component_bytes=(
            ("mtp", round(0.85 * 2**30)),
            ("ngram", round(20.27 * 2**30)),
            ("text", round(20.17 * 2**30)),
            ("vision", round(0.83 * 2**30)),
        ),
        size_bytes=45_246_764_800,
    )
    base.update(overrides)
    return config.ArtifactInfo(**base)


def test_moe_runtime_estimate_matches_the_measured_points():
    """Qwen4-35B-A3B (Qwen4ExpForCausalLM) measured on RTX 4080 SUPER, prefill-chunk 1024."""

    info = _moe_info()
    measured = [
        # context, concurrency, spec, vision, kv dtype, measured runtime GiB
        (8192, 2, False, True, "int8", 3.18),
        (16384, 2, False, True, "int8", 3.36),
        (32768, 2, False, True, "int8", 3.72),
        (16384, 1, False, True, "int8", 3.12),
        (16384, 2, False, False, "int8", 2.49),
        (16384, 2, True, True, "int8", 3.40),
        (16384, 1, True, True, "int8", 3.14),
        (16384, 2, False, True, "bf16", 3.66),
    ]
    for context, lanes, spec, vision, dtype, gib in measured:
        need = config.runtime_need_mib(
            context, lanes, spec, info=info, kv_dtype=dtype, vision=vision
        )
        assert need / 1024 == pytest.approx(gib, abs=0.05), (context, lanes, spec, vision, dtype)


def test_non_moe_artifacts_keep_the_dense_coefficients():
    dense = config.ArtifactInfo(
        path="qwen3_8_27b_a8.ninfer",
        ok=True,
        architecture="Qwen3_5ForCausalLM",
        attention_layers=16,
        kv_heads=4,
        head_dim=256,
        component_bytes=(("text", 1),),
    )
    need = config.runtime_need_mib(100000, 3, True, info=dense, kv_dtype="rk4v4-e8")
    assert need == pytest.approx(1364.0 + 100000 * 3 * 0.0083 + 210.0)


def test_device_weights_count_only_the_enabled_components():
    info = _moe_info()
    weights = config.device_weights_mib(info, {"vision": True, "spec": "mtp"})
    assert weights / 1024 == pytest.approx(20.17 + 0.83 + 0.85, abs=0.01)
    # Blank --spec lets the engine pick the embedded MTP drafter; "none" disables it.
    assert config.device_weights_mib(info, {"vision": False, "spec": ""}) / 1024 == pytest.approx(
        20.17 + 0.85, abs=0.01
    )
    assert config.device_weights_mib(info, {"vision": True, "spec": ""}) / 1024 == pytest.approx(
        20.17 + 0.83 + 0.85, abs=0.01
    )
    assert config.device_weights_mib(info, {"vision": False, "spec": "none"}) / 1024 == pytest.approx(
        20.17, abs=0.01
    )

    dense = config.ArtifactInfo(
        path="qwen3_8_27b_a8.ninfer",
        ok=True,
        component_bytes=(("text", 4 * 2**30), ("proposal", 2**30)),
    )
    assert config.device_weights_mib(dense, {"lm_head_draft": True}) / 1024 == pytest.approx(5.0)
    assert config.device_weights_mib(dense, {}) / 1024 == pytest.approx(4.0)


def _memory_info():
    gib = 2**30
    return config.ArtifactInfo(
        path="memory.ninfer",
        ok=True,
        architecture="Qwen4ExpForCausalLM",
        experts=8,
        component_bytes=(
            ("mtp", round(0.5 * gib)),
            ("ngram", round(10 * gib)),
            ("text", round(20 * gib)),
            ("vision", round(1 * gib)),
        ),
        expert_bytes=round(16 * gib),
        embedding_bytes=round(2 * gib),
        size_bytes=31 * gib,
    )


def test_device_weights_follow_expert_embedding_and_vision_residency():
    info = _memory_info()
    # _memory_info also carries an MTP drafter, which the engine uses automatically when spec is blank.
    assert config.device_weights_mib(info, {}) / 1024 == pytest.approx(20.5)
    assert config.device_weights_mib(info, {"expert_residency": "host"}) / 1024 == pytest.approx(4.5)
    assert config.device_weights_mib(info, {"expert_residency": "disk"}) / 1024 == pytest.approx(4.5)
    assert config.device_weights_mib(info, {"embedding_residency": "host"}) / 1024 == pytest.approx(18.5)
    assert config.device_weights_mib(
        info, {"expert_residency": "host", "embedding_residency": "host"}
    ) / 1024 == pytest.approx(2.5)
    # vision_residency=overlay streams the tower from host memory; auto follows offloaded experts.
    assert config.device_weights_mib(info, {"vision": True}) / 1024 == pytest.approx(21.5)
    assert config.device_weights_mib(
        info, {"vision": True, "vision_residency": "overlay"}
    ) / 1024 == pytest.approx(20.5)
    assert config.device_weights_mib(
        info, {"vision": True, "expert_residency": "host", "spec": "mtp"}
    ) / 1024 == pytest.approx(4.5)


def test_auto_spec_counts_an_embedded_dense_drafter_unless_disabled():
    gib = 2**30
    info = config.ArtifactInfo(
        path="muse-iq2-xs.ninfer",
        ok=True,
        architecture="MuseGlimmerForCausalLM",
        embedding_bytes=round(2.5 * gib),
        component_bytes=(
            ("text", round(11.0 * gib)),
            ("dflash2", round(1.7 * gib)),
            ("vision", round(1.2 * gib)),
        ),
        size_bytes=round(14.6 * gib),
    )
    assert config.auto_spec_component(info, {}) == "dflash2"
    assert config.effective_spec(info, {}) == "dflash2"
    assert config.effective_spec(info, {"spec": "none"}) == ""
    # Supplying a draft width yourself disables the engine's automatic speculation path.
    assert config.effective_spec(info, {"draft_tokens": 4}) == ""
    assert config.device_weights_mib(info, {}) / 1024 == pytest.approx(11.0 + 1.7)
    assert config.device_weights_mib(info, {"embedding_residency": "host"}) / 1024 == pytest.approx(
        8.5 + 1.7
    )
    assert config.device_weights_mib(
        info, {"embedding_residency": "host", "spec": "none"}
    ) / 1024 == pytest.approx(8.5)
    assert config.host_need_mib(info, {"embedding_residency": "host"}) / 1024 == pytest.approx(2.5)
    values = {"max_context": 65536, "max_concurrency": 1, "embedding_residency": "host"}
    auto = config.estimate_fit(12288.0, values, info=info)
    off = config.estimate_fit(12288.0, {**values, "spec": "none"}, info=info)
    assert auto["need_mib"] - off["need_mib"] == round(config._RUNTIME_SPEC_EXTRA_MIB)


def test_host_need_counts_host_experts_embedding_table_and_vision():
    info = _memory_info()
    assert config.host_need_mib(info, {"expert_residency": "host"}) / 1024 == pytest.approx(16.0)
    assert config.host_need_mib(
        info,
        {"expert_residency": "host", "embedding_residency": "host", "ngram_residency": "ram"},
    ) / 1024 == pytest.approx(28.0)
    assert config.host_need_mib(
        info,
        {"vision": True, "vision_residency": "overlay", "ngram_residency": "ram"},
        table_mib=8 * 1024,
    ) / 1024 == pytest.approx(9.0)
    # Disk residency is page-cached by the OS and is not a hard allocation.
    assert config.host_need_mib(
        info, {"expert_residency": "disk", "ngram_residency": "disk"}
    ) == 0.0
    assert config.host_need_mib(
        info, {"ngram_residency": "ram-hot", "ngram_ram_mib": 2048}
    ) / 1024 == pytest.approx(2.0)


def test_ngram_table_size_uses_external_artifact_when_present(monkeypatch):
    info = _memory_info()
    assert config.ngram_table_mib({}, info) / 1024 == pytest.approx(10.0)
    from types import SimpleNamespace

    monkeypatch.setattr(
        config, "inspect_artifact", lambda path: SimpleNamespace(ok=True, size_bytes=5 * 2**30)
    )
    assert config.ngram_table_mib({"ngram_table": "table.ninfer"}, info) / 1024 == pytest.approx(5.0)


def test_selected_binding_bytes_separates_experts_and_embedding():
    from types import SimpleNamespace

    directory = SimpleNamespace(
        objects=[
            SimpleNamespace(id="expert", bytes=100),
            SimpleNamespace(id="attn", bytes=50),
            SimpleNamespace(id="embed", bytes=25),
        ],
        bindings={
            "text/layers/0/moe/experts/0/gate": {"object": "expert"},
            "text/layers/0/attention/query": {"object": "attn"},
            "text/token_embedding": {"object": "embed"},
            "vision/patch_embedding": {"object": "embed"},
        },
    )
    assert config._selected_binding_bytes(directory, config._is_expert_binding) == 100
    assert config._selected_binding_bytes(directory, config._is_embedding_binding) == 25


def test_component_weight_bytes_dedupes_shared_objects():
    from types import SimpleNamespace

    directory = SimpleNamespace(
        objects=[
            SimpleNamespace(id="w0", bytes=100),
            SimpleNamespace(id="w1", bytes=50),
        ],
        bindings={
            "text/a": {"parts": [{"object": "w0", "range": [0, 100]},
                                 {"object": "w0", "range": [0, 50]}]},
            "text/b": {"object": "w0"},
            "vision/a": {"object": "w1"},
            "proposal/a": {"object": "w1"},
        },
    )
    assert dict(config._component_weight_bytes(directory)) == {
        "text": 100,
        "vision": 50,
        "proposal": 50,
    }


def test_estimate_fit_and_suggestion_use_the_moe_geometry():
    info = _moe_info()
    values = {
        "max_context": 16384,
        "max_concurrency": 2,
        "spec": "mtp",
        "kv_dtype": "int8",
        "vision": True,
        "kv_capacity": "auto",
    }
    result = config.estimate_fit(8036.0, values, limit=1_048_576, info=info)
    assert result["ok"] is True
    assert result["need_mib"] == round(
        config.runtime_need_mib(
            16384, 2, True, info=info, kv_dtype="int8", vision=True
        )
    )
    # free = 8036 - 1024 (auto headroom) - 512 (safety) = 6500 MiB;
    # after base/lane/vision/spec: 6500 - 2050 - 128 - 890 - 40 = 3392 MiB for KV.
    assert result["suggested"] == 147456


def test_estimate_fit_reports_host_memory_pressure():
    info = _moe_info()
    values = {
        "max_context": 16384,
        "max_concurrency": 1,
        "kv_dtype": "int8",
        "kv_capacity": "auto",
    }
    short = config.estimate_fit(
        8192.0, values, info=info, host_need_mib=16 * 1024, host_available_mib=8 * 1024
    )
    assert short["vram_ok"] is True
    assert short["host_ok"] is False
    assert short["ok"] is False
    assert "主机内存不足" in short["note"] and "--expert-residency disk" in short["note"]

    enough = config.estimate_fit(
        8192.0, values, info=info, host_need_mib=16 * 1024, host_available_mib=64 * 1024
    )
    assert enough["vram_ok"] is True and enough["host_ok"] is True and enough["ok"] is True
    assert enough["host_free_mib"] == 63 * 1024


def test_profile_store_keeps_min_ram_gb(tmp_path):
    store = config.Store(home=tmp_path)
    store.save_profile("host-plan", {"artifact": "m.ninfer"}, builtin=False, min_ram_gb=48)
    listed = {profile["name"]: profile for profile in store.list_profiles()}
    assert listed["host-plan"]["min_ram_gb"] == 48


def test_import_presets_refreshes_builtin_hardware_metadata(tmp_path):
    preset = next(p for p in config.builtin_presets([]) if p.get("min_ram_gb"))
    store = config.Store(home=tmp_path)
    custom = {**preset["values"], "max_context": 1234}
    store.save_profile(
        preset["name"], custom, builtin=True, arch=None, min_vram_gb=preset["min_vram_gb"],
        group=None,
    )
    store.import_presets()
    listed = {profile["name"]: profile for profile in store.list_profiles()}
    entry = listed[preset["name"]]
    # Metadata follows the code; the user's saved values are preserved.
    assert entry["min_ram_gb"] == preset["min_ram_gb"]
    assert entry["group"] == preset.get("group")
    assert entry["values"]["max_context"] == 1234


def _muse_info():
    gib = 2**30
    return config.ArtifactInfo(
        path="Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS-ninferall-v4.ninfer",
        ok=True,
        architecture="MuseGlimmerForCausalLM",
        max_context=131072,
        layers=52,
        attention_layers=13,
        kv_heads=2,
        head_dim=128,
        component_bytes=(
            ("text", round(10.22 * gib)),
            ("dflash2", round(1.7 * gib)),
            ("vision", round(1.2 * gib)),
        ),
        embedding_bytes=round(2.5 * gib),
        size_bytes=round(13.61 * gib),
    )


def test_optimize_plan_keeps_a_verified_12gb_muse_recipe():
    info = _muse_info()
    values = config.default_values(None)
    values.update({
        "artifact": info.path,
        "embedding_residency": "host",
        "max_context": 65536,
        "max_concurrency": 1,
    })
    gpu12 = {"ok": True, "name": "RTX 5060 Ti 12GB", "compute_cap": "12.0",
             "total_mib": 12288.0, "free_mib": 12288.0}
    memory = {"ok": True, "total_mib": 32768.0, "available_mib": 24576.0}
    plan = config.optimize_plan(info, values, gpu12, memory, min_vram_gb=12)
    assert plan["artifact_ok"] is True and plan["fit"] is True
    # The conservative preflight cannot fit 65K in its budget on a bare 12 GiB card, but the
    # official RTX 3060 12 GB recipe is preserved (host embedding + automatic DFlash2).
    assert plan["context"] == 65536
    assert plan["changed"] is False
    assert plan["values"]["embedding_residency"] == "host"


def test_muse_runtime_estimate_uses_its_kv_geometry():
    info = _muse_info()
    need = config.runtime_need_mib(65536, 1, True, info=info, kv_dtype=None, vision=False)
    # 1196 base + 64 lane + 65,536 x 13,312 bytes (13 KiB/token) = 2092 MiB.
    assert need / 1024 == pytest.approx(2092 / 1024, abs=0.02)


def test_optimize_plan_raises_context_when_vram_allows():
    info = _muse_info()
    values = config.default_values(None)
    values.update({
        "artifact": info.path,
        "embedding_residency": "host",
        "max_context": 65536,
        "max_concurrency": 1,
    })
    gpu16 = {"ok": True, "name": "RTX 4060 Ti 16GB", "compute_cap": "8.9",
             "total_mib": 16384.0, "free_mib": 16384.0}
    memory = {"ok": True, "total_mib": 32768.0, "available_mib": 24576.0}
    plan = config.optimize_plan(info, values, gpu16, memory, min_vram_gb=12)
    assert plan["changed"] is True
    assert plan["values"]["max_context"] == 131072
    assert plan["values"]["embedding_residency"] == "host"
    assert any(change["key"] == "max_context" for change in plan["changes"])


def test_optimize_plan_does_not_invent_a_context_for_an_uncalibrated_architecture():
    gib = 2**30
    info = config.ArtifactInfo(
        path="qwen38.ninfer",
        ok=True,
        architecture="Qwen3_5ForCausalLM",
        max_context=262144,
        layers=64,
        attention_layers=16,
        kv_heads=4,
        head_dim=256,
        component_bytes=(("text", round(8.0 * gib)),),
        size_bytes=round(8.0 * gib),
    )
    values = config.default_values(None)
    values.update({"artifact": info.path, "max_context": 65536, "max_concurrency": 1})
    gpu = {"ok": True, "name": "x", "compute_cap": "8.9", "total_mib": 32768.0, "free_mib": 30000.0}
    memory = {"ok": True, "total_mib": 65536.0, "available_mib": 48000.0}
    plan = config.optimize_plan(info, values, gpu, memory, min_vram_gb=16)
    assert plan["values"]["max_context"] == 65536


def _plan_moe_info():
    gib = 2**30
    return config.ArtifactInfo(
        path="qwen4-plan.ninfer",
        ok=True,
        architecture="Qwen4ExpForCausalLM",
        experts=256,
        layers=40,
        attention_layers=10,
        kv_heads=2,
        head_dim=256,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        max_context=262144,
        component_bytes=(
            ("mtp", round(0.5 * gib)),
            ("ngram", round(10.0 * gib)),
            ("text", round(20.0 * gib)),
            ("vision", round(0.8 * gib)),
        ),
        expert_bytes=round(16.0 * gib),
        embedding_bytes=round(0.5 * gib),
        size_bytes=round(31.3 * gib),
    )


def test_optimize_plan_moves_moe_experts_and_embedding_to_host_and_falls_back_to_disk_table():
    info = _plan_moe_info()
    values = config.default_values(None)
    values.update({
        "artifact": info.path,
        "expert_residency": "device",
        "ngram_residency": "ram",
        "spec": "mtp",
        "vision": True,
        "kv_dtype": "int8",
        "max_context": 16384,
        "max_concurrency": 1,
    })
    gpu12 = {"ok": True, "name": "RTX 5060 Ti 12GB", "compute_cap": "12.0",
             "total_mib": 12288.0, "free_mib": 11776.0}
    memory32 = {"ok": True, "total_mib": 32768.0, "available_mib": 24576.0}
    plan = config.optimize_plan(info, values, gpu12, memory32, min_vram_gb=32)
    assert plan["fit"] is True
    tuned = plan["values"]
    # Device experts do not fit 12 GiB; host experts do (16 GiB experts + 0.5 embedding + 0.8 vision).
    assert tuned["expert_residency"] == "host"
    assert tuned["embedding_residency"] == "host"
    # 17.3 GiB of host data leaves no room for the 10 GiB table in 23 GiB of usable RAM.
    assert tuned["ngram_residency"] == "disk"
    assert tuned["max_context"] > 16384
    assert {change["key"] for change in plan["changes"]} >= {
        "expert_residency", "embedding_residency", "ngram_residency", "max_context",
    }


def test_optimize_plan_uses_disk_experts_when_host_memory_is_short():
    info = _plan_moe_info()
    values = config.default_values(None)
    values.update({
        "artifact": info.path,
        "expert_residency": "host",
        "ngram_residency": "ram",
        "spec": "mtp",
        "vision": True,
        "kv_dtype": "int8",
        "max_context": 16384,
        "max_concurrency": 1,
    })
    gpu12 = {"ok": True, "name": "RTX 5060 Ti 12GB", "compute_cap": "12.0",
             "total_mib": 12288.0, "free_mib": 11776.0}
    memory12 = {"ok": True, "total_mib": 16384.0, "available_mib": 12000.0}
    plan = config.optimize_plan(info, values, gpu12, memory12, min_vram_gb=32)
    assert plan["fit"] is True
    assert plan["values"]["expert_residency"] == "disk"
    assert plan["values"]["ngram_residency"] == "disk"


def test_optimize_plan_without_host_memory_keeps_host_preset_unchanged():
    info = _muse_info()
    values = config.default_values(None)
    values.update({"artifact": info.path, "embedding_residency": "host", "max_context": 65536})
    gpu = {"ok": True, "name": "x", "compute_cap": "8.9", "total_mib": 16384.0, "free_mib": 16384.0}
    plan = config.optimize_plan(info, values, gpu, None, min_vram_gb=12)
    assert plan["changed"] is False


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


def test_monitor_window_is_two_seconds_and_keeps_the_previous_sample():
    from tools.launcher import launcher as launcher_app

    assert launcher_app._MONITOR_WINDOW_SECONDS == 2.0
    launcher_app._MONITOR_SAMPLES.clear()
    try:
        rate = launcher_app._windowed_rates
        # First sample: nothing to compare against yet.
        assert rate(0, 0, now=100.0) == (0.0, 1.0, 0.0, 1.0)
        # The next 2-second poll uses the previous sample as the baseline even though it is
        # just outside the 2 s window.
        prefill, seconds, decode, _ = rate(256, 512, now=102.05)
        assert (prefill, decode) == (256, 512)
        assert seconds == pytest.approx(2.05)
        # Idle: no increment, the stale sample is dropped.
        prefill, seconds, decode, _ = rate(256, 512, now=104.07)
        assert (prefill, decode) == (0, 0)
        assert seconds == pytest.approx(2.02)
        # A long gap (e.g. the page was closed) reports no rate until the next poll.
        assert rate(256, 512, now=300.0) == (0.0, 1.0, 0.0, 1.0)
        prefill, seconds, decode, _ = rate(300, 700, now=302.0)
        assert (prefill, decode) == (44, 188)
        assert seconds == pytest.approx(2.0)
    finally:
        launcher_app._MONITOR_SAMPLES.clear()
