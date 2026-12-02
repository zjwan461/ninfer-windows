"""Launcher 参数模型：命令行构造、校验与 .bat 预设等价性。"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.launcher import config


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"ninfer")
    return path


def _engine_is_real(binary: str) -> bool:
    """引擎字段的不变式：要么指向本机真实存在的 ninfer-serve.exe，要么为空。

    launcher 不许按某张卡的目录名拼一个本机并不存在的路径交出去——那既起不来，也会把
    start 的报错从「请选择引擎」误导成「引擎二进制不存在」。
    """

    return binary == "" or (binary.endswith("ninfer-serve.exe") and Path(binary).is_file())


def _values(tmp_path: Path, **overrides: object) -> dict[str, object]:
    engine = _touch(tmp_path / "bin" / "ninfer-serve.exe")
    artifact = _touch(tmp_path / "models" / "m.ninfer")
    values = config.default_values(str(engine))
    values["artifact"] = str(artifact)
    values.update(overrides)
    return values


# ------------------------------------------------------------------ 构造 argv


def test_build_argv_emits_only_set_fields(tmp_path: Path) -> None:
    values = _values(tmp_path)
    argv = config.build_argv(values)
    assert argv[0].endswith("ninfer-serve.exe")
    assert argv[1].endswith("m.ninfer")
    # 默认只带 host/port/kv-capacity，空字段一律不出现。
    assert "--host" in argv and "--port" in argv and "--kv-capacity" in argv
    for absent in ("--model-id", "--vision", "--spec", "--draft-tokens", "--prefill-chunk"):
        assert absent not in argv


def test_build_argv_bool_and_enum_order(tmp_path: Path) -> None:
    values = _values(
        tmp_path,
        model_id="qwen3.8-27b",
        vision=True,
        spec="mtp",
        draft_tokens=3,
        lm_head_draft=True,
        ngram="chain",
        max_context=262144,
    )
    argv = config.build_argv(values)
    assert argv[argv.index("--model-id") + 1] == "qwen3.8-27b"
    assert "--vision" in argv
    assert argv[argv.index("--spec") + 1] == "mtp"
    assert argv[argv.index("--draft-tokens") + 1] == "3"
    assert argv[argv.index("--max-context") + 1] == "262144"
    # 布尔开关不带值：它们后面紧跟的下一个 token 不可能是自己的值。
    assert argv[argv.index("--lm-head-draft") + 1] == "--ngram"


def test_build_argv_floats_are_compact(tmp_path: Path) -> None:
    argv = config.build_argv(_values(tmp_path, temperature=0.7, top_p=0.95))
    assert argv[argv.index("--temperature") + 1] == "0.7"
    assert argv[argv.index("--top-p") + 1] == "0.95"


def test_extra_args_pass_through(tmp_path: Path) -> None:
    argv = config.build_argv(_values(tmp_path, extra_args='--no-cuda-graph "E:\\a b\\x.json"'))
    assert argv[-2] == "--no-cuda-graph"
    assert argv[-1] == "E:\\a b\\x.json"


def test_directory_artifact_expands(tmp_path: Path) -> None:
    container = tmp_path / "models" / "qwen.ninfer"
    inner = _touch(container / "qwen.ninfer")
    values = _values(tmp_path)
    values["artifact"] = str(container)
    argv = config.build_argv(values)
    assert Path(argv[1]) == inner


# ------------------------------------------------------------------ 预设等价


def test_preset_matches_qwen_4080s_script() -> None:
    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    values = presets["Qwen3.8-27B int8 · 4080s"]
    # 与 start-qwen38-rtx4080s.bat 的固定参数逐项对照。
    expected = {
        "model_id": "qwen3.8-27b",
        "max_context": 262144,
        "kv_capacity": "auto",
        "kv_dtype": "rk4v4-e8",
        "max_concurrency": 2,
        "max_pending_requests": 10,
        "pending_timeout_ms": 600000,
        "prefill_chunk": 1024,
        "default_max_tokens": 32768,
        "spec": "mtp",
        "draft_tokens": 3,
        "lm_head_draft": True,
        "ngram": "chain",
        "preserve_thinking": True,
        "device_state_slots": 3,
        "host_state_slots": 4,
        "host_kv_mib": 4096,
        "host": "127.0.0.1",
        "port": 8080,
    }
    for key, want in expected.items():
        assert values[key] == want, key
    assert values["artifact"].endswith("qwen3_8_27b_a8.ninfer")
    assert _engine_is_real(values["engine_binary"])


def test_preset_4090_differs_only_in_documented_fields() -> None:
    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    s4080 = presets["Qwen3.8-27B int8 · 4080s"]
    s4090 = presets["Qwen3.8-27B int8 · 4090"]
    differing = {key for key in s4080 if s4080[key] != s4090[key]}
    # .bat 注释声明的差异：prefill-chunk、max-context/max-concurrency、二进制路径。
    assert differing <= {
        "artifact", "engine_binary", "max_context", "max_concurrency", "prefill_chunk"
    }


def test_bonsai_preset_enables_vision() -> None:
    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    values = presets["Bonsai2-27B VL · 4080s"]
    assert values["vision"] is True
    assert values["model_id"] == "bonsai-27b"
    assert values["max_concurrency"] == 3
    assert values["draft_tokens"] == 2


def test_bonsai_presets_share_model_thinking_budget() -> None:
    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    for name in (
        "Bonsai2-27B VL · 4080s",
        "Bonsai2-27B VL · 4090",
        "Bonsai2-27B VL · 5060Ti",
    ):
        values = presets[name]
        # 思考/输出预算是模型相关参数，不是显卡相关；三张卡的 Bonsai 预设必须一致。
        assert values["default_thinking_budget"] == 32768, name
        assert values["default_max_tokens"] == 65536, name


def test_preset_matches_bonsai_5060ti_script() -> None:
    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    values = presets["Bonsai2-27B VL · 5060Ti"]
    # 与 start-bonsai-rtx5060ti.bat 的固定参数逐项对照：16 GB 卡用 131072 x 2 lanes。
    expected = {
        "model_id": "bonsai-27b",
        "max_context": 131072,
        "kv_capacity": "auto",
        "kv_dtype": "rk4v4-e8",
        "max_concurrency": 2,
        "prefill_chunk": 768,
        "default_max_tokens": 65536,
        # Thinking is the point of this model: keep a deep ceiling (32K) and enough total output
        # for the answer (64K). The budget is a ceiling, so easy requests still stop early.
        "default_thinking_budget": 32768,
        "host_kv_mib": 2048,
        "spec": "mtp",
        "draft_tokens": 2,
        "lm_head_draft": True,
        "ngram": "chain",
        "vision": True,
        "host": "127.0.0.1",
        "port": 8080,
    }
    for key, want in expected.items():
        assert values[key] == want, key
    assert values["artifact"].endswith("bonsai2-27b.ninfer")


# ------------------------------------------------------------------ 校验


def test_validate_requires_artifact_and_engine(tmp_path: Path) -> None:
    values = config.default_values()
    values["engine_binary"] = ""
    values["artifact"] = ""
    errors, _ = config.validate(values)
    assert any("引擎" in error for error in errors)
    assert any("模型" in error for error in errors)


def test_validate_rejects_concurrency_and_dflash2_draft(tmp_path: Path) -> None:
    errors, _ = config.validate(_values(tmp_path, max_concurrency=9))
    assert any("1–8" in error for error in errors)

    errors, _ = config.validate(_values(tmp_path, spec="dflash2", draft_tokens=16))
    assert any("1–15" in error for error in errors)


def test_validate_requires_draft_tokens_with_spec(tmp_path: Path) -> None:
    errors, _ = config.validate(_values(tmp_path, spec="mtp"))
    assert any("draft-tokens" in error for error in errors)


def test_validate_cross_field_rules(tmp_path: Path) -> None:
    errors, _ = config.validate(_values(tmp_path, auto_save_evicted=True))
    assert any("slot-save-path" in error for error in errors)

    errors, _ = config.validate(_values(tmp_path, no_thinking=True, default_thinking_budget=512))
    assert any("default-thinking-budget" in error for error in errors)


def test_validate_warnings_do_not_block(tmp_path: Path) -> None:
    errors, warnings = config.validate(
        _values(tmp_path, draft_tokens=3, ngram_n=3, vision_max_tokens=4096)
    )
    assert errors == []
    joined = " ".join(warnings)
    assert "--spec" in joined and "n-gram" in joined and "--vision" in joined


def test_validate_context_ceiling_warns(tmp_path: Path) -> None:
    errors, warnings = config.validate(_values(tmp_path, max_context=999999))
    assert errors == []
    assert any("超过" in warning for warning in warnings)


# ------------------------------------------------------------------ 收敛与拆分


def test_normalize_coerces_types(tmp_path: Path) -> None:
    values, errors = config.normalize(
        {
            "max_concurrency": "4",
            "kv_capacity": "",
            "svision": None,
            "vision": "true",
            "kv_dtype": "fp8",
        }
    )
    assert errors == []
    assert values["max_concurrency"] == 4
    assert values["kv_capacity"] == "auto"
    assert values["vision"] is True
    assert values["kv_dtype"] == "fp8"


def test_normalize_rejects_bad_enum_and_number() -> None:
    _, errors = config.normalize({"kv_dtype": "int9"})
    assert any("kv-dtype" in error for error in errors)

    _, errors = config.normalize({"max_context": "abc"})
    assert any("整数" in error for error in errors)


def test_display_command_quotes_spaces(tmp_path: Path) -> None:
    argv = [str(tmp_path / "a b" / "ninfer-serve.exe"), str(tmp_path / "x y.ninfer")]
    assert '"' in config.display_command(argv)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", []),
        ("--no-cuda-graph", ["--no-cuda-graph"]),
        ('--chat-template "E:\\my dir\\t.jinja"', ["--chat-template", "E:\\my dir\\t.jinja"]),
    ],
)
def test_split_extra_args(text: str, expected: list[str]) -> None:
    assert config.split_extra_args(text) == expected


# ------------------------------------------------------------ 引擎构建标识


def test_engine_identity_prefers_variant_version(tmp_path: Path) -> None:
    variant = tmp_path / "dist" / "ninfer-windows-sm89-x64-0.7.0" / "sm80-rtx4080s"
    variant.mkdir(parents=True)
    (variant / "VERSION").write_text("0.7.0-rtx4080s\n", encoding="utf-8")
    exe = variant / "ninfer-serve.exe"
    exe.write_bytes(b"x")
    assert config.engine_identity(str(exe)) == "0.7.0-rtx4080s"


def test_engine_identity_falls_back_to_build_dir(tmp_path: Path) -> None:
    """build 目录没有 VERSION 时退化为目录名，不拿仓库级标签充数。"""

    apps = tmp_path / "build-4080s" / "apps"
    apps.mkdir(parents=True)
    exe = apps / "ninfer-serve.exe"
    exe.write_bytes(b"x")
    identity = config.engine_identity(str(exe))
    assert identity == "build-4080s"
    assert identity != "0.7.0-sm89"


def test_engine_identity_empty_without_engine() -> None:
    assert config.engine_identity(None) == ""
    assert config.engine_identity("") == ""


# --------------------------------------------------------- artifact 能力校验


def _info(components: tuple[str, ...], proposal: bool = True) -> config.ArtifactInfo:
    return config.ArtifactInfo(path="x.ninfer", ok=True, components=components, proposal=proposal)


def test_capability_errors_blocks_missing_spec_component() -> None:
    """Bonsai 只有 mtp：--spec dflash / dflash2 必须被拦住（引擎会 FATAL: missing component）。"""

    bonsai = _info(("mtp", "proposal", "text", "vision"))
    errors = config.capability_errors({"spec": "dflash", "draft_tokens": 2}, bonsai)
    assert len(errors) == 1
    assert "dflash" in errors[0]
    assert "mtp" in errors[0]

    assert config.capability_errors({"spec": "mtp", "draft_tokens": 2}, bonsai) == []


def test_capability_errors_allows_qwen_dflash2() -> None:
    qwen = _info(("dflash2", "mtp", "proposal", "text", "vision"))
    assert config.capability_errors({"spec": "dflash2", "draft_tokens": 7}, qwen) == []
    # DFlash（v1）面向 35B-A3B，Qwen3.8 产物里没有该组件。
    errors = config.capability_errors({"spec": "dflash", "draft_tokens": 7}, qwen)
    assert len(errors) == 1 and "dflash2" in errors[0]


def test_capability_errors_vision_and_proposal() -> None:
    text_only = _info(("mtp", "text"), proposal=False)
    errors = config.capability_errors({"vision": True, "lm_head_draft": True, "spec": "mtp"}, text_only)
    assert any("vision" in error for error in errors)
    assert any("proposal" in error for error in errors)


def test_capability_errors_accepts_proposal_section() -> None:
    with_proposal = _info(("mtp", "text"), proposal=True)
    assert config.capability_errors({"lm_head_draft": True, "spec": "mtp", "draft_tokens": 3}, with_proposal) == []


def test_inspect_artifact_reports_error_for_non_artifact(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.ninfer"
    bogus.write_bytes(b"not a v3 artifact")
    info = config.inspect_artifact(str(bogus))
    assert info.ok is False
    assert info.error


def test_inspect_artifact_names_a_malformed_text_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """text 成员不是对象时要直说，而不是把 AttributeError 报成「无法解析 artifact 目录」。"""

    from tools.artifact import reader

    class _Directory:
        components = {"text": ["not", "an", "object"]}
        metadata = {"name": "broken"}

    class _Artifact:
        def __init__(self, _path: str) -> None:
            self.directory = _Directory()

        def close(self) -> None:
            pass

    monkeypatch.setattr(reader, "Artifact", _Artifact)
    info = config.inspect_artifact(str(_touch(tmp_path / "malformed.ninfer")))
    assert info.ok is False
    assert "text 组件" in info.error


def test_validate_warns_when_artifact_unreadable(tmp_path: Path) -> None:
    values = _values(tmp_path)  # _touch 写入的是假产物，读取器会拒绝
    errors, warnings = config.validate(values)
    assert not any("组件" in error for error in errors)
    assert any("跳过能力校验" in warning for warning in warnings)


# ------------------------------------------------------------ 自定义参数行


def test_custom_args_are_appended_in_order(tmp_path: Path) -> None:
    values = _values(
        tmp_path,
        custom_args=[
            {"flag": "--experimental-thing", "value": "42"},
            {"flag": "--another-flag", "value": ""},
        ],
    )
    argv = config.build_argv(values)
    assert argv[-3:] == ["--experimental-thing", "42", "--another-flag"]


def test_custom_args_precede_extra_args(tmp_path: Path) -> None:
    values = _values(
        tmp_path,
        custom_args=[{"flag": "--one", "value": "1"}],
        extra_args="--two 2",
    )
    argv = config.build_argv(values)
    assert argv[-4:] == ["--one", "1", "--two", "2"]


def test_custom_args_validation() -> None:
    rows, errors = config.normalize_custom_args([{"flag": "-x", "value": ""}])
    assert rows == [] and any("--flag" in error for error in errors)

    rows, errors = config.normalize_custom_args([{"flag": "", "value": "x"}])
    assert rows == [] and errors == []  # 空行静默忽略

    rows, errors = config.normalize_custom_args("not-a-list")
    assert rows == [] and errors


def test_validate_warns_on_custom_arg_duplicates(tmp_path: Path) -> None:
    values = _values(
        tmp_path,
        custom_args=[{"flag": "--port", "value": "9999"}, {"flag": "--port", "value": "1"}],
    )
    errors, warnings = config.validate(values)
    assert errors == []
    joined = " ".join(warnings)
    assert "重名" in joined and "重复" in joined


def test_normalize_keeps_custom_args() -> None:
    normalized, errors = config.normalize({"custom_args": [{"flag": "--foo", "value": "bar"}]})
    assert errors == []
    assert normalized["custom_args"] == [{"flag": "--foo", "value": "bar"}]
    assert config.default_values()["custom_args"] == []


@pytest.mark.parametrize(
    "filename, required, forbidden",
    [
        ("bonsai2-27b.ninfer", ("mtp", "vision"), ("dflash", "dflash2")),
        ("qwen3_8_27b_a8.ninfer", ("mtp", "dflash2"), ("dflash",)),
    ],
)
def test_local_artifacts_component_surface(
    filename: str, required: tuple[str, ...], forbidden: tuple[str, ...]
) -> None:
    """对真实产物核对组件面；本机没有该产物时跳过。"""

    path = config.resolve_artifact(filename)
    if not Path(path).is_file():
        pytest.skip(f"{filename} not present")
    info = config.inspect_artifact(path)
    assert info.ok, info.error
    for component in required:
        assert component in info.components, (filename, info.components)
    for component in forbidden:
        assert component not in info.components, (filename, info.components)
    assert info.proposal is True
    assert info.max_context is not None

# --------------------------------------------------------------------- .bat 对照

_SCRIPT_PAIRS = (
    ("start-bonsai25-rtx4080s.bat", "Bonsai2.5-27B VL · 4080s"),
    ("start-bonsai25-rtx4090.bat", "Bonsai2.5-27B VL · 4090"),
    ("start-bonsai25-rtx5060ti.bat", "Bonsai2.5-27B VL · 5060Ti"),
    ("start-bonsai-rtx4080s.bat", "Bonsai2-27B VL · 4080s"),
    ("start-bonsai-rtx4090.bat", "Bonsai2-27B VL · 4090"),
    ("start-bonsai-rtx5060ti.bat", "Bonsai2-27B VL · 5060Ti"),
)


def _pairs(tokens: list[str]) -> set[tuple[str, str]]:
    """argv 令牌 → (flag, value) 集合；布尔开关的值记为空串。

    比较用集合而非序列：脚本按「网络/容量/投机」的人读顺序写，预设按 FIELDS 的分组顺序生成，
    两者对 serve 等价，顺序不是不变式，内容才是。
    """

    pairs: set[tuple[str, str]] = set()
    index = 0
    while index < len(tokens):
        flag = tokens[index]
        if not flag.startswith("--"):
            index += 1
            continue
        value = ""
        if index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
            value = tokens[index + 1]
            index += 1
        pairs.add((flag, value))
        index += 1
    return pairs


def _script_args(path: Path) -> list[str]:
    """一个 start-*.bat 里传给 serve 的固定参数（不含二进制、模型与 %EXTRA%）。"""

    text = path.read_text(encoding="utf-8")
    start = text.index('"%NINFER_SERVER%" "%MODEL%"')
    body = text[start:].split("%EXTRA%")[0]
    body = body.split('"%MODEL%"', 1)[1]
    body = body.replace("^", " ").replace("\r", " ").replace("\n", " ")
    return body.split()


@pytest.mark.parametrize(("script", "preset_name"), _SCRIPT_PAIRS)
def test_script_matches_launcher_preset(script: str, preset_name: str) -> None:
    """.bat 可以独立使用，预设又要在界面里等价 —— 两边任何一处改了都必须同步。

    脚本解析出来的是 ``--flag value`` 序列；预设走 ``build_argv`` 得到同样的序列，逐项比较即可
    发现漂移（历史上这两份是各写各的）。
    """

    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    values = dict(presets[preset_name])
    # 脚本里的模型固定是同目录 models\ 下的默认名，预设指向解析出来的绝对路径。
    values["artifact"] = ""
    argv = config.build_argv(values)
    expected = argv[1:]  # 去掉二进制
    assert _pairs(_script_args(config.REPO_ROOT / script)) == _pairs(expected)


# ---------------------------------------------------------------- 按卡推荐预设


def _preset_names() -> list[str]:
    return [preset["name"] for preset in config.builtin_presets()]


@pytest.mark.parametrize(
    ("gpu", "want_card"),
    (
        ({"ok": True, "name": "NVIDIA GeForce RTX 4080 SUPER", "total_mib": 24564}, "4080s"),
        ({"ok": True, "name": "NVIDIA GeForce RTX 4090", "total_mib": 24564}, "4090"),
        ({"ok": True, "name": "NVIDIA GeForce RTX 5060 Ti", "total_mib": 16311}, "5060Ti"),
        # 型号认不出就按显存分档，且只会往更保守的一档归：16 GB → 5060Ti，24 GB → 4090。
        ({"ok": True, "name": "Tesla V100", "total_mib": 16384}, "5060Ti"),
        ({"ok": True, "name": "Tesla A10", "total_mib": 24576}, "4090"),
        ({"ok": True, "name": "NVIDIA RTX 6000 Ada", "total_mib": 49140}, "4080s"),
        # 型号和显存都拿不到（MIG 切片）时不猜，保持界面原样。
        ({"ok": False, "name": "NVIDIA H20-3e", "total_mib": None}, None),
        ({"ok": False}, None),
        (None, None),
    ),
)
def test_suggest_preset_by_card(gpu: dict[str, object] | None, want_card: str | None) -> None:
    names = _preset_names()
    suggested = config.suggest_preset(gpu, names)
    if want_card is None:
        assert suggested is None
        return
    assert suggested is not None
    assert suggested in names
    assert suggested.endswith("· " + want_card)
    # 推荐出来的必须是 2.5（当前代），2.0 的预设还在但不该被推荐。
    assert suggested.startswith("Bonsai2.5-27B")


def test_suggest_preset_prefers_available_family() -> None:
    """2.5 的预设没导入时退回到 2.0，而不是给一个点不动的名字。"""

    names = [name for name in _preset_names() if not name.startswith("Bonsai2.5")]
    gpu = {"ok": True, "name": "NVIDIA GeForce RTX 4080 SUPER", "total_mib": 24564}
    assert config.suggest_preset(gpu, names) == "Bonsai2-27B VL · 4080s"


def test_catalog_lists_bonsai25_and_its_preset() -> None:
    entries = {entry["filename"]: entry for entry in config.MODEL_CATALOG}
    entry = entries["bonsai25-VL-MTP.ninfer"]
    assert entry["repo"] == "zjwan461/bonsai2.5-27b-ninfer"
    assert entry["preset"] in _preset_names()
    # 目录里标注的预设必须是真实存在的，否则界面上的「使用预设」是个死链接。
    # DSpine 的两个预设只在对应的 artifact 装在同目录时才生成（见 builtin_presets），
    # 目录里那条因此允许缺席。
    conditional = {"Qwen3.8-27B int8 + DSpine · 4080s"}
    names = set(_preset_names())
    for item in config.MODEL_CATALOG:
        preset = item["preset"]
        if preset and preset not in conditional:
            assert preset in names, item["filename"]


def test_preset_matches_gsq_rco_5060ti_script() -> None:
    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    values = presets["GSQ-RCO IQ3_S · 5060Ti"]
    # 与 start-gsqrco-rtx5060ti.bat 的固定参数逐项对照（顺序不敏感，内容必须一致）。
    expected = {
        "model_id": "qwen3.8-27b-gsq-rco",
        "max_context": 49152,
        "kv_capacity": 49152,
        "kv_dtype": "rk4v4-e8",
        "max_concurrency": 2,
        "prefill_chunk": 768,
        "default_max_tokens": 32768,
        "spec": "mtp",
        "draft_tokens": 2,
        "host": "127.0.0.1",
        "port": 8080,
    }
    for key, want in expected.items():
        assert values[key] == want, key
    # 全功能产物带 indexed proposal head，但 12 GiB 主干上实测收益在噪声内，预设仍不传
    # --lm-head-draft，把 0.33 GiB 留给上下文。
    assert values["lm_head_draft"] is None
    assert values["artifact"].endswith("Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer")
    assert _engine_is_real(values["engine_binary"])


def test_preset_gsq_rco_contexts_follow_card_memory() -> None:
    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    small = presets["GSQ-RCO IQ3_S · 5060Ti"]
    medium = presets["GSQ-RCO IQ3_S · 4090"]
    large = presets["GSQ-RCO IQ3_S · 4080s"]
    # 16 GB 卡必须写死容量：auto 会多留 1 GiB 余量，实测起不来。
    assert small["kv_capacity"] == 49152
    assert medium["kv_capacity"] == "auto"
    assert large["kv_capacity"] == "auto"
    assert small["max_context"] < medium["max_context"] < large["max_context"]
    for values in (small, medium, large):
        assert values["spec"] == "mtp"
        assert values["draft_tokens"] == 2
        assert values["lm_head_draft"] is None


@pytest.mark.parametrize("quant", ("IQ3_S", "IQ3_XXS", "IQ2_S"))
def test_preset_gsq_rco_covers_every_quantization(quant: str) -> None:
    """三档量化都要有预设（三张卡各一份），否则下拉里只有 IQ3_S 可选。"""

    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    artifact = f"Qwen3.8-27B-GSQ-RCO-{quant}.ninfer"
    for card in ("4080s", "4090", "5060Ti"):
        name = f"GSQ-RCO {quant} · {card}"
        assert name in presets, name
        values = presets[name]
        assert values["artifact"].replace("\\", "/").endswith(artifact)
        assert values["model_id"] == "qwen3.8-27b-gsq-rco"


def test_preset_gsq_rco_quants_share_card_tuning() -> None:
    """同一张卡上三档量化只换 artifact，其余参数保持一致（避免三份手写漂移）。"""

    presets = {preset["name"]: preset["values"] for preset in config.builtin_presets()}
    for card in ("4080s", "4090", "5060Ti"):
        baseline = dict(presets[f"GSQ-RCO IQ3_S · {card}"])
        baseline.pop("artifact")
        for quant in ("IQ3_XXS", "IQ2_S"):
            other = dict(presets[f"GSQ-RCO {quant} · {card}"])
            other.pop("artifact")
            assert other == baseline, (card, quant)


def test_card_info_marks_guessed_cards_and_low_memory() -> None:
    # 精确型号：不提示。
    known = config.card_info({"ok": True, "name": "NVIDIA GeForce RTX 5060 Ti", "total_mib": 16311})
    assert known["card"] == "5060Ti"
    assert known["exact"] is True
    assert known["note"] is None

    # 型号认不出、按显存归类：给出 card 但标注是猜的，界面据此提示核对。
    guessed = config.card_info({"ok": True, "name": "Tesla A10", "total_mib": 24576})
    assert guessed["card"] == "4090"
    assert guessed["exact"] is False
    assert guessed["note"] and "Tesla A10" in guessed["note"]

    # 显存低于预设覆盖范围：标记 low_memory，界面不自动套用预设。
    small = config.card_info({"ok": True, "name": "NVIDIA GeForce RTX 4060", "total_mib": 8188})
    assert small["card"] == "5060Ti"
    assert small["low_memory"] is True
    assert "低于预设覆盖范围" in small["note"]

    # 读不到显卡：没有卡型，也不显示过滤提示之外的猜测。
    unknown = config.card_info({"ok": False, "name": None, "total_mib": None})
    assert unknown["card"] is None
    assert unknown["note"] and "nvidia-smi" in unknown["note"]


def test_runtime_need_grows_with_context_and_lanes() -> None:
    base = config.runtime_need_mib(32768, 2)
    assert config.runtime_need_mib(65536, 2) > base
    assert config.runtime_need_mib(32768, 4) > base
    assert config.runtime_need_mib(32768, 2, spec=True) > base


def test_suggest_context_matches_the_measured_16gb_ceiling() -> None:
    # 16 GB 卡、12.13 GiB 权重：扣掉 --kv-capacity auto 的 1 GiB 与 512 MiB 安全余量后，
    # 运行时大约剩 2.3 GiB；实测这一档 81920×2 能起、98304×2 报显存不足。
    available = 16311 - 12410 - 1024 - 512
    suggested = config.suggest_context(available, 2, limit=262144)
    assert suggested is not None
    assert 32768 <= suggested <= 81920
    assert suggested % 4096 == 0
    # 同一块余量下，并发 4 只能拿到一半左右的上下文。
    assert config.suggest_context(available, 4, limit=262144) < suggested
    # 上限必须遵守 artifact 自己声明的上下文。
    assert config.suggest_context(999999, 1, limit=32768) == 32768
    # 余量不足时不给建议。
    assert config.suggest_context(600, 1, limit=262144) is None


def test_estimate_fit_flags_shortfall_and_suggests_context() -> None:
    values = {"max_context": 131072, "max_concurrency": 2, "spec": "", "kv_capacity": "auto"}
    tight = config.estimate_fit(4200, values, limit=262144)
    assert tight["ok"] is False
    assert tight["note"] and "显存" in tight["note"]
    assert tight["suggested"] and tight["suggested"] < 131072

    loose = config.estimate_fit(12000, values, limit=262144)
    assert loose["ok"] is True
    assert loose["note"] is None

    spec = config.estimate_fit(4200, {**values, "spec": "mtp"}, limit=262144)
    assert spec["need_mib"] > tight["need_mib"]

    # 显式给了 KV 容量时引擎不再留 auto 余量，估算也不该扣。
    explicit = config.estimate_fit(4200, {**values, "kv_capacity": 32768}, limit=262144)
    assert explicit["free_mib"] > tight["free_mib"]


def test_artifact_info_carries_the_file_size_for_the_preflight() -> None:
    info = config.inspect_artifact(config.resolve_artifact("bonsai25.ninfer"))
    if not info.ok:
        pytest.skip("no local bonsai25 artifact to inspect")
    assert info.size_bytes > 0
    assert info.to_json()["size_bytes"] == info.size_bytes


def test_launcher_accepts_an_engine_path_from_the_bootstrap() -> None:
    from tools.launcher.launcher import build_parser

    # bootstrap.ps1 的引导流程用 --engine 交付用户的选择；launcher 再把它写进设置。
    args = build_parser().parse_args(["--engine", r"D:\NInfer\sm128-rtx4090\ninfer-serve.exe"])
    assert args.engine == r"D:\NInfer\sm128-rtx4090\ninfer-serve.exe"
    assert build_parser().parse_args([]).engine is None


def test_default_engine_binary_never_fabricates_a_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NINFER_SERVER", raising=False)
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    # 本机没有任何构建产物时必须是空串；返回一个按卡型目录拼出来的伪路径会让启动报错
    # 变成「引擎二进制不存在」，把用户引向错误的排查方向。
    assert config.default_engine_binary() == ""
    exe = _touch(tmp_path / "build-4080s" / "apps" / "ninfer-serve.exe")
    assert config.default_engine_binary() == str(exe)
