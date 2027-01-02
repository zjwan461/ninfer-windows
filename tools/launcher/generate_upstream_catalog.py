"""Regenerate ``upstream_catalog.py`` from the upstream model catalog and config files.

The launcher lists every model artifact the engine supports. The upstream repository keeps that
list in ``scripts/model-catalog.txt`` (which artifact, where it is published, its size, the config
file that starts it, and which table/drafter it needs) and keeps the launch settings in
``configs/*.ini``. This script turns those two sources into ``tools/launcher/upstream_catalog.py``
so a fork sync only has to rerun it::

    python -m tools.launcher.generate_upstream_catalog

Every model row becomes a download-catalog entry and a preset in ``builtin_presets``. The preset's
overrides come from the row's config file (option names map to the launcher's field definitions),
its ``min_vram_gb`` tier is read from the card requirement the config's comment states, its
``min_ram_gb`` is derived from the pinned host memory stated for host-expert configs (plus system
headroom), and its ``arch`` is set where the config asks for a particular build. A model whose
``needs`` column names a table carries that table in ``requires`` so the launcher downloads the
model and its required companion together. Non-model rows (n-gram/Engram tables, drafters, loop
adapters) become companion download entries without a preset.
"""

from __future__ import annotations

import pathlib
import math
import pprint
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from tools.launcher import config  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
CATALOG_FILE = ROOT / "scripts" / "model-catalog.txt"
CONFIG_DIR = ROOT / "configs"
OUTPUT = pathlib.Path(__file__).resolve().parent / "upstream_catalog.py"

#: Minimum GPU memory tier that an upstream config's comment states for the card it was measured
#: on. Card tiers the launcher has to filter and recommend by come from here (reviewed against the
#: comments; rerun this generator and revisit the map after an upstream sync adds configs).
TIER_BY_CONFIG = {
    "bonsai2-27b-dflash2.ini": 24,
    "bonsai2.5-27b-mtp.ini": 24,
    "loyal-6gb.ini": 12,
    "qwen3.8-27b-iq3s.ini": 24,
    "qwen3.8-27b-abliterated.ini": 24,
    "qwen3.8-27b-hauhaucs.ini": 24,
    "qwen3.8-27b-crack.ini": 24,
    "qwen3.6-35b-a3b-nvfp4.ini": 24,
    "qwen3.8-flash-next-host.ini": 24,
    "qwen4-35b-a3b.ini": 24,
    "qwen4-35b-a3b-host.ini": 24,
    "edge0-120b-q3k-device.ini": 48,
    "edge0-145b-q3k-host.ini": 24,
    "edge0-145b-nvfp4-disk.ini": 24,
    "gemma4-26b-a4b.ini": 24,
    "gemma4-31b.ini": 24,
    "flint-host.ini": 16,
    "nemochonk-nano-host.ini": 24,
    "nemochonk-nano-stq-host.ini": 24,
    "nemochonk-nano-stq-3bit-host.ini": 24,
    "nemochonk-nano-uncensored-host.ini": 24,
    "nemochonk-flash-uncensored-host.ini": 96,
    "deepseek-v4.1-flash-1214-iq1_m-host.ini": 24,
    "deepseek-v4.1-flash-1214-host.ini": 24,
    "deepseek-v4.1-flash-1214-uncensored-host.ini": 24,
    "deepseek-v4.1-flash-host.ini": 24,
    "deepseek-v4.1-flash-coder-host.ini": 24,
    "hy4.1-flash-host.ini": 24,
    "hy4.1-flash-2.4bit-host.ini": 24,
    "neutrino-2.ini": 8,
    "inkling2-mini.ini": 24,
    "dexter-1.ini": 8,
    "muse-glimmer.ini": 24,
    "muse-glimmer-uncensored.ini": 24,
    "muse-glimmer-stq4.ini": 24,
    "muse-glimmer-stq.ini": 16,
    "muse-glimmer-iq3_xxs.ini": 16,
    "muse-glimmer-iq2_s.ini": 12,
    "muse-glimmer-iq2_xs.ini": 12,
    "loyal-puli.ini": 24,
    "loyal-puli-tq1-g.ini": 16,
}

#: Host memory (GiB, as stated in the config comments) for configs whose routed experts live in
#: pinned host memory. The preset's ``min_ram_gb`` adds a small system headroom and, when one config
#: template serves several quantizations, scales the stated amount by the artifact size ratio.
RAM_BY_CONFIG = {
    "deepseek-v4.1-flash-1214-host.ini": 123.0,
    "deepseek-v4.1-flash-1214-iq1_m-host.ini": 107.0,
    "deepseek-v4.1-flash-1214-uncensored-host.ini": 123.0,
    "deepseek-v4.1-flash-coder-host.ini": 61.5,
    "deepseek-v4.1-flash-host.ini": 106.7,
    "edge0-145b-q3k-host.ini": 40.1,
    "flint-host.ini": 21.5,
    "gemma4-26b-a4b-host.ini": 13.0,
    "hy4.1-flash-2.4bit-host.ini": 41.2,
    "hy4.1-flash-2.4bit-two-gpus.ini": 41.2,
    "hy4.1-flash-host.ini": 34.8,
    "inkling2-mini-host.ini": 13.1,
    "nemochonk-flash-uncensored-host.ini": 210.0,
    "nemochonk-nano-host.ini": 44.6,
    "nemochonk-nano-stq-3bit-host.ini": 31.6,
    "nemochonk-nano-stq-host.ini": 26.4,
    "nemochonk-nano-uncensored-host.ini": 44.6,
    "qwen3.8-flash-next-host.ini": 34.0,
    "qwen4-35b-a3b-host.ini": 34.0,
}

#: Free host memory left for Windows and other applications on top of the pinned experts.
RAM_HEADROOM_GB = 4.0

#: Configs whose weights need a particular build; the preset hides itself on other architectures.
ARCH_BY_CONFIG = {
    "qwen3.6-35b-a3b-nvfp4.ini": "sm120a",
}

#: Catalog model rows that name no config file: the launch settings the release carries.
NO_CONFIG = {
    "qwen38-27b": {"model_id": "qwen3.8-27b", "vision": True, "min_vram_gb": 24},
    "qwen36-35b-a3b": {"model_id": "qwen3.6-35b-a3b", "vision": True, "min_vram_gb": 24},
    "qwen36-27b": {"model_id": "qwen3.6-27b", "vision": True, "min_vram_gb": 24},
    "gemma4-31b-heretic": {"model_id": "gemma4-31b-heretic", "vision": True, "min_vram_gb": 24},
}

#: Row-format alternatives for one architecture's shared table. Only tables that are known to
#: have the same geometry and hash constants belong to the same family. The tags name model
#: labels for which that table must not be offered.
TABLE_VARIANT_INFO = {
    "qwen4-35b-a3b-ngram-bf16": {
        "table_family": "qwen4-35b-a3b",
        "format": "BF16",
        "variant_note": "推荐；质量最好",
    },
    "qwen4-35b-a3b-ngram-q8_0": {
        "table_family": "qwen4-35b-a3b",
        "format": "Q8_0",
        "variant_note": "仅在磁盘紧张时使用；质量可能下降",
    },
    "qwen4-35b-a3b-ngram-iq4_nl": {
        "table_family": "qwen4-35b-a3b",
        "format": "IQ4_NL",
        "variant_note": "仅在 Q8_0 也放不下时使用；GSQ-RCO 版不可用",
        "incompatible_tags": ["GSQ-RCO"],
    },
}


def group_for(key: str) -> str:
    """Model family for the download and preset dropdowns."""

    for prefix, group in (
        ("qwen38-27b", "Qwen3.8-27B"),
        ("qwen36-35b-a3b", "Qwen3.6-35B-A3B"),
        ("qwen36-27b", "Qwen3.6-27B"),
        ("bonsai2.5-", "Ternary Bonsai 2.5"),
        ("bonsai2-", "Ternary Bonsai 2"),
        ("loyal-6gb", "Loyal 6GB"),
        ("flash-next", "Qwen3.8-Flash-Next"),
        ("looped-flash-next", "Qwen3.8-Flash-Next"),
        ("qwen4-35b-a3b", "Qwen4-35B-A3B"),
        ("looped-qwen4-35b-a3b", "Qwen4-35B-A3B"),
        ("edge0-120b", "Edge0-120B"),
        ("edge0-145b", "Edge0-145B"),
        ("gemma4-26b", "Gemma 4 26B-A4B"),
        ("gemma4-31b", "Gemma 4 31B"),
        ("flint", "Flint"),
        ("nemochonk-nano", "Mistral 5 Nano"),
        ("nemochonk-flash", "Mistral 5 Flash"),
        ("deepseek-v41-flash-1214", "DeepSeek-V4.1-Flash 1214"),
        ("deepseek-v41-flash", "DeepSeek-V4.1-Flash"),
        ("hy41-flash", "Hy4.1-flash"),
        ("neutrino-2", "Neutrino-2"),
        ("inkling2-mini", "Inkling 2 Mini"),
        ("tess-4.5", "Tess 4.5"),
        ("dexter-1", "Dexter-1"),
        ("muse-glimmer", "Muse Glimmer 1.5"),
        ("loyal-puli", "Loyal Puli 1.5"),
        ("looped-qwen38-27b", "Qwen3.8-27B"),
    ):
        if key.startswith(prefix):
            return group
    return "Other"


def parse_ini(path: pathlib.Path) -> dict[str, str]:
    opts: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith(";") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        opts[key.strip()] = value.strip()
    return opts


def read_catalog() -> list[list[str]]:
    rows = []
    for line in CATALOG_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) != 10:
            raise SystemExit(f"unexpected catalog row: {line!r}")
        rows.append(parts)
    return rows


def preset_label(title: str) -> str:
    """Catalog title → short preset label (drops the recommendation/marketing tails)."""

    text = title
    for tail in (
        ", the official artifact (recommended)",
        ", the official artifact",
        ", mouse control (recommended)",
        ", mouse control",
        ", with DFly2.1 drafts",
        " (recommended)",
    ):
        text = text.replace(tail, "")
    return text.replace(", ", " ").strip()


def build() -> tuple[list[dict], list[dict]]:
    rows = read_catalog()
    by_key = {row[0]: row for row in rows}
    field_by_cli = {fld.cli: fld for fld in config.FIELDS if fld.cli}
    catalog: list[dict] = []
    presets: list[dict] = []
    names: set[str] = set()
    used_titles: dict[str, str] = {}

    for key, kind, repo, _revision, filename, size, _sha, needs, cfg, title in rows:
        group = group_for(key)
        entry: dict = {
            "key": key,
            "kind": kind,
            "label": title,
            "repo": repo,
            "filename": filename,
            "size_gb": round(int(size) / 1e9, 2),
            "size_bytes": int(size),
            "preset": "",
            "group": group,
        }
        notes: list[str] = []
        if kind != "model":
            notes.append({"table": "n-gram/Engram 表", "drafter": "独立 drafter artifact（--draft-model）",
                          "adapter": "loop 适配器 overlay（--loop-adapter）"}.get(kind, kind))
            entry["note"] = "；".join(notes) + "；仅放在 Hugging Face，未镜像到 ModelScope"
            variant = TABLE_VARIANT_INFO.get(key)
            if variant:
                for field, value in variant.items():
                    entry[field] = list(value) if isinstance(value, (list, tuple)) else value
            catalog.append(entry)
            continue

        preset_name = ""
        table = None
        config_model = ""
        if cfg != "-":
            ini = parse_ini(CONFIG_DIR / cfg)
            config_model = pathlib.PurePosixPath(str(ini.get("model") or "").replace("\\", "/")).name
            overrides: dict = {}
            for opt, raw in ini.items():
                if opt == "model":
                    continue
                if opt == "ngram-table":
                    table = pathlib.PurePosixPath(raw.replace("\\", "/")).name
                    continue
                fld = field_by_cli.get("--" + opt)
                if fld is None:
                    raise SystemExit(f"{cfg}: option --{opt} has no launcher field")
                overrides[fld.key] = config.coerce(fld, raw)
            overrides.setdefault("max_concurrency", 1)
            if "model-id" not in ini:
                overrides["model_id"] = key
            if table is None and needs != "-" and by_key.get(needs, ["", ""])[1] == "table":
                table = by_key[needs][4]
        else:
            spec = NO_CONFIG.get(key)
            if spec is None:
                raise SystemExit(f"{key}: model row without config and without NO_CONFIG entry")
            overrides = {k: v for k, v in spec.items() if k not in ("min_vram_gb",)}
            table = None
            if needs != "-" and by_key.get(needs, ["", ""])[1] == "table":
                table = by_key[needs][4]

        tier = TIER_BY_CONFIG.get(cfg) if cfg != "-" else NO_CONFIG[key].get("min_vram_gb")
        min_ram_gb = None
        if str(overrides.get("expert_residency") or "") == "host":
            if cfg in RAM_BY_CONFIG:
                # Configs such as qwen4-35b-a3b-host.ini are shared by several quantizations; the
                # comment states the pinned size for the config's own model. Scale by the catalog
                # weight ratio when the row names a different artifact (same architecture).
                target_model = next(
                    (row for row in rows if row[1] == "model" and row[4] == config_model),
                    None,
                )
                if target_model is None:
                    target_model = next(
                        (row for row in rows if row[1] == "model" and row[8] == cfg),
                        None,
                    )
                ratio = 1.0
                if target_model is not None and int(target_model[5]) > 0:
                    ratio = int(size) / int(target_model[5])
                min_ram_gb = math.ceil(RAM_BY_CONFIG[cfg] * ratio + RAM_HEADROOM_GB)
            else:
                # No reviewed figure for this host config: its full artifact size is a safe
                # (conservative) upper bound for the pinned expert bytes.
                min_ram_gb = math.ceil(int(size) / 1e9 + RAM_HEADROOM_GB)
        label = preset_label(title) or title
        name = f"{label}（≥{tier} GB）" if tier else label
        if name in names:
            name = f"{label}（{key}）" + (f"（≥{tier} GB）" if tier else "")
        if name in names:
            raise SystemExit(f"duplicate preset name: {name}")
        names.add(name)
        used_titles[key] = name

        preset = {
            "name": name,
            "group": group,
            "arch": ARCH_BY_CONFIG.get(cfg) if cfg != "-" else None,
            "min_vram_gb": tier,
            "min_ram_gb": min_ram_gb,
            "artifact": filename,
            "ngram_table": table,
            "overrides": overrides,
        }
        presets.append(preset)
        if kind == "model" and needs != "-":
            target = by_key.get(needs)
            if target is not None and target[1] == "table":
                entry["requires"] = [needs]
        entry["preset"] = name
        note = f"上游目录 {key}"
        if cfg != "-":
            note += f"；预设按 configs/{cfg}"
        if table:
            note += f"；需要配套表 {table}"
        entry["note"] = note + "；仅放在 Hugging Face，未镜像到 ModelScope"
        catalog.append(entry)

    return catalog, presets


def render(catalog: list[dict], presets: list[dict]) -> str:
    lines = [
        '"""Every engine-supported upstream model: download catalog and presets.',
        "",
        "Generated by ``tools/launcher/generate_upstream_catalog.py`` from ``scripts/model-catalog.txt``",
        "and ``configs/*.ini``. Do not edit by hand; rerun the generator after an upstream sync.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "CATALOG: tuple[dict, ...] = " + pprint.pformat(tuple(catalog), width=100, sort_dicts=False),
        "",
        "PRESETS: tuple[dict, ...] = " + pprint.pformat(tuple(presets), width=100, sort_dicts=False),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    catalog, presets = build()
    OUTPUT.write_text(render(catalog, presets), encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {len(catalog)} catalog entries, {len(presets)} presets")


if __name__ == "__main__":
    main()
