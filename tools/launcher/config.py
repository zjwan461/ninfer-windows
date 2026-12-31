"""NInfer Launcher（WebUI）的配置模型。

这里是 serve 参数面的唯一来源：前端表单由 ``FIELDS`` 生成，校验与子进程命令行
也由同一份定义构造，避免 UI 与命令行漂移。

分层：

- ``Field`` / ``FIELDS``：参数元数据（分组、控件类型、校验范围、依赖关系）；
- ``validate``：语义校验，返回 (errors, warnings)；
- ``build_argv``：把参数字典变成 ``ninfer-serve.exe`` 的完整 argv；
- ``Store``：profile / 设置的持久化；
- ``builtin_presets``：仓库 ``start-*.bat`` 的等价档案（三张卡、每个模型族的全部量化）。
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from . import upstream_catalog

REPO_ROOT = Path(__file__).resolve().parents[2]

UI_PORT = 8100

#: 上下文超过该值时给出警告（Qwen3.8/Bonsai 的 artifact 声明上限，serve 会拒绝更大值）。
CONTEXT_CEILING = 262144

#: 模型下载使用的 Hugging Face 端点与镜像。
DEFAULT_HF_ENDPOINT = "https://huggingface.co"
HF_MIRRORS: tuple[tuple[str, str], ...] = (
    ("https://huggingface.co", "huggingface.co（官方）"),
    ("https://hf-mirror.com", "hf-mirror.com（国内镜像）"),
)

#: 「下载」页的官方产物清单。``size_gb`` 是**与 Hugging Face 文件页同一个口径**的十进制 GB
#: （字节数 / 1e9，2026-12-16 用 ``/api/models/<repo>/tree/main`` 逐个核对（含新换的 Qwen4 两档与无审查版））；括号里的字节数是核对
#: 依据，不要换算成 GiB——换过去会显示成 6.56 而 HF 页面写 7.05，用户会以为两边对不上。
#: ``preset`` 是开箱可用的内置档案（空表示要用同架构档案换 artifact）。
MODEL_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "label": "Ternary Bonsai 2.5 27B（v2，文本+视觉+MTP，推荐）",
        "repo": "zjwan461/bonsai2.5-27b-ninfer",
        "filename": "bonsai25-VL-MTP-v2.ninfer",
        "size_gb": 6.48,  # 6 478 166 784 B
        "preset": "Bonsai2.5-27B VL（≥32 GB）",
        "note": "v2 在转换时把 Prism 的 Hadamard 旋转折进权重，当前引擎可直接加载；"
                "文本、视觉、MTP 与 indexed proposal head 同在一个文件；"
                "v2 之前的 bonsai25*.ninfer 配置里带 prism_hadamard，当前引擎不认，也已从仓库删除",
    },
    {
        "label": "Qwen3.8-27B int8 prefill（带 MTP 与 DFlash2，推荐）",
        "repo": "zjwan461/Qwen3.8-27B-NInfer-int8",
        "filename": "qwen3_8_27b_a8.ninfer",
        "size_gb": 20.44,  # 20 437 521 664 B
        "preset": "Qwen3.8-27B int8（≥32 GB）",
        "note": "Q4/Q5 权重 + int8 prefill，带 MTP 与 DFlash2（可直接用内置预设）",
    },
    {
        "label": "Qwen3.8-27B DSpine 草稿模型（独立 drafter，配 a8 主模型）",
        "repo": "zjwan461/Qwen3.8-27B-NInfer-int8",
        "filename": "qwen3_8_27b_dspine-drafter.ninfer",
        "size_gb": 2.43,  # 2 434 027 008 B
        "preset": "Qwen3.8-27B int8 + DSpine（≥32 GB）",
        "note": "当前引擎要求 drafter 是独立 artifact（--spec dspine --draft-model，--draft-tokens 15）；"
                "主模型用同仓库的 qwen3_8_27b_a8.ninfer；旧的一体式 qwen3_8_27b_dspine.ninfer 已不可用并已删除",
    },
    {
        "label": "Qwen3.8-27B GSQ-RCO IQ3_S（GGUF 块，全功能，推荐）",
        "repo": "zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer",
        "filename": "Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer",
        "size_gb": 13.67,  # 13 674 133 760 B
        "preset": "GSQ-RCO IQ3_S（≥32 GB）",
        "note": "llama.cpp 的 ggml 块直接沿用（IQ3_S/IQ4_XS/IQ3_XXS 混合 3.5 bpw）；"
                "一个文件同时带文本、视觉塔、MTP 草稿和 indexed proposal head；"
                "需要含 GGUF 块支持的引擎构建（0.8.0 起；更早的构建要切 feat/gsq-rco 分支）",
    },
    {
        "label": "Qwen3.8-27B GSQ-RCO IQ3_XXS（GGUF 块，全功能，省 2.6 GB）",
        "repo": "zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer",
        "filename": "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.ninfer",
        "size_gb": 11.09,  # 11 092 470 016 B
        "preset": "GSQ-RCO IQ3_XXS（≥32 GB）",
        "note": "同 IQ3_S 的四个组件，量化更激进；内置预设覆盖三张卡的 IQ3_XXS 档",
    },
    {
        "label": "Qwen3.8-27B GSQ-RCO IQ2_S（GGUF 块，全功能，最小）",
        "repo": "zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer",
        "filename": "Qwen3.8-27B-GSQ-RCO-IQ2_S.ninfer",
        "size_gb": 10.26,  # 10 257 623 296 B
        "preset": "GSQ-RCO IQ2_S（≥32 GB）",
        "note": "最小的一档，质量代价可见；长上下文优先时选它，内置预设覆盖三张卡的 IQ2_S 档",
    },
    {
        "label": "Qwen4-35B-A3B IQ4_XS/IQ4_NL（GGUF 块，带视觉与 MTP，推荐）",
        "repo": "zjwan461/Qwen4-35B-A3B-NInfer",
        "filename": "qwen4-35b-a3b-iq4xs-ninfer-v3.ninfer",
        "size_gb": 33.16,  # 33 155 511 296 B
        "preset": "Qwen4-35B-A3B IQ4_XS/IQ4_NL（≥32 GB）",
        "note": "Unsloth UD-IQ4_XS 的 GGUF 块直拷 + 内嵌 IQ4_NL 表（160,003,584 行）；"
                "文本、MTP、proposal 与视觉塔都在一个文件里；decode 240–265 tok/s",
    },
    {
        "label": "Qwen4-35B-A3B Q4/Q5 + Vision（自 safetensors 重新量化）",
        "repo": "zjwan461/Qwen4-35B-A3B-NInfer",
        "filename": "qwen4-35b-a3b-q4v-ninfer-v3.ninfer",
        "size_gb": 43.94,  # 43 937 165 312 B
        "preset": "Qwen4-35B-A3B Q4/Q5 + Vision（≥32 GB）",
        "note": "Q4/Q5 专家 + fp8 表（表 20.80 GB），带视觉与 MTP；decode 181–198 tok/s",
    },
    {
        "label": "Qwen4-35B-A3B Uncensored AD-IQ4_XS（无审查，仅 Hugging Face）",
        "repo": "zjwan461/Qwen4-35B-A3B-Uncensored-NInfer",
        "filename": "qwen4-35b-a3b-uncensored-AD-IQ4_XS.ninfer",
        "size_gb": 45.25,  # 45 246 764 800 B
        "preset": "Qwen4-35B-A3B Uncensored AD-IQ4_XS（≥32 GB）",
        "note": "AtomicChat 的无审查版 AD-IQ4_XS：IQ4_XS 专家 + Q8_0 PLE 表 + 视觉 + MTP；"
                "没有 indexed proposal head（--lm-head-draft 不可用）；只放在 Hugging Face，未镜像到 ModelScope",
    },
    {
        "label": "Qwen4-35B-A3B Uncensored AD-IQ3_S（无审查，仅 Hugging Face）",
        "repo": "zjwan461/Qwen4-35B-A3B-Uncensored-NInfer",
        "filename": "qwen4-35b-a3b-uncensored-AD-IQ3_S.ninfer",
        "size_gb": 42.18,  # 42 184 922 880 B
        "preset": "Qwen4-35B-A3B Uncensored AD-IQ3_S（≥32 GB）",
        "note": "同一无审查模型的 AD-IQ3_S：体积最小的一档，IQ3_S/IQ4_XS/Q4_K 混合；"
                "同样只放在 Hugging Face，未镜像到 ModelScope",
    },
    {
        "label": "Qwen4-35B-A3B Uncensored AD-IQ2_XS（无审查，仅 Hugging Face）",
        "repo": "zjwan461/Qwen4-35B-A3B-Uncensored-NInfer",
        "filename": "qwen4-35b-a3b-uncensored-AD-IQ2_XS.ninfer",
        "size_gb": 35.46,  # 35 460 673 280 B
        "preset": "Qwen4-35B-A3B Uncensored AD-IQ2_XS（≥24 GB）",
        "note": "同一无审查模型的 IQ2_XS：体积最小的一档，2-bit 专家（IQ2_XS/IQ2_S/IQ3_XXS 混合）；"
                "仅 Hugging Face，未镜像到 ModelScope",
    },
    {
        "label": "Qwen4-35B-A3B Uncensored AD-Q6_K（无审查，仅 Hugging Face，2 个文件）",
        "repo": "zjwan461/Qwen4-35B-A3B-Uncensored-NInfer",
        "filename": "qwen4-35b-a3b-uncensored-AD-Q6_K.ninfer",
        "size_gb": 55.00,  # 54 998 521 600 B
        "preset": "Qwen4-35B-A3B Uncensored AD-Q6_K（≥48 GB）",
        "note": "拆分产物：入口 + .part-0001，下载时会自动把续卷一起下好；"
                "Q6_K 专家 + Q8_0 投影 + Q8_0 PLE 表；仅 Hugging Face，未镜像到 ModelScope",
    },
    {
        "label": "Qwen4-35B-A3B Uncensored AD-Q8_0（无审查，仅 Hugging Face，2 个文件）",
        "repo": "zjwan461/Qwen4-35B-A3B-Uncensored-NInfer",
        "filename": "qwen4-35b-a3b-uncensored-AD-Q8_0.ninfer",
        "size_gb": 60.85,  # 60 849 575 680 B
        "preset": "Qwen4-35B-A3B Uncensored AD-Q8_0（≥48 GB）",
        "note": "拆分产物：入口 + .part-0001，下载时会自动把续卷一起下好；文本全部 Q8_0；"
                "仅 Hugging Face，未镜像到 ModelScope",
    },
)

#: 上游 ``scripts/model-catalog.txt`` 里引擎支持的全部模型与配套产物（表 / drafter / 适配器），由
#: ``tools/launcher/generate_upstream_catalog.py`` 生成；上游同步后重跑它。fork 自己的条目在前。
MODEL_CATALOG = MODEL_CATALOG + tuple(upstream_catalog.CATALOG)

GROUPS: tuple[tuple[str, str], ...] = (
    ("model", "模型"),
    ("capacity", "容量"),
    ("perf", "性能与投机解码"),
    ("cache", "KV 与会话缓存"),
    ("request", "请求默认值"),
    ("network", "网络、日志与媒体"),
)

KV_DTYPES = ("bf16", "bf16p", "fp16", "int8", "fp8", "nvfp4", "k8v4", "rk8v4", "rk4v4",
             "rk4v4-e8", "rk2v4-e8")
#: 与引擎 ``--spec`` 的取值一致。留空由引擎自动选择（artifact 带 drafter 时启用），``none``
#: 显式关闭自动投机。
SPECS = ("mtp", "dmtp", "dflash", "dflash2", "dspark", "dspine", "dfly2", "eagle3", "none")
#: 草稿不在主模型 artifact 里、必须由 --draft-model 指定的后端。
EXTERNAL_DRAFTER_SPECS = ("dspine", "dmtp")
EXTERNAL_DRAFTER_NAMES = {"dspine": "DSpine", "dmtp": "DMTP"}
LOG_LEVELS = ("trace", "debug", "info", "warning", "error", "critical", "off")


@dataclass(frozen=True)
class Field:
    """一个 serve 参数的元数据。``cli=None`` 表示不是命令行开关（位置参数/原样追加）。"""

    key: str
    group: str
    label: str
    kind: str = "text"  # text | int | float | bool | enum | path | auto_int | raw | secret
    cli: str | None = None
    default: Any = None
    choices: tuple[str, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    help: str = ""
    advanced: bool = False
    allow_empty: bool = True
    placeholder: str = ""
    #: 条件显示：{"key": "<字段>", "values": [...]} 或 {"key": "<字段>", "nonempty": True}
    show_if: dict[str, Any] | None = None
    #: enum 逐项说明：{"<choice>": {"label": 显示名, "note": 说明, "draft_tokens": 建议草稿数}}
    choice_info: dict[str, dict[str, Any]] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "group": self.group,
            "label": self.label,
            "kind": self.kind,
            "cli": self.cli,
            "default": self.default,
            "choices": list(self.choices),
            "min": self.minimum,
            "max": self.maximum,
            "help": self.help,
            "advanced": self.advanced,
            "allow_empty": self.allow_empty,
            "placeholder": self.placeholder,
            "show_if": self.show_if,
            "choice_info": self.choice_info or {},
        }


FIELDS: tuple[Field, ...] = (
    # ---------------------------------------------------------------- 模型
    Field(
        "engine_binary", "model", "引擎（ninfer-serve.exe）", kind="path", default="",
        help="启动的子进程；界面载入时按 NINFER_SERVER → build-<本机架构> → build 顺序探测"
             "本机产物，探测不到就留空，需要手动选择",
    ),
    Field(
        "artifact", "model", "模型文件（.ninfer）", kind="path", default="",
        help="v3 .ninfer 产物；拆分产物（Q6_K/Q8_0）选入口 .ninfer，续卷 .part-NNNN 必须与入口同目录；也可选包含它的目录",
    ),
    Field(
        "model_id", "model", "模型别名（--model-id）", cli="--model-id",
        placeholder="留空 = artifact 的 metadata.name",
    ),
    Field(
        "chat_template", "model", "聊天模板覆盖（--chat-template）", kind="path",
        cli="--chat-template", advanced=True,
    ),
    Field(
        "vision", "model", "启用视觉（--vision）", kind="bool", cli="--vision",
        help="启动期固定；artifact 需含 Vision 组件，之后无法再开启",
    ),
    # ---------------------------------------------------------------- 容量
    Field(
        "max_context", "capacity", "最大上下文（--max-context）", kind="int", cli="--max-context",
        minimum=1, placeholder="如 262144（artifact 上限）",
    ),
    Field(
        "kv_capacity", "capacity", "KV 池容量（--kv-capacity）", kind="auto_int",
        cli="--kv-capacity", default="auto",
        help="auto = 按实测空闲显存测算，并保留 1024 MiB 余量",
    ),
    Field(
        "kv_dtype", "capacity", "KV 数据类型（--kv-dtype）", kind="enum", cli="--kv-dtype",
        choices=KV_DTYPES, placeholder="留空 = serve/artifact 默认",
    ),
    Field(
        "max_concurrency", "capacity", "最大并发（--max-concurrency）", kind="int",
        cli="--max-concurrency", default=2, minimum=1, maximum=64,
        help="产品上限 1–8；与 --max-context 共同决定 KV 池占用",
    ),
    Field(
        "max_pending_requests", "capacity", "排队上限（--max-pending-requests）", kind="int",
        cli="--max-pending-requests", minimum=0, placeholder="serve 默认",
    ),
    Field(
        "pending_timeout_ms", "capacity", "排队超时 ms（--pending-timeout-ms）", kind="int",
        cli="--pending-timeout-ms", minimum=0, placeholder="serve 默认",
    ),
    # ---------------------------------------------------------------- 性能
    Field(
        "prefill_chunk", "perf", "prefill 分块（--prefill-chunk）", kind="int",
        cli="--prefill-chunk", minimum=1,
        placeholder="4080s 实测 1024；4090 用 1408；5060Ti 起步 768",
    ),
    Field(
        "spec", "perf", "投机解码后端（--spec）", kind="enum", cli="--spec", choices=SPECS,
        help="启动期固定；留空 = 自动（artifact 带 drafter 时引擎自行选择），none = 显式关闭",
        choice_info={
            "mtp": {
                "label": "MTP",
                "note": "共享权重的单层提案头；建议草稿 2-3；可配 --lm-head-draft。",
                "draft_tokens": 3,
            },
            "dmtp": {
                "label": "DMTP",
                "note": "Qwen4-35B-A3B 的 DMTP 草稿；建议草稿 7（2–7）；"
                        "必须用 --draft-model 指定配套的 drafter artifact。",
                "draft_tokens": 7,
            },
            "dflash": {
                "label": "DFlash",
                "note": "35B-A3B 的 DFlash 草稿；建议草稿 3-4；可配 --lm-head-draft。",
                "draft_tokens": 4,
            },
            "dflash2": {
                "label": "DFlash2",
                "note": "Qwen3.8-27B 的 DFlash2 草稿；建议草稿 7（官方评测为 8 个草稿位）；"
                        "可配 --lm-head-draft。",
                "draft_tokens": 7,
            },
            "dspine": {
                "label": "DSpine",
                "note": "块大小 16 的 DSpine 草稿；建议草稿 15；必须用全词表 head"
                        "（不支持 --lm-head-draft）；必须用 --draft-model 指定独立的 DSpine drafter artifact。",
                "draft_tokens": 15,
            },
            "dfly2": {
                "label": "DFly2",
                "note": "Hy4.1-flash 的 DFly2 草稿（artifact 的 dfly2 组件）；"
                        "建议草稿 7（1–7）。",
                "draft_tokens": 7,
            },
            "eagle3": {
                "label": "EAGLE-3",
                "note": "Neutrino-2 的 EAGLE-3 草稿头（artifact 的 eagle3 组件）；"
                        "每次一个 token；建议草稿 7（1–7）。",
                "draft_tokens": 7,
            },
            "none": {
                "label": "关闭（none）",
                "note": "显式传入 --spec none：不加载草稿头/草稿模型，即使 artifact 自带 drafter。",
            },
        },
    ),
    Field(
        "draft_tokens", "perf", "草稿 token 数（--draft-tokens）", kind="int",
        cli="--draft-tokens", minimum=1, maximum=15,
        show_if={"key": "spec", "values": [name for name in SPECS if name != "none"]},
    ),
    Field(
        "draft_model", "perf", "草稿模型（--draft-model）", kind="path",
        cli="--draft-model", show_if={"key": "spec", "values": list(EXTERNAL_DRAFTER_SPECS)},
        help="独立 drafter artifact：DSpine 或 DMTP 草稿必须是单独文件",
    ),
    Field(
        "lm_head_draft", "perf", "优化提案头（--lm-head-draft）", kind="bool",
        cli="--lm-head-draft", show_if={"key": "spec", "values": [name for name in SPECS if name != "none"]},
    ),
    Field(
        "no_cuda_graph", "perf", "禁用 CUDA Graph（--no-cuda-graph）", kind="bool",
        cli="--no-cuda-graph", advanced=True,
        help="长投机运行偶发崩溃时的规避项",
    ),
    # ---------------------------------------------------------------- 缓存
    Field(
        "device_state_slots", "cache", "设备检查点槽（--device-state-slots）", kind="int",
        cli="--device-state-slots", minimum=0, placeholder="serve 默认 = 并发数",
    ),
    Field(
        "host_state_slots", "cache", "主机状态槽（--host-state-slots）", kind="int",
        cli="--host-state-slots", minimum=0, placeholder="serve 默认 8",
    ),
    Field(
        "host_kv_mib", "cache", "主机 KV 池 MiB（--host-kv-mib）", kind="int",
        cli="--host-kv-mib", minimum=0, placeholder="serve 默认 8192（主机内存，非显存）",
    ),
    Field(
        "no_prefix_reuse", "cache", "禁用前缀复用（--no-prefix-reuse）", kind="bool",
        cli="--no-prefix-reuse",
    ),
    Field(
        "max_private_continuations", "cache", "私有续写上限（--max-private-continuations）",
        kind="int", cli="--max-private-continuations", minimum=0, advanced=True,
        placeholder="serve 默认 2×并发",
    ),
    Field(
        "max_shared_prefixes", "cache", "共享前缀上限（--max-shared-prefixes）", kind="int",
        cli="--max-shared-prefixes", minimum=0, advanced=True,
        placeholder="serve 默认 max(并发,4)",
    ),
    Field(
        "max_long_anchors_per_continuation", "cache",
        "长锚点上限（--max-long-anchors-per-continuation）", kind="int",
        cli="--max-long-anchors-per-continuation", minimum=0, advanced=True,
    ),
    Field(
        "auto_long_anchors", "cache", "自动长锚点（--auto-long-anchors）", kind="int",
        cli="--auto-long-anchors", minimum=0, advanced=True,
        placeholder="留空 = 上限值；0 关闭",
    ),
    Field(
        "slot_save_path", "cache", "会话存档目录（--slot-save-path）", kind="path",
        cli="--slot-save-path", advanced=True,
        help="启用 /slots/{id}?action=save|restore|erase",
    ),
    Field(
        "auto_save_evicted", "cache", "驱逐时自动存档（--auto-save-evicted）", kind="bool",
        cli="--auto-save-evicted", advanced=True,
        show_if={"key": "slot_save_path", "nonempty": True},
    ),
    Field(
        "response_store_max_records", "cache",
        "Responses 记录数上限（--response-store-max-records）", kind="int",
        cli="--response-store-max-records", minimum=1, advanced=True, placeholder="默认 1024",
    ),
    Field(
        "response_store_max_mib", "cache", "Responses 容量 MiB（--response-store-max-mib）",
        kind="int", cli="--response-store-max-mib", minimum=1, advanced=True, placeholder="默认 256",
    ),
    # ---------------------------------------------------------------- 请求默认
    Field(
        "default_max_tokens", "request", "默认输出上限（--default-max-tokens）", kind="int",
        cli="--default-max-tokens", minimum=1, placeholder="serve 默认 8192",
    ),
    Field(
        "default_thinking_budget", "request", "默认思考预算（--default-thinking-budget）",
        kind="int", cli="--default-thinking-budget", minimum=1,
        help="限制模型思考 token；不能与 --no-thinking 同时使用",
    ),
    Field(
        "preserve_thinking", "request", "保留历史思考（--preserve-thinking）", kind="bool",
        cli="--preserve-thinking",
    ),
    Field(
        "no_thinking", "request", "关闭思考（--no-thinking）", kind="bool", cli="--no-thinking",
    ),
    Field(
        "temperature", "request", "temperature（--temperature）", kind="float",
        cli="--temperature", minimum=0, maximum=5, advanced=True,
    ),
    Field(
        "top_p", "request", "top-p（--top-p）", kind="float", cli="--top-p",
        minimum=0, maximum=1, advanced=True,
    ),
    Field(
        "top_k", "request", "top-k（--top-k）", kind="int", cli="--top-k",
        minimum=0, advanced=True,
    ),
    Field(
        "min_p", "request", "min-p（--min-p）", kind="float", cli="--min-p",
        minimum=0, maximum=1, advanced=True,
    ),
    Field(
        "presence_penalty", "request", "存在惩罚（--presence-penalty）", kind="float",
        cli="--presence-penalty", advanced=True,
    ),
    Field(
        "frequency_penalty", "request", "频率惩罚（--frequency-penalty）", kind="float",
        cli="--frequency-penalty", advanced=True,
    ),
    Field(
        "seed", "request", "随机种子（--seed）", kind="int", cli="--seed", advanced=True,
    ),
    Field(
        "greedy", "request", "贪心解码（--greedy）", kind="bool", cli="--greedy", advanced=True,
        help="强制 temperature 0（精确 argmax）",
    ),
    # ---------------------------------------------------------------- 网络/日志/媒体
    Field(
        "host", "network", "监听地址（--host）", cli="--host", default="127.0.0.1",
    ),
    Field(
        "port", "network", "服务端口（--port）", kind="int", cli="--port", default=8080,
        minimum=1, maximum=65535,
    ),
    Field(
        "api_key", "network", "API Key（--api-key）", kind="secret", cli="--api-key",
        advanced=True,
    ),
    Field(
        "cors", "network", "启用 CORS（--cors）", kind="bool", cli="--cors", advanced=True,
    ),
    Field(
        "device", "network", "GPU 序号（--device）", kind="int", cli="--device",
        minimum=0, advanced=True,
    ),
    Field(
        "log_level", "network", "日志级别（--log-level）", kind="enum", cli="--log-level",
        choices=LOG_LEVELS, default="info",
    ),
    Field(
        "log_stats_interval_ms", "network", "吞吐日志间隔 ms（--log-stats-interval-ms）",
        kind="int", cli="--log-stats-interval-ms", minimum=0, advanced=True,
        placeholder="默认 5000；0 关闭",
    ),
    Field(
        "request_log_jsonl", "network", "请求日志文件（--request-log-jsonl）", kind="path",
        cli="--request-log-jsonl", advanced=True,
    ),
    Field(
        "context_cost_presets", "network", "上下文成本预设（--context-cost-presets）",
        kind="path", cli="--context-cost-presets", advanced=True,
    ),
    Field(
        "max_request_mib", "network", "请求体上限 MiB（--max-request-mib）", kind="int",
        cli="--max-request-mib", minimum=1, advanced=True, placeholder="默认 384",
    ),
    Field(
        "media_cache_mib", "network", "媒体缓存 MiB（--media-cache-mib）", kind="int",
        cli="--media-cache-mib", minimum=0, advanced=True, placeholder="默认 1024；0 关闭",
    ),
    Field(
        "media_live_mib", "network", "媒体在工作集 MiB（--media-live-mib）", kind="int",
        cli="--media-live-mib", minimum=0, advanced=True, placeholder="默认 2048",
    ),
    Field(
        "media_preprocess_threads", "network", "媒体预处理线程（--media-preprocess-threads）",
        kind="int", cli="--media-preprocess-threads", minimum=0, advanced=True,
        placeholder="默认 0 = 自动",
    ),
    Field(
        "kv_resident", "capacity", "稀疏注意力常驻 KV（--kv-resident）", kind="text",
        cli="--kv-resident", placeholder="N / all / auto",
        help="Qwen4/Flash-Next：每层稀疏注意力在 GPU 上保留多少位置的 KV，超出部分留 pinned RAM 给专家腾显存",
    ),
    Field(
        "kv_headroom_mib", "capacity", "KV 预留给显存（--kv-headroom-mib）", kind="int",
        cli="--kv-headroom-mib", minimum=0, advanced=True,
    ),
    Field(
        "expert_residency", "perf", "专家放置（--expert-residency，仅 MoE）", kind="enum",
        cli="--expert-residency", choices=("device", "host", "disk"),
        help="device 全进显存；host 放 pinned 内存并保留设备缓存；disk 从 artifact 文件按层读入",
    ),
    Field(
        "expert_cache_mib", "perf", "设备专家缓存（--expert-cache-mib，仅 MoE）", kind="text",
        cli="--expert-cache-mib", placeholder="auto 或 MiB",
    ),
    Field(
        "expert_dma_share", "perf", "GPU 分摊比例（--expert-dma-share，仅 MoE）", kind="text",
        cli="--expert-dma-share", placeholder="auto 或 0..1",
        help="一次 decode 的缺失专家里 GPU 拷多少，其余由 CPU 线程算",
    ),
    Field(
        "expert_cpu_threads", "perf", "CPU 专家线程（--expert-cpu-threads，仅 MoE）", kind="int",
        cli="--expert-cpu-threads", minimum=1, maximum=256, advanced=True,
    ),
    Field(
        "expert_host_mib", "perf", "pinned 专家上限（--expert-host-mib，仅 MoE）", kind="int",
        cli="--expert-host-mib", minimum=0, advanced=True,
    ),
    Field(
        "expert_mirror", "perf", "专家磁盘镜像目录（--expert-mirror，仅 MoE）", kind="path",
        cli="--expert-mirror", advanced=True,
    ),
    Field(
        "ngram_table", "cache", "外置 n-gram 表（--ngram-table）", kind="path",
        cli="--ngram-table", help="表不内嵌时指定独立的表 artifact",
    ),
    Field(
        "ngram_residency", "cache", "n-gram 表驻留（--ngram-residency）", kind="enum",
        cli="--ngram-residency", choices=("disk", "ram", "ram-hot"),
        help="默认 disk 每 token 从表文件读 16 行；表大时必须改 ram，否则解码被磁盘压死",
    ),
    Field(
        "ngram_io", "cache", "n-gram 读取方式（--ngram-io）", kind="enum",
        cli="--ngram-io", choices=("buffered", "direct", "mmap"), advanced=True,
    ),
    Field(
        "ngram_io_depth", "cache", "n-gram 并发读（--ngram-io-depth）", kind="int",
        cli="--ngram-io-depth", minimum=1, maximum=1024, advanced=True,
    ),
    Field(
        "ngram_ram_mib", "cache", "ram-hot 内存（--ngram-ram-mib）", kind="int",
        cli="--ngram-ram-mib", minimum=0, advanced=True,
    ),
    Field(
        "fast_prefill_kernel", "perf", "快速预填内核（--fast-prefill-kernel）", kind="bool",
        cli="--fast-prefill-kernel", advanced=True,
    ),
    Field(
        "adaptive_mtp", "perf", "自适应 MTP（--adaptive-mtp）", kind="bool", cli="--adaptive-mtp",
        help="每轮按草稿存活率与轮次成本在 3..--draft-tokens 之间取宽度",
    ),
    Field(
        "draft_min_p", "perf", "草稿概率下限（--draft-min-p）", kind="float",
        cli="--draft-min-p", minimum=0.0, maximum=1.0,
        help="验证到首个概率不高于此值的草稿为止；--spec 下默认 0",
    ),
    Field(
        "ngram_draft_tokens", "perf", "n-gram 抄写草稿（--ngram-draft-tokens）", kind="int",
        cli="--ngram-draft-tokens", minimum=0, maximum=63,
    ),
    Field(
        "lookup_draft_tokens", "perf", "上下文查表草稿（--lookup-draft-tokens）", kind="int",
        cli="--lookup-draft-tokens", minimum=1, maximum=63, advanced=True,
    ),
    Field(
        "mtp_attention_window", "perf", "MTP 注意力窗口（--mtp-attention-window）", kind="text",
        cli="--mtp-attention-window", placeholder="auto 或 N", advanced=True,
    ),
    # 2026-12-28 上游同步带来的新 serve 开关（类型与默认值按 docs/options.md）。
    Field(
        "fast_prefill", "perf", "快速预填（--fast-prefill）", kind="bool",
        cli="--fast-prefill",
        help="各家族默认之外的快速（有损）预填路径；解码不变",
    ),
    Field(
        "prefill_cublas", "perf", "预填走 cuBLAS（--prefill-cublas）", kind="bool",
        cli="--prefill-cublas",
        help="宽预填 GEMM 交给 cuBLAS：预填更快、perplexity 略差；配合更大的 --prefill-chunk",
    ),
    Field(
        "gguf_shared_scales", "perf", "GGUF 密集矩阵共享激活 scale（--gguf-shared-scales）",
        kind="bool", cli="--gguf-shared-scales",
        help="GGUF 权重密集矩阵乘的激活按每 128 值一个 scale（而非 32）；只影响超过 64 列的 pass",
    ),
    Field(
        "bos_expert_guard", "perf", "BOS 专家保护（--bos-expert-guard）", kind="bool",
        cli="--bos-expert-guard",
        help="DeepSeek-V4.1-Flash-1214：固定首 token 的 22 个路由专家，避免短提示答坏；有损",
    ),
    Field(
        "draft_confidence", "perf", "草稿置信度阈值（--draft-confidence）", kind="float",
        cli="--draft-confidence", minimum=0.0, maximum=1.0,
        help="DFly2 / DSpark：只验证到第一个置信度低于该值的草稿；0 = 全部验证",
    ),
    Field(
        "lora", "perf", "LoRA / 方向适配器（--lora）", kind="text",
        cli="--lora", placeholder="FNAME[,FNAME...]",
        help="适配器文件名列表（逗号分隔）；OpenUncensored 方向适配器、Muse Glimmer / Mistral 5 LoRA",
    ),
    Field(
        "lora_scaled", "perf", "带缩放的适配器（--lora-scaled）", kind="text",
        cli="--lora-scaled", placeholder="FNAME:SCALE[,...]",
        help="每个适配器带缩放（逗号分隔）；与 --lora 二选一",
    ),
    Field(
        "lora_init_without_apply", "perf", "仅初始化适配器不应用（--lora-init-without-apply）",
        kind="bool", cli="--lora-init-without-apply",
    ),
    Field(
        "kv_recall", "capacity", "KV 召回（--kv-recall）", kind="int",
        cli="--kv-recall", minimum=0,
        help="Qwen3.5 核心单卡：decode 时每层读最近 4096 token + 查询最看重的 N 个更旧 token"
             "（按 64 分页）；有损；0 = 关闭",
    ),
    Field(
        "model_io", "capacity", "模型文件读取方式（--model-io）", kind="enum",
        cli="--model-io", choices=("auto", "direct", "buffered"),
        help="auto = 通常 direct（跳过系统文件缓存），Windows 网络共享上改走 buffered",
    ),
    Field(
        "embedding_residency", "capacity", "输入嵌入驻留（--embedding-residency）", kind="enum",
        cli="--embedding-residency", choices=("auto", "device", "host"),
        help="输入 token 嵌入放显存（device）还是 pinned 主机内存（host，每步经总线读取）",
    ),
    Field(
        "reasoning_loop", "request", "推理循环（--reasoning-loop）", kind="enum",
        cli="--reasoning-loop", choices=("off", "stop", "conclude"),
        help="off = 关闭；stop = 结束回答；conclude = 收尾思考后再答",
    ),
    # 上游 configs/*.ini 用到的其余 serve 开关（生成 upstream_catalog.py 的预设也靠这些字段）。
    Field(
        "devices", "capacity", "多卡流水线设备（--devices）", kind="text", cli="--devices",
        placeholder="0,1", advanced=True,
        help="每张列出的 CUDA 设备一个 pipeline stage（2–8 张；Mistral 5 固定 2 张）",
    ),
    Field(
        "tensor_parallel", "capacity", "张量并行（--tensor-parallel）", kind="bool",
        cli="--tensor-parallel", advanced=True,
        help="配合 --devices：每层按 GDN/注意力头与专家切到各卡，而不是按层分阶段",
    ),
    Field(
        "disk_kv_path", "cache", "磁盘 KV 目录（--disk-kv-path）", kind="path", cli="--disk-kv-path",
        advanced=True, help="把 KV 页放磁盘的目录；配合 --disk-kv-gib",
    ),
    Field(
        "disk_kv_gib", "cache", "磁盘 KV 容量（--disk-kv-gib）", kind="int", cli="--disk-kv-gib",
        minimum=1, placeholder="默认 64", advanced=True,
    ),
    Field(
        "disk_kv_restore", "cache", "启动时恢复磁盘 KV（--disk-kv-restore）", kind="bool",
        cli="--disk-kv-restore", advanced=True,
    ),
    Field(
        "gdn_state_fp16", "capacity", "GDN 状态 FP16（--gdn-state-fp16）", kind="bool",
        cli="--gdn-state-fp16", advanced=True,
        help="Qwen3.5 核心 / Flash-Next / Qwen4：GDN 递归状态用 FP16 而不是 FP32",
    ),
    Field(
        "loop_adapter", "model", "循环适配器（--loop-adapter）", kind="path", cli="--loop-adapter",
        advanced=True,
        help="叠加到 Qwen3.5 稠密 / Flash-Next / Qwen4-35B-A3B / DeepSeek-V4.1 的 loop 适配器 artifact"
             "（或 OWNER/REPO[:FILE]）",
    ),
    Field(
        "rope_yarn", "capacity", "YaRN 位置缩放（--rope-yarn）", kind="bool", cli="--rope-yarn",
        advanced=True,
        help="超过原生窗口时按 --max-context / 原生窗口 的 factor 用 YaRN",
    ),
    Field(
        "vision_max_merged", "perf", "单条媒体合并 token 上限（--vision-max-merged）", kind="int",
        cli="--vision-max-merged", minimum=1, advanced=True, placeholder="默认 16384",
    ),
    Field(
        "vision_residency", "perf", "视觉塔驻留（--vision-residency）", kind="enum",
        cli="--vision-residency", choices=("auto", "resident", "overlay", "cpu"), advanced=True,
        help="auto = 专家不在显存时用 overlay，否则 resident",
    ),
    Field(
        "extra_args", "network", "额外参数（原样追加）", kind="raw", advanced=True,
        placeholder='例如 --no-cuda-graph "E:\\path\\x.json"',
        help="按 Windows 习惯拆分后原样追加到命令行末尾；未知参数会让 serve 报错",
    ),
)

FIELD_BY_KEY: dict[str, Field] = {f.key: f for f in FIELDS}

#: 不是 serve 开关的键（位置参数或原样追加）。
PSEUDO_KEYS = ("engine_binary", "artifact", "extra_args")

_BOOL_TRUE = {"1", "true", "yes", "on", "是"}
_BOOL_FALSE = {"0", "false", "no", "off", "否", ""}


# --------------------------------------------------------------------------- 路径


def launcher_home() -> Path:
    """launcher 的用户级目录（profiles/settings/日志）。"""

    env = os.environ.get("NINFER_LAUNCHER_HOME")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "NInfer-Launcher"


def engine_identity(engine_binary: str | None) -> str:
    """引擎的构建标识（界面角标用）：显示二进制实际来自哪个包/档位，而不是仓库标签。

    仓库根的 ``VERSION`` 是产品级标签（``0.7.0-sm89``），一个源码树里的二进制无法从它推出
    自己属于哪个档位，因此这里只认三种来源：

    1. 引擎同目录的 ``VERSION``（``dist/.../sm80-rtx4080s/VERSION`` → ``0.7.0-rtx4080s``）；
    2. ``dist/<包>/VERSION``（产品级标签 ``0.7.0-sm89``），且引擎确实位于该 dist 包内；
    3. 都不匹配时退化为构建目录名（``build-sm89``），不臆造版本号。
    """

    if not engine_binary:
        return ""
    path = Path(engine_binary)

    sibling = path.parent / "VERSION"
    if sibling.is_file():
        try:
            text = sibling.read_text(encoding="utf-8").strip()
            if text:
                return text
        except OSError:
            pass

    dist_root = REPO_ROOT / "dist"
    relative = None
    if dist_root.is_dir():
        try:
            relative = path.resolve().relative_to(dist_root.resolve())
        except (ValueError, OSError):
            relative = None
    if relative is not None and len(relative.parts) >= 3:
        package_version = dist_root / relative.parts[0] / "VERSION"
        if package_version.is_file():
            try:
                text = package_version.read_text(encoding="utf-8").strip()
                if text:
                    return text
            except OSError:
                pass

    return path.parent.parent.name or path.parent.name


def default_engine_binary() -> str:
    """按优先级探测本机引擎二进制（NINFER_SERVER 优先，其次仓库内构建产物）。

    一个都不存在时返回空串：绝不返回一个「按某张卡的目录名拼出来、但本机没有」的路径。
    那条路径既不能在界面上跑，也会让 start 的报错从「请选择 ninfer-serve.exe」退化成
    「引擎二进制不存在：<伪路径>」，把用户引到错误的排查方向上。
    """

    env = os.environ.get("NINFER_SERVER")
    if env and Path(env).is_file():
        return str(Path(env))

    # 先按本机算力找对应构建（build-sm89 / build-sm120a），再退回任何已有的构建目录。
    arch = gpu_arch(read_gpu_quick())
    candidates: list[Path] = []
    if arch:
        candidates.append(REPO_ROOT / f"build-{arch}" / "apps" / "ninfer-serve.exe")
    for name in ("build", "build-sm86", "build-sm89", "build-sm120a"):
        candidates.append(REPO_ROOT / name / "apps" / "ninfer-serve.exe")
    dist = REPO_ROOT / "dist"
    if dist.is_dir():
        try:
            for package in sorted(dist.glob("ninfer-*")):
                if not package.is_dir():
                    continue
                for variant in sorted(part for part in package.iterdir() if part.is_dir()):
                    candidates.append(variant / "ninfer-serve.exe")
        except OSError:
            pass

    for path in candidates:
        if path.is_file():
            return str(path)
    return ""



def resolve_engine(saved: str | None = None) -> str:
    """本机该用的引擎：先按架构探测本地构建（build-sm89 等），再退回保存过的路径。

    bootstrap 启动时把选中的引擎写进 settings；这里保证即使有人直接运行 launcher（没有
    bootstrap），工程里刚编好的 build-smXX 也会被用上，而不是一份过期的下载产物。
    """

    detected = default_engine_binary()
    if detected:
        return detected
    if saved and Path(saved).is_file():
        return saved
    return ""

def default_models_roots() -> list[str]:
    """常见模型目录：环境变量、仓库内、同盘根目录的 models、用户目录。"""

    candidates: list[Path] = []
    env = os.environ.get("NINFER_MODEL_DIR")
    if env:
        candidates.append(Path(env))
    candidates += [REPO_ROOT / "models", REPO_ROOT / "out"]
    # 仓库所在盘的根目录（例如仓库在 E:\workspaces\..., 模型放在 E:\models）。
    if REPO_ROOT.anchor:
        candidates.append(Path(REPO_ROOT.anchor) / "models")
    candidates.append(Path.home() / "models")

    out: list[str] = []
    seen: set[str] = set()
    for root in candidates:
        try:
            text = str(root)
            key = text.lower()
            if key in seen or not Path(text).is_dir():
                continue
            seen.add(key)
            out.append(text)
        except OSError:
            continue
    return out or [str(REPO_ROOT / "models")]


def scan_models(roots: Iterable[str]) -> list[dict[str, Any]]:
    """列出 roots 下的 .ninfer（含一层子目录，兼容 ``<name>/<name>.ninfer`` 容器）。

    拆分产物只列入口（续卷名 ``<入口>.part-NNNN`` 不是 ``*.ninfer``），``size`` 是入口加
    全部续卷的总字节，``parts`` 是续卷个数，界面据此显示真实体积。
    """

    found: dict[str, dict[str, Any]] = {}
    for raw_root in roots:
        root = Path(raw_root)
        if not root.is_dir():
            continue
        try:
            paths = list(root.glob("*.ninfer")) + list(root.glob("*/*.ninfer"))
        except OSError:
            continue
        for path in paths:
            try:
                if not path.is_file():
                    continue
                stat = path.stat()
            except OSError:
                continue
            key = str(path.resolve())
            info = inspect_artifact(str(path))
            size = info.size_bytes if info.ok and info.size_bytes else stat.st_size
            found[key] = {
                "path": str(path),
                "name": path.name,
                "size": size,
                "parts": len(info.parts) if info.ok else 0,
                "mtime": stat.st_mtime,
                "root": str(root),
            }
    return sorted(found.values(), key=lambda item: item["path"].lower())


def resolve_artifact(name: str, roots: Iterable[str] | None = None) -> str:
    """在模型根目录里解析 ``name``，支持文件与同名容器目录两种布局。"""

    roots = list(roots) if roots else default_models_roots()
    for raw_root in roots:
        root = Path(raw_root)
        for candidate in (root / name, root / name / name):
            if candidate.is_file():
                return str(candidate)
        try:
            for candidate in root.glob(f"*/{name}"):
                if candidate.is_file():
                    return str(candidate)
        except OSError:
            continue
    return str(Path(roots[0]) / name) if roots else name


def expand_artifact(path: str) -> str:
    """目录 → 其中的第一个 ``*.ninfer``（与 start-*.bat 的行为一致）。"""

    if not path:
        return path
    candidate = Path(path)
    if candidate.is_dir():
        try:
            for item in sorted(candidate.glob("*.ninfer")):
                if item.is_file():
                    return str(item)
        except OSError:
            pass
    return path


# ---------------------------------------------------------------- artifact 能力


@dataclass(frozen=True)
class ArtifactInfo:
    """从 v3 artifact 目录里读到的最小能力信息（组件、架构、上下文上限）。"""

    path: str
    ok: bool
    name: str = ""
    components: tuple[str, ...] = ()
    architecture: str = ""
    max_context: int | None = None
    #: artifact 全部文件的大小（字节，入口 + 续卷）；显存预检从「当前空闲」里扣掉这块权重。
    size_bytes: int = 0
    #: 拆分产物的续卷文件名（入口目录 files[1:]），按目录顺序；单文件产物为空。
    parts: tuple[str, ...] = ()
    #: 缺失或字节数不符的续卷文件名；非空说明产物不完整、引擎加载会失败。
    missing_parts: tuple[str, ...] = ()
    #: ``--lm-head-draft`` 用的是 text 组件里的 proposal 成员，不是顶层组件。
    proposal: bool = False
    #: 文本配置里的路由专家数。0 表示稠密模型：``--expert-residency`` 一类的开关对它没有意义。
    experts: int = 0
    #: 文本层数；其中全注意力层数（KV 缓存只给这些层，其余是 Gated DeltaNet）。
    layers: int = 0
    attention_layers: int = 0
    #: 全注意力的 KV 头数与每头维度；KV 缓存每 token 的字节数由它们算。
    kv_heads: int = 0
    head_dim: int = 0
    #: Flash-Next 稀疏注意力的 indexer：每层每 token 的 pooled keys 是 FP32、按压缩比缩小。
    indexer_head_dim: int = 0
    indexer_compress_ratio: int = 0
    #: 各组件绑定的权重字节（按 bindings 的组件前缀汇总、对象去重）；显存按启用组件累加。
    component_bytes: tuple[tuple[str, int], ...] = ()
    #: 路由专家权重字节（text 内路径含 experts 段的 bindings）：--expert-residency host/disk 时不进显存。
    expert_bytes: int = 0
    #: 输入 token 嵌入权重字节：--embedding-residency host 时放 pinned 主机内存。
    embedding_bytes: int = 0
    error: str = ""

    @property
    def has_experts(self) -> bool:
        """是否 MoE：只有带路由专家的 artifact 才认 ``--expert-residency`` 一族开关。"""
        return self.experts > 0

    @property
    def speculative_backends(self) -> tuple[str, ...]:
        return tuple(
            name
            for name in ("mtp", "dflash", "dflash2", "dspark", "dspine", "dfly2", "eagle3")
            if name in self.components
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "ok": self.ok,
            "name": self.name,
            "components": list(self.components),
            "speculative_backends": list(self.speculative_backends),
            "architecture": self.architecture,
            "experts": self.experts,
            "max_context": self.max_context,
            "size_bytes": self.size_bytes,
            "parts": list(self.parts),
            "missing_parts": list(self.missing_parts),
            "proposal": self.proposal,
            "expert_bytes": self.expert_bytes,
            "embedding_bytes": self.embedding_bytes,
            "error": self.error,
        }


#: 拆分产物的续卷名：``<入口>.part-NNNN``（writer 的命名规则）。
_PART_FILE = re.compile(r"\.part-\d{4,}$")

#: (路径, mtime_ns, 大小, 续卷状态) → 能力信息；读目录 JSON 很便宜，但表单预览会频繁调用。
_ARTIFACT_CACHE: dict[tuple[str, int, int, tuple[tuple[str, int, int], ...]], ArtifactInfo] = {}


def _continuation_signature(entry: Path) -> tuple[tuple[str, int, int], ...]:
    """续卷文件的 (名字, 大小, mtime)；补下或改动续卷后缓存的入口信息要重新读。"""

    try:
        candidates = entry.parent.glob(entry.name + ".part-*")
        rows: list[tuple[str, int, int]] = []
        for item in candidates:
            if not _PART_FILE.search(item.name):
                continue
            try:
                stat = item.stat()
            except OSError:
                continue
            rows.append((item.name, stat.st_size, stat.st_mtime_ns))
    except OSError:
        return ()
    return tuple(sorted(rows))


def _component_weight_bytes(directory: Any) -> tuple[tuple[str, int], ...]:
    """把 bindings 按组件前缀（text / vision / mtp / ngram / dflash2 / proposal …）汇总成字节数。

    同一个对象可能被多个参数分片引用，这里按对象去重；只统计绑定到组件的权重，
    tokenizer 之类的资源不计。显存预检据此只算这次启动真正启用的组件。
    """

    objects = {str(obj.id): int(obj.bytes) for obj in directory.objects}
    per_component: dict[str, set[str]] = {}
    for key, binding in directory.bindings.items():
        if not isinstance(binding, dict):
            continue
        component = str(key).split("/", 1)[0]
        refs = per_component.setdefault(component, set())
        if binding.get("object"):
            refs.add(str(binding["object"]))
        for part in binding.get("parts") or []:
            if isinstance(part, dict) and part.get("object"):
                refs.add(str(part["object"]))
    return tuple(
        (component, sum(objects.get(object_id, 0) for object_id in ids))
        for component, ids in sorted(per_component.items())
    )


def _selected_binding_bytes(directory: Any, select: Any) -> int:
    """Sum the unique objects referenced by bindings whose key ``select`` accepts."""

    objects = {str(obj.id): int(obj.bytes) for obj in directory.objects}
    refs: set[str] = set()
    for key, binding in directory.bindings.items():
        if not select(str(key)) or not isinstance(binding, dict):
            continue
        if binding.get("object"):
            refs.add(str(binding["object"]))
        for part in binding.get("parts") or []:
            if isinstance(part, dict) and part.get("object"):
                refs.add(str(part["object"]))
    return sum(objects.get(object_id, 0) for object_id in refs)


def _is_expert_binding(key: str) -> bool:
    return key.startswith("text/") and "experts" in key.split("/")


def _is_embedding_binding(key: str) -> bool:
    return key.startswith("text/") and any(
        part in ("token_embedding", "tok_embeddings", "embed_tokens") for part in key.split("/")
    )


def inspect_artifact(path: str) -> ArtifactInfo:
    """用项目自带的 artifact 读取器列组件；失败只返回错误，不抛异常。"""

    resolved = expand_artifact(path)
    if not resolved:
        return ArtifactInfo(path="", ok=False, error="未选择模型文件")
    try:
        stat = Path(resolved).stat()
    except OSError as exc:
        return ArtifactInfo(path=resolved, ok=False, error=f"无法访问：{exc}")

    key = (resolved, stat.st_mtime_ns, stat.st_size, _continuation_signature(Path(resolved)))
    cached = _ARTIFACT_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        from tools.artifact.reader import Artifact  # 延迟导入：仅在选择模型文件时需要
        from tools.artifact.framing import PAYLOAD_ALIGNMENT
    except Exception as exc:  # noqa: BLE001 - 读取器缺失不应让 launcher 起不来
        return ArtifactInfo(path=resolved, ok=False, error=f"artifact 读取器不可用：{exc}")

    try:
        artifact = Artifact(resolved)
    except Exception as exc:  # noqa: BLE001 - 非 v3 产物、损坏文件都走这里
        return ArtifactInfo(path=resolved, ok=False, error=str(exc))

    try:
        components = tuple(sorted(artifact.directory.components))
        name = str(artifact.directory.metadata.get("name") or "")
        text_component = artifact.directory.components.get("text") or {}
        if not isinstance(text_component, dict):
            # 目录里的 text 成员形状不对时直说，而不是让 .get 抛 AttributeError 被外层吞成
            # 一个「无法解析 artifact 目录」的笼统错误。
            raise ValueError("text 组件不是对象，无法读取模型能力")
        text_config = text_component.get("config") or {}
        proposal = bool(text_component.get("proposal"))
        raw_experts = text_config.get("num_experts")
        experts = int(raw_experts) if isinstance(raw_experts, (int, float)) else 0
        if experts == 0 and text_config.get("moe_intermediate_size"):
            experts = 1  # 有 MoE 中间维但没写专家数：仍按 MoE 处理
        architectures = text_config.get("architectures") or []
        architecture = str(architectures[0]) if architectures else ""
        max_context = text_config.get("max_position_embeddings")
        max_context = int(max_context) if isinstance(max_context, (int, float)) else None
        raw_layers = text_config.get("num_hidden_layers")
        layers = int(raw_layers) if isinstance(raw_layers, (int, float)) else 0
        layer_types = text_config.get("layer_types")
        if isinstance(layer_types, (list, tuple)):
            attention_layers = sum(1 for item in layer_types if str(item) == "full_attention")
        elif isinstance(layer_types, dict):
            raw_attention = layer_types.get("full_attention")
            attention_layers = int(raw_attention) if isinstance(raw_attention, (int, float)) else 0
        else:
            attention_layers = 0
        if attention_layers <= 0:
            attention_layers = layers
        raw_kv_heads = text_config.get("num_key_value_heads")
        kv_heads = int(raw_kv_heads) if isinstance(raw_kv_heads, (int, float)) else 0
        raw_head_dim = text_config.get("head_dim")
        head_dim = int(raw_head_dim) if isinstance(raw_head_dim, (int, float)) else 0
        raw_indexer_dim = text_config.get("indexer_head_dim")
        indexer_head_dim = (
            int(raw_indexer_dim) if isinstance(raw_indexer_dim, (int, float)) else 0
        )
        raw_indexer_ratio = text_config.get("indexer_compress_ratio")
        indexer_compress_ratio = (
            int(raw_indexer_ratio) if isinstance(raw_indexer_ratio, (int, float)) else 0
        )
        component_bytes = _component_weight_bytes(artifact.directory)
        expert_bytes = _selected_binding_bytes(artifact.directory, _is_expert_binding)
        embedding_bytes = _selected_binding_bytes(artifact.directory, _is_embedding_binding)
        files = artifact.directory.files
        parts = tuple(str(file.path) for file in files[1:])
        missing: list[str] = []
        for file in files[1:]:
            continuation = Path(resolved).parent / str(file.path)
            try:
                actual = continuation.stat().st_size
            except OSError:
                missing.append(str(file.path))
                continue
            if actual != PAYLOAD_ALIGNMENT + int(file.payload_bytes):
                missing.append(str(file.path))
        total_bytes = int(artifact.file_bytes)
    except Exception as exc:  # noqa: BLE001
        return ArtifactInfo(path=resolved, ok=False, error=f"无法解析 artifact 目录：{exc}")
    finally:
        try:
            artifact.close()
        except Exception:  # noqa: BLE001
            pass

    info = ArtifactInfo(
        path=resolved,
        ok=True,
        name=name,
        components=components,
        architecture=architecture,
        experts=experts,
        max_context=max_context,
        layers=layers,
        attention_layers=attention_layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        indexer_head_dim=indexer_head_dim,
        indexer_compress_ratio=indexer_compress_ratio,
        component_bytes=component_bytes,
        expert_bytes=expert_bytes,
        embedding_bytes=embedding_bytes,
        size_bytes=total_bytes,
        parts=parts,
        missing_parts=tuple(missing),
        proposal=proposal,
    )
    _ARTIFACT_CACHE[key] = info
    return info


def capability_errors(values: dict[str, Any], info: ArtifactInfo) -> list[str]:
    """按 artifact 实际组件校验 --spec / --vision / --lm-head-draft。

    引擎在加载阶段用 ``directory.component(name)`` 取组件，缺失就抛
    ``missing component <name>``；提前在这里拦住可以省掉一次几十秒的加载失败。
    """

    errors: list[str] = []
    components = info.components
    available = "、".join(components) if components else "无"

    if values.get("vision") and "vision" not in components:
        errors.append(f"该 artifact 不含 vision 组件，不能启用 --vision（组件：{available}）")

    spec = str(values.get("spec") or "")
    # DSpine and DMTP are not components of the main artifact: the engine takes their drafter
    # from --draft-model (an artifact whose only component is dspine / dmtp).  validate() checks
    # that pair.
    if spec and spec != "none" and spec not in EXTERNAL_DRAFTER_SPECS and spec not in components:
        backends = info.speculative_backends
        hint = "、".join(backends) if backends else "无"
        errors.append(f"该 artifact 不含 {spec} 组件，不能使用 --spec {spec}（可用投机后端：{hint}）")

    if values.get("lm_head_draft") and not info.proposal:
        errors.append(
            f"该 artifact 的 text 组件没有 proposal 段，不能使用 --lm-head-draft（组件：{available}）"
        )

    return errors


# --------------------------------------------------------------------- 命令行


def split_extra_args(text: str) -> list[str]:
    """拆分「额外参数」：破坏性小、兼容 Windows 路径与引号。"""

    text = (text or "").strip()
    if not text:
        return []
    try:
        tokens = shlex.split(text, posix=False)
    except ValueError:
        tokens = text.split()
    out: list[str] = []
    for token in tokens:
        if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
            token = token[1:-1]
        out.append(token)
    return out


def is_set(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    return True


def format_number(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


#: 自定义参数行：``--flag`` + 可选值。允许字母数字与连字符，避免把奇怪东西塞进 argv。
_CUSTOM_FLAG = re.compile(r"^--[A-Za-z0-9][A-Za-z0-9-]*$")


def normalize_custom_args(raw: Any) -> tuple[list[dict[str, str]], list[str]]:
    """规范「自定义参数」列表；空行忽略，非法名字报错。"""

    if not raw:
        return [], []
    if not isinstance(raw, list):
        return [], ["自定义参数必须是 {flag, value} 列表"]

    rows: list[dict[str, str]] = []
    errors: list[str] = []
    for entry in raw:
        if isinstance(entry, str):
            flag, value = entry.strip(), ""
        elif isinstance(entry, dict):
            flag = str(entry.get("flag") or "").strip()
            value = entry.get("value")
            value = "" if value is None else str(value).strip()
        else:
            errors.append("自定义参数行格式无效")
            continue
        if not flag:
            continue
        if not _CUSTOM_FLAG.match(flag):
            errors.append(f"自定义参数名不合法：{flag}（要写成 --flag）")
            continue
        rows.append({"flag": flag, "value": value})
    return rows, errors


def build_argv(values: dict[str, Any], engine_binary: str | None = None) -> list[str]:
    """参数字典 → 完整 argv（不含 shell 引号）。"""

    # 预设不写引擎：调用方没给也没配时按本机架构解析，保证 argv[0] 永远是可执行路径。
    binary = (
        engine_binary
        or str(values.get("engine_binary") or "").strip()
        or default_engine_binary()
    )
    argv: list[str] = [binary]
    artifact = expand_artifact(str(values.get("artifact") or "").strip())
    if artifact:
        argv.append(artifact)
    for fld in FIELDS:
        if fld.cli is None:
            continue
        value = values.get(fld.key)
        if not is_set(value):
            continue
        if fld.kind == "bool":
            if bool(value):
                argv.append(fld.cli or "")
        elif fld.kind in ("int", "float"):
            try:
                number = int(value) if fld.kind == "int" else float(value)
            except (TypeError, ValueError):
                continue
            argv.extend([fld.cli or "", format_number(number)])
        else:
            text = str(value).strip()
            argv.extend([fld.cli or "", text])
    # 自定义参数行：原样追加，顺序与界面一致。
    rows, _ = normalize_custom_args(values.get("custom_args"))
    for row in rows:
        argv.append(row["flag"])
        if row["value"]:
            argv.append(row["value"])
    argv.extend(split_extra_args(str(values.get("extra_args") or "")))
    return argv


def display_command(argv: list[str]) -> str:
    return subprocess.list2cmdline(argv)


# ---------------------------------------------------------------------- 校验


def coerce(field_def: Field, raw: Any) -> Any:
    """把浏览器传来的原始值收敛为该字段的类型；失败抛 ValueError。"""

    if field_def.kind == "bool":
        if isinstance(raw, bool):
            return raw
        if raw is None:
            return False
        text = str(raw).strip().lower()
        if text in _BOOL_TRUE:
            return True
        if text in _BOOL_FALSE or text in ("none", "null"):
            return False
        raise ValueError(f"「{field_def.label}」需要是布尔值")
    if field_def.kind == "auto_int":
        text = str(raw).strip() if raw is not None else ""
        if text == "" or text.lower() == "auto":
            return "auto"
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"「{field_def.label}」需要是整数或 auto") from exc
    if not is_set(raw):
        return None
    if field_def.kind == "int":
        try:
            return int(str(raw).strip())
        except ValueError as exc:
            raise ValueError(f"「{field_def.label}」需要是整数") from exc
    if field_def.kind == "float":
        try:
            return float(str(raw).strip())
        except ValueError as exc:
            raise ValueError(f"「{field_def.label}」需要是数字") from exc
    if field_def.kind == "enum":
        text = str(raw).strip()
        if text not in field_def.choices:
            allowed = "、".join(field_def.choices)
            raise ValueError(f"「{field_def.label}」只能是 {allowed}")
        return text
    return str(raw).strip()


def normalize(values: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """收敛所有已知字段；返回 (values, errors)。未知键保留（便于前向兼容但不入命令行）。"""

    errors: list[str] = []
    out: dict[str, Any] = {}
    for fld in FIELDS:
        raw = values.get(fld.key, fld.default)
        try:
            out[fld.key] = coerce(fld, raw)
        except ValueError as exc:
            errors.append(str(exc))
            out[fld.key] = fld.default
    rows, custom_errors = normalize_custom_args(values.get("custom_args"))
    out["custom_args"] = rows
    errors.extend(custom_errors)
    # 引擎留空是合法状态：档案/预设不写死它，载入与启动时按本机解析（见 _fill_engine 与
    # build_argv）。这里不再填入具体路径，否则档案会把某台机器、某次构建的路径存下来。
    if str(out.get("engine_binary") or "").strip() == "":
        out["engine_binary"] = ""
    return out, errors


def default_values(engine_binary: str | None = None) -> dict[str, Any]:
    values = {fld.key: fld.default for fld in FIELDS}
    values["engine_binary"] = engine_binary or default_engine_binary()
    values["custom_args"] = []
    return values


def validate(values: dict[str, Any]) -> tuple[list[str], list[str]]:
    """语义校验：返回 (errors, warnings)。errors 阻止启动，warnings 只提示。"""

    errors: list[str] = []
    warnings: list[str] = []

    binary = str(values.get("engine_binary") or "").strip()
    if not binary:
        errors.append("请选择 ninfer-serve.exe（引擎二进制）")
    elif not Path(binary).is_file():
        errors.append(f"引擎二进制不存在：{binary}")

    artifact = expand_artifact(str(values.get("artifact") or "").strip())
    continuation = False
    if not artifact:
        errors.append("请选择 .ninfer 模型文件")
    elif not Path(artifact).is_file():
        errors.append(f"模型文件不存在：{artifact}")
    elif _PART_FILE.search(Path(artifact).name):
        continuation = True
        entry_name = Path(artifact).name.rsplit(".part-", 1)[0]
        errors.append(
            f"{Path(artifact).name} 是拆分产物的续卷，不能当模型文件；"
            f"请改成同目录的入口文件 {entry_name}（入口与续卷必须放在一起）"
        )

    # artifact 能力校验：--spec / --vision / --lm-head-draft 都要求产物里带对应组件，
    # 缺失时引擎会在加载阶段直接拒绝启动，这里提前拦住。
    info = (
        inspect_artifact(artifact)
        if artifact and Path(artifact).is_file() and not continuation
        else None
    )
    if info is not None:
        if info.ok:
            errors.extend(capability_errors(values, info))
            if info.missing_parts:
                errors.append(
                    "拆分产物不完整：缺少续卷 "
                    + "、".join(info.missing_parts)
                    + "（或字节数不符）；入口和续卷必须放在同一目录，下载页会一起下好"
                )
        else:
            warnings.append(f"无法读取 artifact 组件，跳过能力校验（{info.error}）")

    spec_name = str(values.get("spec") or "")
    if spec_name in EXTERNAL_DRAFTER_SPECS:
        display = EXTERNAL_DRAFTER_NAMES[spec_name]
        draft_model = str(values.get("draft_model") or "").strip()
        if not draft_model:
            errors.append(f"{display} 需要 --draft-model 指定独立的 drafter artifact")
        elif not Path(draft_model).is_file():
            errors.append(f"{display} 草稿模型不存在：{draft_model}")
        else:
            drafter = inspect_artifact(draft_model)
            if drafter.ok:
                if spec_name not in drafter.components:
                    errors.append(f"{display} 草稿模型缺少 {spec_name} 组件：{draft_model}")
                if drafter.missing_parts:
                    errors.append(
                        f"{display} 草稿模型不完整：缺少续卷 " + "、".join(drafter.missing_parts)
                    )
            else:
                warnings.append(
                    f"无法读取 {display} 草稿模型，跳过能力校验（{drafter.error}）"
                )

    def as_int(key: str) -> int | None:
        value = values.get(key)
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    concurrency = as_int("max_concurrency")
    # --kv-capacity auto 在 now 引擎里会把显存填到只剩 --kv-headroom-mib（默认 1 GiB）；
    # 老引擎的 auto 还会把 KV 上限卡在 max_context × max_concurrency。单并发时两者差很多。
    if str(values.get("kv_capacity") or "") == "auto" and concurrency == 1 and not is_set(
        values.get("kv_headroom_mib")
    ):
        warnings.append(
            "kv-capacity=auto 会把显存填到只剩 1 GiB 余量（可能远超 max_context）；"
            "要可预期的占用，请显式填 kv-capacity = max-context，或调大 --kv-headroom-mib"
        )
    residency = str(values.get("expert_residency") or "")
    if residency in ("host", "disk") and concurrency is not None and concurrency > 1:
        errors.append(
            f"--expert-residency {residency} 要求 --max-concurrency 1（引擎加载阶段会直接拒绝）"
        )
    if concurrency is not None and not 1 <= concurrency <= 8:
        errors.append("最大并发必须在 1–8 之间（产品上限）")

    context = as_int("max_context")
    if context is not None:
        if context < 1:
            errors.append("最大上下文必须 ≥ 1")
        elif info is not None and info.ok and info.max_context:
            if context > info.max_context:
                errors.append(
                    f"最大上下文 {context} 超过 artifact 声明的上限 {info.max_context}"
                )
        elif context > CONTEXT_CEILING:
            warnings.append(
                f"最大上下文 {context} 超过 {CONTEXT_CEILING}：artifact 常见上限，服务可能拒绝启动"
            )

    kv_capacity = values.get("kv_capacity")
    if isinstance(kv_capacity, int) and kv_capacity < 1:
        errors.append("KV 池容量必须是正整数或 auto")

    spec = values.get("spec") or ""
    active_spec = "" if spec == "none" else spec
    draft = as_int("draft_tokens")
    if active_spec:
        if draft is None:
            errors.append("使用 --spec 时必须填写 --draft-tokens")
        elif spec == "dmtp" and not 2 <= draft <= 7:
            errors.append("DMTP 的 --draft-tokens 合法范围是 2–7")
        elif spec in ("dfly2", "eagle3") and not 1 <= draft <= 7:
            errors.append(f"{spec.upper()} 的 --draft-tokens 合法范围是 1–7")
        elif spec in ("dflash2", "dspine") and not 1 <= draft <= 15:
            errors.append(f"{spec} 的 --draft-tokens 合法范围是 1–15")
        if active_spec == "dspine" and values.get("lm_head_draft"):
            errors.append("DSpine 必须用全词表 head，不能配 --lm-head-draft")
    elif draft is not None:
        warnings.append(
            "--spec none 时 --draft-tokens 不会生效" if spec == "none"
            else "填写了 --draft-tokens 但未选择 --spec，该参数不会生效"
        )
    if values.get("lm_head_draft") and not active_spec:
        warnings.append("--lm-head-draft 需要配合 --spec 使用")

    # --expert-residency 一族只对 MoE 有意义：稠密模型没有路由专家。
    if info is not None and info.ok and not info.has_experts:
        expert_switches = {
            "expert_residency": "--expert-residency",
            "expert_cache_mib": "--expert-cache-mib",
            "expert_dma_share": "--expert-dma-share",
            "expert_cpu_threads": "--expert-cpu-threads",
            "expert_host_mib": "--expert-host-mib",
            "expert_mirror": "--expert-mirror",
        }
        used = [
            flag
            for key, flag in expert_switches.items()
            if is_set(values.get(key)) and not (key == "expert_residency" and values.get(key) == "device")
        ]
        if used:
            warnings.append(
                "该 artifact 是稠密模型（没有路由专家），"
                + "、".join(used)
                + " 不会生效"
            )

    if values.get("auto_save_evicted") and not is_set(values.get("slot_save_path")):
        errors.append("--auto-save-evicted 需要先设置 --slot-save-path")

    if values.get("no_thinking") and is_set(values.get("default_thinking_budget")):
        errors.append("--default-thinking-budget 不能与 --no-thinking 同时使用")

    if values.get("greedy") and is_set(values.get("temperature")):
        warnings.append("--greedy 会强制 temperature 0，显式 temperature 将被忽略")

    host = str(values.get("host") or "").strip()
    if not host:
        errors.append("监听地址不能为空")
    port = as_int("port")
    if port is not None and not 1 <= port <= 65535:
        errors.append("端口必须在 1–65535 之间")

    for key, label in (
        ("device_state_slots", "设备检查点槽"),
        ("host_state_slots", "主机状态槽"),
        ("host_kv_mib", "主机 KV 池"),
        ("max_pending_requests", "排队上限"),
        ("pending_timeout_ms", "排队超时"),
    ):
        value = as_int(key)
        if value is not None and value < 0:
            errors.append(f"{label}不能为负数")

    # 自定义参数：与表单字段重名会生成两条相同开关，serve 只认最后一条。
    rows, _ = normalize_custom_args(values.get("custom_args"))
    if rows:
        modelled = {fld.cli for fld in FIELDS if fld.cli}
        seen: set[str] = set()
        for row in rows:
            flag = row["flag"]
            if flag in modelled:
                warnings.append(f"自定义参数 {flag} 与表单字段重名，命令行里会出现两次")
            if flag in seen:
                warnings.append(f"自定义参数 {flag} 重复出现")
            seen.add(flag)

    return errors, warnings


# --------------------------------------------------------------------- 预设


#: 算力（compute capability）→ 引擎架构。发布只出 sm86（30 系）、sm89（40 系）与 sm120a（50 系）。
COMPUTE_CAP_TO_ARCH = {
    "12.0": "sm120a",
    "8.9": "sm89",
    "8.6": "sm86",
    "8.0": "sm80",
    "7.5": "sm75",
    "7.0": "sm70",
    "6.1": "sm61",
    "6.0": "sm60",
}

#: 本仓库实际发布的架构（build-sm86 / build-sm89 / build-sm120a）。
SHIPPED_ARCHS = ("sm86", "sm89", "sm120a")


# ---------------------------------------------------------------- 显存估算

#: 估算「可用」时留给驱动/碎片的安全余量。
_FIT_SAFETY_MIB = 512.0
#: 主机内存估算留给操作系统与其他程序的余量。
_FIT_HOST_SAFETY_MIB = 1024.0
#: ``--kv-capacity auto``（预设默认）会自己再留 1 GiB 余量，估算时必须扣掉，否则会高估。
_AUTO_HEADROOM_MIB = 1024.0
_MIB = 1024.0 * 1024.0

#: 稠密 Qwen3.5/3.8 27B 的老系数：固定开销约 1.36 GiB（CUDA 图、staging、日志缓冲），再按
#: 「每个 token × 每个并发序列」8.7 KiB 增长。系数是在 Qwen3.5/3.8 27B 混合架构
#: （48 GDN + 16 全注意力、KV 4 头）上用 `--kv-capacity auto` 的实测反推出来的：
#:   32 k×2 = 1.86 GiB、98 k×2 = 2.93 GiB、131 k×2 = 3.46 GiB，三点共线。
#: 没有实测几何档案的 artifact（含稠密 27B）继续用它。
_RUNTIME_BASE_MIB = 1364.0
_RUNTIME_PER_TOKEN_SEQUENCE_MIB = 0.0083
#: 带投机后端时草稿头自己的状态（实测 64 k×2 比无投机多约 0.2 GiB）。
_RUNTIME_SPEC_EXTRA_MIB = 210.0

#: KV 每元素字节数（K、V 各一份；含量化格式的 scale 与页对齐开销）。
#: 数值来自 docs/qwen3-8-flash-next.md 的每位置 KV 字节表（12 层 × 2 KV 头 × 256 维）。
#: 未列出的格式按 bf16 保守估。
_KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "bf16": 2.0,
    "fp16": 2.0,
    "bf16p": 1.533,
    "int8": 1.033,
    "fp8": 1.008,
    "rk8v4": 0.800,
    "k8v4": 0.783,
    "nvfp4": 0.567,
    "rk4v4": 0.550,
    "rk4v4-e8": 0.550,
    "rk2v4-e8": 0.425,
}


@dataclass(frozen=True)
class RuntimeProfile:
    """按模型几何算运行时显存的形状（KV 之外的部分）。

    ``Qwen4ExpForCausalLM``（MoE，Qwen4-35B-A3B）在 RTX 4080 SUPER、prefill-chunk 1024、
    int8 / bf16 KV 上实测反推的常量：
      max-context 8192×2 = 3.18 GiB、16384×2 = 3.36、32768×2 = 3.72、16384×1 = 3.12；
      关视觉 16384×2 = 2.49；开 MTP 16384×2 = 3.40、16384×1 = 3.14；bf16 16384×2 = 3.66。
    KV 每 token 按几何算（全注意力层数 × 2 × KV 头数 × 每头维度 × 每元素字节，另加
    indexer 的 pooled keys），其余是每个并发序列的状态与视觉 / 投机的固定开销。
    """

    base_mib: float
    lane_mib: float = 0.0
    vision_mib: float = 0.0
    spec_mib_per_lane: float = 0.0
    #: 稀疏注意力的 indexer 每层每 token 还有一份 FP32 pooled keys。
    indexer: bool = False


#: 有实测数据的架构；其余（含稠密 27B）继续用上面的老系数。
_RUNTIME_PROFILES: dict[str, RuntimeProfile] = {
    "Qwen4ExpForCausalLM": RuntimeProfile(
        base_mib=2050.0,
        lane_mib=64.0,
        vision_mib=890.0,
        spec_mib_per_lane=20.0,
        indexer=True,
    ),
    # Muse Glimmer 1.5: 13 full-attention layers x 2 KV heads x 128 dims (F16 = 13 KiB/token).
    # The base is inferred from the published IQ2_XS 11.4 GiB point on a 12 GB RTX 3060
    # (9.42 GiB of device weights incl. the DFlash2 drafter, 65,536-token F16 cache, no vision);
    # the vision term is the approximate resident tower/workspace on top of that recipe.
    "MuseGlimmerForCausalLM": RuntimeProfile(
        base_mib=1196.0,
        lane_mib=64.0,
        vision_mib=1300.0,
        spec_mib_per_lane=0.0,
        indexer=False,
    ),
}


def _headroom_mib(values: dict[str, Any]) -> float:
    capacity = values.get("kv_capacity")
    return 0.0 if capacity not in (None, "", "auto") else _AUTO_HEADROOM_MIB


def _residency(values: dict[str, Any], key: str) -> str:
    return str(values.get(key) or "").strip().lower()


def _vision_on_host(info: ArtifactInfo, values: dict[str, Any]) -> bool:
    """Whether the vision tower is streamed from pinned host memory for this launch."""

    if not values.get("vision") or not info.ok:
        return False
    residency = _residency(values, "vision_residency")
    if residency in ("overlay", "cpu"):
        return True
    if residency in ("", "auto") and info.has_experts:
        return _residency(values, "expert_residency") in ("host", "disk")
    return False


def _component_size(info: ArtifactInfo, name: str) -> int:
    return next((int(size) for part, size in info.component_bytes if part == name), 0)


_AUTO_SPEC_COMPONENTS = ("mtp", "dflash2", "dflash", "dspark", "eagle3", "dfly2", "dmtp")


def auto_spec_component(info: ArtifactInfo | None, values: dict[str, Any]) -> str:
    """The embedded drafter the engine picks when ``--spec`` is omitted.

    The engine only enters automatic speculation when no draft width was given; the exact pick
    depends on the family, the expert placement and the individual slots. This mirrors the
    documented defaults for the families the launcher ships; the preflight is advisory, so an
    ambiguous choice takes the larger drafter (never zero drafter bytes).
    """

    if info is None or not info.ok:
        return ""
    if values.get("draft_tokens") not in (None, "", 0, "0"):
        return ""
    present = [name for name in _AUTO_SPEC_COMPONENTS if _component_size(info, name) > 0]
    if not present:
        return ""
    if len(present) == 1:
        return present[0]
    host_experts = _residency(values, "expert_residency") in ("host", "disk")
    if info.architecture == "MuseGlimmerForCausalLM":
        return "dflash2" if "dflash2" in present else present[0]
    if info.architecture == "Qwen4ExpForCausalLM":
        if host_experts and "dflash2" in present:
            return "dflash2"
        if "mtp" in present:
            return "mtp"
        if "dflash2" in present:
            return "dflash2"
    if "mtp" in present and "dflash2" in present:
        return "dflash2" if _component_size(info, "dflash2") >= _component_size(info, "mtp") else "mtp"
    return present[0]


def effective_spec(info: ArtifactInfo | None, values: dict[str, Any]) -> str:
    """The drafter this launch will actually use (empty for off), including engine auto-selection."""

    spec = _residency(values, "spec")
    if spec:
        return "" if spec == "none" else spec
    return auto_spec_component(info, values)


def device_weights_mib(info: ArtifactInfo, values: dict[str, Any]) -> float:
    """这次启动会进显存的权重 MiB：只算启用且驻留显存的组件。

    PLE / n-gram 表（ngram 组件）常驻 RAM 或磁盘，从不进显存；没开的视觉塔、没用到的
    投机后端（例如 27B 产物里自带的 dflash2）、没开的 proposal head 也不算。
    MoE 的 routed experts 在 ``--expert-residency host|disk`` 时不进显存；输入 embedding
    在 ``--embedding-residency host`` 时也不进显存；视觉塔在 overlay/cpu（或 auto 且专家不在
    显存）时同样不算。
    组件字节取自 bindings 前缀；没有组件信息的产物退回整个文件大小（老行为）。
    """

    fallback = (info.size_bytes / _MIB) if info.size_bytes else 0.0
    if not info.ok or not info.component_bytes:
        return fallback
    wanted = {"text"}
    if values.get("vision"):
        wanted.add("vision")
    spec = effective_spec(info, values)
    if spec:
        wanted.add(spec)
    if values.get("lm_head_draft"):
        wanted.add("proposal")  # 文本组件里单列的 indexed proposal head
    total = sum(size for name, size in info.component_bytes if name in wanted)
    if _vision_on_host(info, values):
        total -= _component_size(info, "vision")
    if info.has_experts and _residency(values, "expert_residency") in ("host", "disk"):
        total -= info.expert_bytes
    if _residency(values, "embedding_residency") == "host":
        total -= info.embedding_bytes
    total = max(0, total)
    return total / _MIB


def ngram_table_mib(values: dict[str, Any], info: ArtifactInfo | None = None) -> float:
    """Bytes (MiB) of the n-gram / Engram table this launch uses.

    An explicit ``--ngram-table`` artifact wins; otherwise the table embedded in the main
    artifact (the ``ngram`` component) is used. Missing files return 0 rather than guessing.
    """

    path = str(values.get("ngram_table") or "").strip()
    if path:
        table = inspect_artifact(path)
        if table.ok and table.size_bytes > 0:
            return table.size_bytes / _MIB
    if info is not None and info.ok:
        return _component_size(info, "ngram") / _MIB
    return 0.0


def host_need_mib(
    info: ArtifactInfo,
    values: dict[str, Any],
    table_mib: float | None = None,
) -> float:
    """Host memory (MiB) this launch pins for host-resident model data.

    Routed experts with ``--expert-residency host``, a host input embedding, an overlayed
    vision tower, and a table loaded with ``--ngram-residency ram`` (or the configured
    ``ram-hot`` budget) are counted. Disk-resident experts and tables are page-cached by the OS
    and are not a hard allocation, so they add nothing here.
    """

    if not info.ok:
        return 0.0
    need = 0.0
    if info.has_experts and _residency(values, "expert_residency") == "host":
        need += info.expert_bytes / _MIB
    if _residency(values, "embedding_residency") == "host":
        need += info.embedding_bytes / _MIB
    if _vision_on_host(info, values):
        need += _component_size(info, "vision") / _MIB
    ngram_mode = _residency(values, "ngram_residency")
    if ngram_mode in ("ram", "ram-hot"):
        table = (
            float(table_mib)
            if table_mib is not None
            else _component_size(info, "ngram") / _MIB
        )
        if ngram_mode == "ram":
            need += table
        else:
            try:
                budget = float(values.get("ngram_ram_mib"))
            except (TypeError, ValueError):
                budget = table
            need += max(0.0, min(table, budget))
    return need


def _runtime_profile(info: "ArtifactInfo | None") -> RuntimeProfile | None:
    if info is None or not info.ok or not info.component_bytes:
        return None
    if not (info.attention_layers and info.kv_heads and info.head_dim):
        return None
    return _RUNTIME_PROFILES.get(info.architecture)


def _kv_bytes_per_token(
    info: "ArtifactInfo", profile: RuntimeProfile, kv_dtype: str | None
) -> float:
    name = (kv_dtype or "bf16").strip().lower() or "bf16"
    element = _KV_BYTES_PER_ELEMENT.get(name, _KV_BYTES_PER_ELEMENT["bf16"])
    per_token = info.attention_layers * 2 * info.kv_heads * info.head_dim * element
    if profile.indexer and info.indexer_head_dim and info.indexer_compress_ratio:
        # 每层每 token 的 indexer pooled keys 是 FP32 的 indexer_head_dim 个值，按压缩比缩小。
        per_token += (
            info.attention_layers
            * info.indexer_head_dim
            * 4
            / info.indexer_compress_ratio
        )
    return per_token


def runtime_need_mib(
    context_tokens: int,
    concurrency: int,
    spec: bool = False,
    *,
    info: "ArtifactInfo | None" = None,
    kv_dtype: str | None = None,
    vision: bool = False,
) -> float:
    """估一次启动要预留多少运行时显存（不含权重本身）。"""

    tokens = max(0, int(context_tokens))
    lanes = max(1, int(concurrency))
    profile = _runtime_profile(info)
    if profile is not None:
        per_token = _kv_bytes_per_token(info, profile, kv_dtype)
        return (
            profile.base_mib
            + per_token * tokens * lanes / _MIB
            + profile.lane_mib * lanes
            + (profile.vision_mib if vision else 0.0)
            + (profile.spec_mib_per_lane * lanes if spec else 0.0)
        )
    need = _RUNTIME_BASE_MIB + tokens * lanes * _RUNTIME_PER_TOKEN_SEQUENCE_MIB
    if spec:
        need += _RUNTIME_SPEC_EXTRA_MIB
    return need


def suggest_context(
    available_mib: float | None,
    concurrency: int,
    limit: int | None,
    spec: bool = False,
    *,
    info: "ArtifactInfo | None" = None,
    kv_dtype: str | None = None,
    vision: bool = False,
) -> int | None:
    """按可用的运行时显存反推一个「能启动且尽量大」的上下文，按 4096 向下取整。

    ``available_mib`` 是**已经扣掉**权重、auto 余量与安全余量之后、留给运行时的那部分。
    返回 None 表示连最小档都放不下。
    """

    if available_mib is None or available_mib <= 0:
        return None
    lanes = max(1, int(concurrency))
    profile = _runtime_profile(info)
    if profile is not None:
        per_token = _kv_bytes_per_token(info, profile, kv_dtype)
        if per_token <= 0:
            return None
        budget = (
            available_mib
            - profile.base_mib
            - profile.lane_mib * lanes
            - (profile.vision_mib if vision else 0.0)
            - (profile.spec_mib_per_lane * lanes if spec else 0.0)
        )
        if budget <= 0:
            return None
        tokens = int(budget * _MIB / per_token / lanes)
        tokens = (tokens // 4096) * 4096
        if tokens < 8192:
            return None
        if limit:
            tokens = min(tokens, int(limit))
        return tokens
    budget = available_mib - _RUNTIME_BASE_MIB
    if spec:
        budget -= _RUNTIME_SPEC_EXTRA_MIB
    if budget <= 0:
        return None
    tokens = int(budget / (_RUNTIME_PER_TOKEN_SEQUENCE_MIB * lanes))
    tokens = (tokens // 4096) * 4096
    if tokens < 8192:
        return None
    if limit:
        tokens = min(tokens, int(limit))
    return tokens


def estimate_fit(
    free_mib: float | None,
    values: dict[str, Any],
    limit: int | None = None,
    *,
    info: "ArtifactInfo | None" = None,
    host_need_mib: float = 0.0,
    host_available_mib: float | None = None,
) -> dict[str, Any]:
    """给界面用的预检：这次启动大概要多少运行时显存与主机内存、现在够不够。

    ``free_mib`` 传权重加载之后剩下的显存；这里会再扣掉 ``--kv-capacity auto`` 的余量与
    安全余量，然后与运行时预留比较。``host_need_mib`` 是 pin 在主机内存里的 experts /
    host embedding / RAM 表；``host_available_mib`` 是当前可用物理内存。
    """

    context = values.get("max_context") or 0
    concurrency = values.get("max_concurrency") or 1
    spec = bool(effective_spec(info, values))
    kv_dtype = str(values.get("kv_dtype") or "")
    vision = bool(values.get("vision"))
    need = runtime_need_mib(
        int(context), int(concurrency), spec, info=info, kv_dtype=kv_dtype, vision=vision
    )
    free = None
    if free_mib is not None:
        free = max(0.0, float(free_mib) - _headroom_mib(values) - _FIT_SAFETY_MIB)
    host_free = None
    host_ok: bool | None = None
    if host_available_mib is not None:
        host_free = max(0.0, float(host_available_mib) - _FIT_HOST_SAFETY_MIB)
        host_ok = host_need_mib <= host_free
    elif host_need_mib > 0:
        host_ok = None
    else:
        host_ok = True
    vram_ok = None if free is None else need <= free
    if vram_ok is False or host_ok is False:
        overall_ok = False
    elif vram_ok is None:
        overall_ok = None
    else:
        overall_ok = bool(vram_ok)
    result: dict[str, Any] = {
        "need_mib": round(need),
        "free_mib": None if free is None else round(free),
        "ok": overall_ok,
        "vram_ok": vram_ok,
        "host_need_mib": round(host_need_mib),
        "host_available_mib": None if host_available_mib is None else round(float(host_available_mib)),
        "host_free_mib": None if host_free is None else round(host_free),
        "host_ok": host_ok,
        "context": int(context),
        "concurrency": int(concurrency),
        "suggested": suggest_context(
            free, int(concurrency), limit, spec, info=info, kv_dtype=kv_dtype, vision=vision
        ),
        "note": None,
    }
    notes: list[str] = []
    if free is not None and not vram_ok:
        short = need - free
        notes.append(
            f"估算需要 {need / 1024:.1f} GiB 运行时显存，当前只剩 {free / 1024:.1f} GiB"
            f"（差 {short / 1024:.1f} GiB）；调小 --max-context / --max-concurrency、"
            "换更小的 KV 类型，MoE 可改用 --expert-residency host/disk 或 --ngram-residency disk，"
            "否则换更小的量化"
        )
    if host_ok is False:
        assert host_free is not None
        notes.append(
            f"主机内存不足：常驻内存的数据需要 {host_need_mib / 1024:.1f} GiB，"
            f"可用 {host_free / 1024:.1f} GiB（已留 1 GiB 系统余量）；"
            "专家改用 --expert-residency disk，表改用 --ngram-residency disk，或缩小 --max-context"
        )
    if notes:
        result["note"] = "；".join(notes)
    return result


_HOST_EMBEDDING_ARCHITECTURES = frozenset({
    "MuseGlimmerForCausalLM",
    "Qwen4ExpForCausalLM",
    "Qwen4ForCausalLM",
    "HYV4FlashForCausalLM",
    "Mistral5ForCausalLM",
})


def _host_free_mib(memory: dict[str, Any] | None) -> float | None:
    if not memory or memory.get("ok") is False:
        return None
    try:
        available = float(memory.get("available_mib"))
    except (TypeError, ValueError):
        return None
    return max(0.0, available - _FIT_HOST_SAFETY_MIB)


def _expert_cache_reserve_mib(values: dict[str, Any], free_now_mib: float) -> float:
    """Device expert cache to leave when experts live in host memory or on disk."""

    raw = values.get("expert_cache_mib")
    try:
        explicit = float(raw)
    except (TypeError, ValueError):
        explicit = 0.0
    if explicit > 0:
        return explicit
    return min(4096.0, max(1024.0, free_now_mib * 0.125))


def optimize_plan(
    info: ArtifactInfo,
    values: dict[str, Any],
    gpu: dict[str, Any] | None,
    memory: dict[str, Any] | None = None,
    *,
    min_vram_gb: int | None = None,
) -> dict[str, Any]:
    """Choose a runnable memory plan and the largest context for this machine.

    Primary objective: the largest ``max_context`` that fits the live free VRAM and available
    host memory. MoE expert placement (device / host / disk) and, for families that support it,
    host input embedding are enumerated; the preset's n-gram residency is kept when it fits host
    memory and falls back to disk otherwise. A preset whose declared ``min_vram_gb`` tier is met
    keeps at least its configured context when the original placement fits, so the conservative
    preflight margins cannot shrink an officially verified 12 GB recipe.

    Returns ``{"values", "changes", "changed", "artifact_ok", "note", ...}``.
    """

    base, _ = normalize(values)
    original = dict(base)
    info_ok = bool(info is not None and info.ok)
    result: dict[str, Any] = {
        "values": original,
        "changes": [],
        "changed": False,
        "artifact_ok": info_ok,
        "fit": None,
        "context": original.get("max_context"),
        "source": "none",
        "note": None,
    }
    if not info_ok:
        result["note"] = "模型文件可用后才能自动调优"
        return result
    if not gpu or not gpu.get("ok") or gpu.get("free_mib") is None:
        result["note"] = "读不到 GPU 空闲显存，无法自动调优"
        return result

    free_now = float(gpu["free_mib"])
    vram_total = gpu_vram_gb(gpu)
    host_free = _host_free_mib(memory)
    if host_free is None and (
        _residency(original, "expert_residency") == "host"
        or _residency(original, "embedding_residency") == "host"
        or _residency(original, "ngram_residency") in ("ram", "ram-hot")
    ):
        result["note"] = "读不到可用主机内存，保留原配置"
        return result
    table_mib = ngram_table_mib(original, info)
    limit = info.max_context or None
    kv_cap = original.get("kv_capacity")
    if isinstance(kv_cap, int) and kv_cap > 0:
        limit = min(limit, kv_cap) if limit else kv_cap
    calibrated = info.architecture in _RUNTIME_PROFILES
    configured_context = original.get("max_context")
    configured_context = (
        int(configured_context)
        if isinstance(configured_context, int) and configured_context > 0
        else None
    )
    if not calibrated and configured_context is not None:
        # Without a calibrated KV geometry, never invent a larger context than the preset's
        # measured recipe; only placement (experts / embedding / table) may be optimized.
        limit = configured_context
    concurrency = max(1, int(original.get("max_concurrency") or 1))
    moe = info.has_experts

    original_expert = _residency(original, "expert_residency") or "device"
    original_embedding = _residency(original, "embedding_residency")
    original_embedding_effective = "host" if original_embedding == "host" else "device"
    can_host_embedding = (
        info.embedding_bytes > 0
        and info.architecture in _HOST_EMBEDDING_ARCHITECTURES
        and host_free is not None
    )
    expert_options = (
        (["device", "host", "disk"] if concurrency == 1 else ["device", "disk"])
        if moe else [original_expert]
    )
    embedding_options = ["device"] + (
        ["host"] if (can_host_embedding or original_embedding == "host") else []
    )

    # An officially verified card tier keeps at least its configured context for the original
    # placement. The estimator is intentionally conservative (1 GiB auto-KV headroom + 512 MiB
    # safety), which would otherwise reject an 11.4 GiB recipe on a 12 GiB card.
    floor_context = 0
    if (
        min_vram_gb is not None
        and vram_total is not None
        and vram_total >= int(min_vram_gb)
        and isinstance(original.get("max_context"), int)
        and original["max_context"] >= 8192
    ):
        original_host = host_need_mib(info, original, table_mib=table_mib)
        if original_host == 0 or (host_free is not None and original_host <= host_free):
            original_weights = device_weights_mib(info, original)
            original_need = runtime_need_mib(
                int(original["max_context"]),
                concurrency,
                bool(effective_spec(info, original)),
                info=info,
                kv_dtype=str(original.get("kv_dtype") or ""),
                vision=bool(original.get("vision")),
            )
            # Allow the same 512 MiB estimator tolerance used elsewhere, but drop the floor when
            # live free VRAM is plainly too small (another app is using the card).
            if original_weights + original_need <= free_now + _FIT_SAFETY_MIB:
                floor_context = int(original["max_context"])

    candidates: list[tuple[tuple[int, int, int, int, int], dict[str, Any]]] = []
    for expert in expert_options:
        for embedding in embedding_options:
            trial = dict(original)
            if moe:
                if expert == "device" and not _residency(original, "expert_residency"):
                    trial["expert_residency"] = original.get("expert_residency")  # auto default
                else:
                    trial["expert_residency"] = expert
            if embedding == "host":
                trial["embedding_residency"] = "host"
            elif original_embedding == "host":
                trial["embedding_residency"] = "device"

            # n-gram residency: keep the preset's choice (disk/ram/ram-hot) when it fits the
            # available host memory; fall back to disk if the chosen host data would not fit.
            ngram_rank = 0
            ngram_mode = _residency(original, "ngram_residency")
            if table_mib > 0 and ngram_mode in ("ram", "ram-hot"):
                probe = dict(trial)
                probe["ngram_residency"] = "disk"
                base_host = host_need_mib(info, probe, table_mib=table_mib)
                if host_free is None:
                    pass
                elif base_host > host_free:
                    continue
                elif ngram_mode == "ram":
                    if base_host + table_mib > host_free:
                        trial["ngram_residency"] = "disk"
                    else:
                        ngram_rank = 2
                else:
                    try:
                        budget = float(original.get("ngram_ram_mib"))
                    except (TypeError, ValueError):
                        budget = table_mib
                    hot = min(table_mib, max(0.0, budget))
                    if base_host + hot > host_free:
                        trial["ngram_residency"] = "disk"
                    else:
                        ngram_rank = 1
            host_need = host_need_mib(info, trial, table_mib=table_mib)
            if host_need > 0 and host_free is None:
                continue
            if host_free is not None and host_need > host_free:
                continue
            device_weights = device_weights_mib(info, trial)
            free_for_kv = free_now - device_weights - _headroom_mib(trial) - _FIT_SAFETY_MIB
            if moe and expert in ("host", "disk"):
                # The engine fills leftover VRAM with the device expert cache; keep a useful
                # slice for it instead of spending every last MiB on the token KV cache.
                free_for_kv -= _expert_cache_reserve_mib(trial, free_now)
            spec_on = bool(effective_spec(info, trial))
            context = suggest_context(
                free_for_kv,
                max(1, int(trial.get("max_concurrency") or 1)),
                limit,
                spec_on,
                info=info,
                kv_dtype=str(trial.get("kv_dtype") or ""),
                vision=bool(trial.get("vision")),
            )
            matched = (
                expert == original_expert
                and embedding == original_embedding_effective
                and _residency(trial, "ngram_residency") == ngram_mode
            )
            if context is None:
                context = 0
            if floor_context and matched:
                context = max(context, floor_context)
            if not calibrated:
                if configured_context is None or context < configured_context:
                    continue
                context = configured_context
            if context <= 0:
                continue
            trial["max_context"] = int(context)
            preserve = 1 if matched else 0
            expert_rank = {"device": 3, "host": 2, "disk": 1}.get(expert, 0) if moe else 0
            embedding_rank = 2 if embedding == "device" else 1
            score = (int(context), preserve, expert_rank, embedding_rank, ngram_rank)
            candidates.append((score, trial))

    if not candidates:
        result["note"] = "按当前显存/内存估算没有可启动的方案，保留原配置"
        return result

    required_context = configured_context or 8192
    by_expert: dict[str, tuple[tuple[int, int, int, int, int], dict[str, Any]]] = {}
    for score, trial in candidates:
        expert_key = (
            (_residency(trial, "expert_residency") or "device") if moe else original_expert
        )
        if expert_key not in by_expert or score > by_expert[expert_key][0]:
            by_expert[expert_key] = (score, trial)
    chosen = None
    for expert_key in (("device", "host", "disk") if moe else (original_expert,)):
        candidate = by_expert.get(expert_key)
        if candidate is not None and candidate[0][0] >= required_context:
            chosen = candidate
            break
    if chosen is None:
        chosen = max(by_expert.values(), key=lambda item: item[0])
    _, best = chosen
    changes = [
        {"key": fld.key, "from": original.get(fld.key), "to": best.get(fld.key)}
        for fld in FIELDS
        if original.get(fld.key) != best.get(fld.key)
    ]
    result.update({
        "values": best,
        "changes": changes,
        "changed": bool(changes),
        "fit": True,
        "context": best.get("max_context"),
        "source": "auto",
        "note": None if changes else "当前配置已是本机最佳方案",
    })
    return result


_GPU_CACHE: dict[str, Any] = {"ts": 0.0, "value": None}


def read_gpu_quick(ttl: float = 30.0) -> dict[str, Any] | None:
    """直接读一次 nvidia-smi 的算力与显存（带缓存）。

    进程内的 ``process.read_gpu`` 有轮询线程；这里只要解析预设时的一个快照，所以在 config
    里单独实现，避免循环导入。
    """

    import time

    now = time.time()
    cached = _GPU_CACHE.get("value")
    if cached is not None and now - float(_GPU_CACHE.get("ts") or 0.0) < ttl:
        return cached
    query = "name,compute_cap,memory.total,memory.used,utilization.gpu,temperature.gpu"
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        _GPU_CACHE.update({"ts": now, "value": None})
        return None
    lines = completed.stdout.decode("utf-8", "replace").strip().splitlines()
    if completed.returncode != 0 or not lines:
        _GPU_CACHE.update({"ts": now, "value": None})
        return None
    parts = [part.strip() for part in lines[0].split(",")]
    value: dict[str, Any] | None
    try:
        value = {
            "ok": True,
            "name": parts[0],
            "compute_cap": parts[1] if len(parts) > 1 else "",
            "total_mib": float(parts[2]) if len(parts) > 2 else None,
            "used_mib": float(parts[3]) if len(parts) > 3 else None,
            "util_percent": float(parts[4]) if len(parts) > 4 else None,
            "temp_c": float(parts[5]) if len(parts) > 5 else None,
        }
    except (TypeError, ValueError):
        value = None
    _GPU_CACHE.update({"ts": now, "value": value})
    return value


def gpu_arch(gpu: dict[str, Any] | None) -> str | None:
    """从 nvidia-smi 的 compute_cap 判断引擎架构；读不到时按型号名兜底。"""

    if not gpu:
        return None
    cap = str(gpu.get("compute_cap") or "").strip()
    if cap in COMPUTE_CAP_TO_ARCH:
        return COMPUTE_CAP_TO_ARCH[cap]
    name = str(gpu.get("name") or "").lower()
    if not name:
        return None
    if "rtx 50" in name or "blackwell" in name:
        return "sm120a"
    if "rtx 40" in name or "ada" in name:
        return "sm89"
    if "rtx 30" in name or "ampere" in name:
        return "sm86"
    return None


def gpu_vram_gb(gpu: dict[str, Any] | None) -> int | None:
    """显存 GiB（向下取整：32760 MiB → 31 GiB）。"""

    try:
        total = float((gpu or {}).get("total_mib"))
    except (TypeError, ValueError):
        return None
    # 32760 MiB 是 32 GB 的卡：四舍五入到最近的 GiB，避免 31 把 32 GB 档全部滤掉。
    return int(round(total / 1024)) if total > 0 else None


_HOST_MEMORY_CACHE: dict[str, Any] = {"ts": 0.0, "value": None}


def host_memory(ttl: float = 15.0) -> dict[str, Any] | None:
    """Read total and available physical host memory (MiB), cached briefly.

    ``None`` means the value is unavailable; callers keep RAM checks unset instead of guessing.
    Windows uses GlobalMemoryStatusEx so the estimation works in the frozen launcher runtime
    without spawning PowerShell.
    """

    import time

    now = time.time()
    cached = _HOST_MEMORY_CACHE.get("value")
    if cached is not None and now - float(_HOST_MEMORY_CACHE.get("ts") or 0.0) < ttl:
        return cached
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                value = None
            else:
                value = {
                    "ok": True,
                    "total_mib": float(status.ullTotalPhys) / _MIB,
                    "available_mib": float(status.ullAvailPhys) / _MIB,
                }
        else:
            page = os.sysconf("SC_PAGE_SIZE")
            total = page * os.sysconf("SC_PHYS_PAGES")
            available = page * os.sysconf("SC_AVPHYS_PAGES")
            value = {
                "ok": True,
                "total_mib": float(total) / _MIB,
                "available_mib": float(available) / _MIB,
            }
    except Exception:  # noqa: BLE001 - an unavailable figure disables RAM checks
        value = None
    _HOST_MEMORY_CACHE.update({"ts": now, "value": value})
    return value


def host_ram_gb(memory: dict[str, Any] | None) -> int | None:
    """Total physical RAM in GiB (rounded to the nearest GiB, like the GPU total)."""

    try:
        total = float((memory or {}).get("total_mib"))
    except (TypeError, ValueError):
        return None
    return int(round(total / 1024)) if total > 0 else None


def host_ram_available_gb(memory: dict[str, Any] | None) -> float | None:
    try:
        available = float((memory or {}).get("available_mib"))
    except (TypeError, ValueError):
        return None
    return round(available / 1024, 1) if available >= 0 else None


def hardware_info(
    gpu: dict[str, Any] | None, memory: dict[str, Any] | None = None
) -> dict[str, Any]:
    """把「架构 + 显存」交给界面：内置预设按这两条过滤，不再按显卡型号。"""

    arch = gpu_arch(gpu)
    vram = gpu_vram_gb(gpu)
    mem = memory if memory is not None else host_memory()
    info: dict[str, Any] = {
        "arch": arch,
        "vram_gb": vram,
        "ram_gb": host_ram_gb(mem),
        "ram_available_gb": host_ram_available_gb(mem),
        "supported": arch in SHIPPED_ARCHS,
        "note": None,
    }
    name = str((gpu or {}).get("name") or "").strip() or "本机显卡"
    if not gpu or gpu.get("ok") is False:
        info["note"] = "读不到显卡信息（nvidia-smi 不可用），内置预设全部显示"
        return info
    if arch is None:
        info["note"] = f"{name} 的算力读不出来，内置预设全部显示，请自行核对参数"
        return info
    if arch not in SHIPPED_ARCHS:
        info["note"] = (
            f"{name} 是 {arch}，本仓库只发布 sm86（30 系）、sm89（40 系）与 sm120a（50 系）三份构建；"
            "这个架构需要自己编译"
        )
    elif vram is not None and vram < 16:
        info["note"] = (
            f"{name} 只有 {vram} GiB 显存，低于预设最小一档（16 GB）；载入后需要自己调小上下文与并发"
        )
    return info


def suggest_preset(
    gpu: dict[str, Any] | None,
    profiles: Iterable[dict[str, Any]],
    memory: dict[str, Any] | None = None,
) -> str | None:
    """按架构、显存与主机内存挑一个内置预设。

    先只考虑模型文件已经在本地的预设，没有本地模型时才退回全部候选；再按档位降序、名字降序
    取第一个。MoE 的 host 专家预设还要求主机内存达到 ``min_ram_gb``。
    """

    arch = gpu_arch(gpu)
    vram = gpu_vram_gb(gpu)
    mem = memory if memory is not None else host_memory()
    ram = host_ram_gb(mem)
    best: tuple[int, str] | None = None
    best_installed: tuple[int, str] | None = None
    for profile in profiles:
        if not profile.get("builtin"):
            continue
        wanted_arch = profile.get("arch")
        if wanted_arch and arch and wanted_arch != arch:
            continue
        floor = profile.get("min_vram_gb")
        if floor is not None and vram is not None and floor > vram:
            continue
        ram_floor = profile.get("min_ram_gb")
        if ram_floor is not None and ram is not None and ram_floor > ram:
            continue
        score = int(floor or 0)
        name = str(profile.get("name") or "")
        if best is None or (score, name) > (best[0], best[1]):
            best = (score, name)
        artifact = str((profile.get("values") or {}).get("artifact") or "").strip()
        if artifact and Path(artifact).is_file():
            if best_installed is None or (score, name) > (best_installed[0], best_installed[1]):
                best_installed = (score, name)
    chosen = best_installed or best
    return chosen[1] if chosen else None


def builtin_presets(roots: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """开箱可用的内置预设：按 **算力架构 + 显存档** 组织，不按显卡型号。

    引擎不再按 SM 数特化（上游树里没有 NINFER_TARGET_SM_COUNT），同一架构一份二进制在运行时
    按 device profile 选路由，所以预设只声明两件事：``arch``（None = 通用）与 ``min_vram_gb``
    （低于这个显存的卡不显示）。界面据此过滤，不再解析名字里的型号。
    """

    search = [str(path) for path in (roots or []) if str(path).strip()]
    seen = {path.lower() for path in search}
    for fallback in default_models_roots():
        if fallback.lower() not in seen:
            search.append(fallback)
    roots = search or [str(REPO_ROOT / "models")]

    def profile(
        label: str,
        artifact: str,
        *,
        min_vram_gb: int | None = None,
        min_ram_gb: int | None = None,
        arch: str | None = None,
        **overrides: Any,
    ) -> dict[str, Any]:
        values = default_values(None)
        # 引擎留空：载入/启动时按本机架构解析（build-sm89 / build-sm120a），
        # 这样同一份预设换机器也能用。
        values["engine_binary"] = ""
        values["artifact"] = resolve_artifact(artifact, roots)
        values.update(overrides)
        tier = f"（≥{min_vram_gb} GB）" if min_vram_gb else ""
        return {"name": f"{label}{tier}", "arch": arch, "min_vram_gb": min_vram_gb,
                "min_ram_gb": min_ram_gb,
                "values": values}

    presets: list[dict[str, Any]] = []

    presets.append(
        profile(
            "Bonsai2.5-27B VL",
            "bonsai25-VL-MTP-v2.ninfer",
            min_vram_gb=32,
            default_max_tokens=65536,
            default_thinking_budget=32768,
            draft_tokens=2,
            kv_dtype="rk4v4-e8",
            lm_head_draft=True,
            max_concurrency=3,
            max_context=262144,
            model_id="bonsai25-27b",
            ngram_draft_tokens=15,
            prefill_chunk=1024,
            spec="mtp",
            vision=True,
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ2_S",
            "Qwen3.8-27B-GSQ-RCO-IQ2_S.ninfer",
            min_vram_gb=32,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_dtype="rk4v4-e8",
            max_context=262144,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=1024,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ3_S",
            "Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer",
            min_vram_gb=32,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_dtype="rk4v4-e8",
            max_context=262144,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=1024,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ3_XXS",
            "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.ninfer",
            min_vram_gb=32,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_dtype="rk4v4-e8",
            max_context=262144,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=1024,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "Qwen3.8-27B int8",
            "qwen3_8_27b_a8.ninfer",
            min_vram_gb=32,
            default_max_tokens=32768,
            device_state_slots=3,
            draft_tokens=3,
            host_kv_mib=4096,
            host_state_slots=4,
            kv_dtype="rk4v4-e8",
            lm_head_draft=True,
            max_context=262144,
            max_pending_requests=10,
            model_id="qwen3.8-27b",
            ngram_draft_tokens=15,
            pending_timeout_ms=600000,
            prefill_chunk=1024,
            preserve_thinking=True,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "Qwen3.8-27B int8 + DSpine",
            "qwen3_8_27b_a8.ninfer",
            draft_model=resolve_artifact("qwen3_8_27b_dspine-drafter.ninfer", roots),
            min_vram_gb=32,
            default_max_tokens=32768,
            device_state_slots=3,
            draft_tokens=15,
            host_kv_mib=4096,
            host_state_slots=4,
            kv_dtype="rk4v4-e8",
            max_context=262144,
            max_pending_requests=10,
            model_id="qwen3.8-27b",
            pending_timeout_ms=600000,
            prefill_chunk=1024,
            preserve_thinking=True,
            spec="dspine",
        )
    )

    presets.append(
        profile(
            "Qwen4-35B-A3B IQ4_XS/IQ4_NL",
            "qwen4-35b-a3b-iq4xs-ninfer-v3.ninfer",
            min_vram_gb=32,
            min_ram_gb=15,
            adaptive_mtp=True,
            default_max_tokens=2048,
            draft_min_p=0.6,
            draft_tokens=7,
            expert_residency="device",
            kv_dtype="int8",
            max_context=16384,
            model_id="qwen4-35b-a3b",
            ngram_residency="ram",
            port=8083,
            spec="mtp",
            vision=True,
        )
    )

    presets.append(
        profile(
            "Qwen4-35B-A3B Q4/Q5 + Vision",
            "qwen4-35b-a3b-q4v-ninfer-v3.ninfer",
            min_vram_gb=32,
            min_ram_gb=24,
            adaptive_mtp=True,
            default_max_tokens=2048,
            draft_min_p=0.6,
            draft_tokens=7,
            expert_residency="device",
            kv_dtype="int8",
            max_context=16384,
            model_id="qwen4-35b-a3b",
            ngram_residency="ram",
            port=8083,
            spec="mtp",
            vision=True,
        )
    )

    # 无审查 Qwen4（AtomicChat AD）：同一份权重按 VRAM 分五档。Q6_K/Q8_0 是拆分产物，
    # 预设只写入口文件 .ninfer；续卷 .part-NNNN 必须和入口放在同一目录，下载页会一起下。
    # 参数沿用 Qwen4-35B-A3B IQ4_XS/IQ4_NL 的 4080 实测配方（int8 KV、MTP 7 自适应、
    # PLE 表驻留 RAM、专家全进显存），只是不再带 configs/*.ini 里的 model 行。
    for label, artifact_name, tier in (
        ("Qwen4-35B-A3B Uncensored AD-IQ4_XS", "qwen4-35b-a3b-uncensored-AD-IQ4_XS.ninfer", 32),
        ("Qwen4-35B-A3B Uncensored AD-IQ3_S", "qwen4-35b-a3b-uncensored-AD-IQ3_S.ninfer", 32),
        ("Qwen4-35B-A3B Uncensored AD-IQ2_XS", "qwen4-35b-a3b-uncensored-AD-IQ2_XS.ninfer", 24),
        ("Qwen4-35B-A3B Uncensored AD-Q6_K", "qwen4-35b-a3b-uncensored-AD-Q6_K.ninfer", 48),
        ("Qwen4-35B-A3B Uncensored AD-Q8_0", "qwen4-35b-a3b-uncensored-AD-Q8_0.ninfer", 48),
    ):
        presets.append(
            profile(
                label,
                artifact_name,
                min_vram_gb=tier,
                min_ram_gb=24,
                adaptive_mtp=True,
                default_max_tokens=2048,
                draft_min_p=0.6,
                draft_tokens=7,
                expert_residency="device",
                kv_dtype="int8",
                kv_headroom_mib=1024,
                max_concurrency=2,
                max_context=16384,
                model_id="qwen4-35b-a3b",
                ngram_residency="ram",
                port=8083,
                prefill_chunk=1024,
                spec="mtp",
                vision=True,
            )
        )

    presets.append(
        profile(
            "Bonsai2.5-27B VL",
            "bonsai25-VL-MTP-v2.ninfer",
            min_vram_gb=24,
            default_max_tokens=65536,
            default_thinking_budget=32768,
            draft_tokens=2,
            kv_dtype="rk4v4-e8",
            lm_head_draft=True,
            max_concurrency=3,
            max_context=262144,
            model_id="bonsai25-27b",
            ngram_draft_tokens=15,
            prefill_chunk=1408,
            spec="mtp",
            vision=True,
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ2_S",
            "Qwen3.8-27B-GSQ-RCO-IQ2_S.ninfer",
            min_vram_gb=24,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_dtype="rk4v4-e8",
            max_context=131072,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=1408,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ3_S",
            "Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer",
            min_vram_gb=24,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_dtype="rk4v4-e8",
            max_context=131072,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=1408,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ3_XXS",
            "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.ninfer",
            min_vram_gb=24,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_dtype="rk4v4-e8",
            max_context=131072,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=1408,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "Qwen3.8-27B int8",
            "qwen3_8_27b_a8.ninfer",
            min_vram_gb=24,
            default_max_tokens=32768,
            device_state_slots=3,
            draft_tokens=3,
            host_kv_mib=4096,
            host_state_slots=4,
            kv_dtype="rk4v4-e8",
            lm_head_draft=True,
            max_concurrency=3,
            max_context=100000,
            max_pending_requests=10,
            model_id="qwen3.8-27b",
            ngram_draft_tokens=15,
            pending_timeout_ms=600000,
            prefill_chunk=1408,
            preserve_thinking=True,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "Qwen3.8-27B int8 + DSpine",
            "qwen3_8_27b_a8.ninfer",
            draft_model=resolve_artifact("qwen3_8_27b_dspine-drafter.ninfer", roots),
            min_vram_gb=24,
            default_max_tokens=32768,
            device_state_slots=3,
            draft_tokens=15,
            host_kv_mib=4096,
            host_state_slots=4,
            kv_dtype="rk4v4-e8",
            max_concurrency=3,
            max_context=100000,
            max_pending_requests=10,
            model_id="qwen3.8-27b",
            pending_timeout_ms=600000,
            prefill_chunk=1408,
            preserve_thinking=True,
            spec="dspine",
        )
    )

    presets.append(
        profile(
            "Bonsai2.5-27B VL",
            "bonsai25-VL-MTP-v2.ninfer",
            min_vram_gb=16,
            default_max_tokens=65536,
            default_thinking_budget=32768,
            draft_tokens=2,
            host_kv_mib=2048,
            kv_dtype="rk4v4-e8",
            lm_head_draft=True,
            max_context=131072,
            model_id="bonsai25-27b",
            ngram_draft_tokens=15,
            prefill_chunk=768,
            spec="mtp",
            vision=True,
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ2_S",
            "Qwen3.8-27B-GSQ-RCO-IQ2_S.ninfer",
            min_vram_gb=16,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_capacity=49152,
            kv_dtype="rk4v4-e8",
            max_context=49152,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=768,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ3_S",
            "Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer",
            min_vram_gb=16,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_capacity=49152,
            kv_dtype="rk4v4-e8",
            max_context=49152,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=768,
            spec="mtp",
        )
    )

    presets.append(
        profile(
            "GSQ-RCO IQ3_XXS",
            "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.ninfer",
            min_vram_gb=16,
            default_max_tokens=32768,
            draft_tokens=2,
            kv_capacity=49152,
            kv_dtype="rk4v4-e8",
            max_context=49152,
            model_id="qwen3.8-27b-gsq-rco",
            prefill_chunk=768,
            spec="mtp",
        )
    )

    # ---- 上游 scripts/model-catalog.txt 的全部模型（由 generate_upstream_catalog.py 生成）----
    # 设置来自上游 configs/*.ini，映射到 FIELDS；表（--ngram-table）在 models_roots 下解析。
    # min_vram_gb / arch 来自 config 注释，沿用上面同一套「只看本机 / 推荐预设」逻辑。
    for entry in upstream_catalog.PRESETS:
        values = default_values(None)
        values["engine_binary"] = ""
        values["artifact"] = resolve_artifact(entry["artifact"], roots)
        if entry.get("ngram_table"):
            values["ngram_table"] = resolve_artifact(entry["ngram_table"], roots)
        values.update(entry.get("overrides") or {})
        presets.append(
            {
                "name": entry["name"],
                "arch": entry.get("arch"),
                "min_vram_gb": entry.get("min_vram_gb"),
                "min_ram_gb": entry.get("min_ram_gb"),
                "group": entry.get("group"),
                "values": values,
            }
        )

    return presets

class Store:
    """profiles 与 launcher 设置的 JSON 持久化（单进程、单写者，足够）。"""

    def __init__(self, home: Path | None = None) -> None:
        self.home = Path(home) if home else launcher_home()
        self.profiles_path = self.home / "profiles.json"
        self.settings_path = self.home / "settings.json"
        self._profiles: dict[str, Any] = {"profiles": {}, "last": None}
        self._settings: dict[str, Any] = {}
        self._load()

    # -- IO ----------------------------------------------------------------
    def _load(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self._profiles = self._read_json(self.profiles_path, {"profiles": {}, "last": None})
        self._settings = self._read_json(self.settings_path, {})
        self._profiles.setdefault("profiles", {})
        self._profiles.setdefault("last", None)

    @staticmethod
    def _read_json(path: Path, fallback: dict[str, Any]) -> dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else dict(fallback)
        except (OSError, ValueError):
            return dict(fallback)

    def _write_json(self, path: Path, data: dict[str, Any]) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    # -- settings ----------------------------------------------------------
    @property
    def settings(self) -> dict[str, Any]:
        settings = dict(self._settings)
        settings.setdefault("ui_port", UI_PORT)
        settings.setdefault("engine_binary", default_engine_binary())
        settings.setdefault("models_roots", default_models_roots())
        settings.setdefault("last_values", {})
        settings.setdefault("last_profile", None)
        settings.setdefault("hf_endpoint", DEFAULT_HF_ENDPOINT)
        settings.setdefault("hf_proxy", "")
        settings.setdefault("hf_connections", 8)
        return settings

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        settings = self.settings
        for key in ("ui_port", "engine_binary", "models_roots", "last_values", "last_profile",
                    "hf_endpoint", "hf_proxy", "hf_connections"):
            if key in patch:
                settings[key] = patch[key]
        self._settings = settings
        self._write_json(self.settings_path, settings)
        return settings

    # -- profiles ----------------------------------------------------------
    def _fill_engine(self, values: dict[str, Any]) -> dict[str, Any]:
        """用本机当前配置补上为空的引擎路径。

        引擎是机器级设置：预设不写引擎，载入时按本机架构解析（``build-sm89`` / ``build-sm120a``），而本机
        引擎可能来自下载的 release——bootstrap 用 ``--engine`` 把它写进 settings，预设并不知道。
        档案里的引擎为空时不补，载入预设与「导出 .bat」都会带着一个空路径。
        """

        if values.get("engine_binary"):
            return values
        engine = resolve_engine(str(self.settings.get("engine_binary") or ""))
        if not engine:
            return values
        return {**values, "engine_binary": engine}

    def forget_missing_profile(self) -> str | None:
        """``last_profile`` 指向已不存在的档案时清空，返回被清掉的名字。"""

        name = self.settings.get("last_profile")
        if not name:
            return None
        if name in self._profiles["profiles"]:
            return None
        self.update_settings({"last_profile": None})
        return str(name)

    def list_profiles(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, entry in sorted(self._profiles["profiles"].items(), key=lambda kv: kv[0].lower()):
            values, errors = normalize(entry.get("values") or {})
            if entry.get("builtin"):
                # 内置档案的引擎是机器级设置，旧文件里存的具体路径不再可信（换机器、换构建都会
                # 失效）；清掉后由 _fill_engine 用本机设置/自动探测补上。
                values = {**values, "engine_binary": ""}
            out.append({
                "name": name,
                "values": self._fill_engine(values),
                "builtin": bool(entry.get("builtin")),
                "arch": entry.get("arch"),
                "min_vram_gb": entry.get("min_vram_gb"),
                "min_ram_gb": entry.get("min_ram_gb"),
                "group": entry.get("group"),
                "updated": entry.get("updated"),
                "errors": errors,
            })
        return out

    def get_profile(self, name: str) -> dict[str, Any] | None:
        entry = self._profiles["profiles"].get(name)
        if entry is None:
            return None
        values, _ = normalize(entry.get("values") or {})
        return {"name": name, "values": self._fill_engine(values), "builtin": bool(entry.get("builtin"))}

    def save_profile(
        self,
        name: str,
        values: dict[str, Any],
        builtin: bool = False,
        arch: str | None = None,
        min_vram_gb: int | None = None,
        min_ram_gb: int | None = None,
        group: str | None = None,
    ) -> dict[str, Any]:
        import datetime as _dt

        name = name.strip()
        if not name:
            raise ValueError("档案名不能为空")
        normalized, errors = normalize(values)
        self._profiles["profiles"][name] = {
            "values": normalized,
            "builtin": builtin,
            "arch": arch,
            "min_vram_gb": min_vram_gb,
            "min_ram_gb": min_ram_gb,
            "group": group,
            "updated": _dt.datetime.now().isoformat(timespec="seconds"),
        }
        self._profiles["last"] = name
        self._write_json(self.profiles_path, self._profiles)
        return {
            "name": name,
            "values": normalized,
            "builtin": builtin,
            "arch": arch,
            "min_vram_gb": min_vram_gb,
            "min_ram_gb": min_ram_gb,
            "group": group,
            "errors": errors,
        }

    def delete_profile(self, name: str) -> bool:
        if name not in self._profiles["profiles"]:
            return False
        del self._profiles["profiles"][name]
        if self._profiles.get("last") == name:
            self._profiles["last"] = None
        self._write_json(self.profiles_path, self._profiles)
        return True

    @property
    def last_profile(self) -> str | None:
        return self._profiles.get("last")

    def prune_builtin_profiles(self, keep: set[str]) -> list[str]:
        """删掉内置档案里已经不在内置预设集合中的条目，返回删掉的名字。

        预设改名或删除后，用户档案里的旧条目会一直留着；内置条目的语义是"跟随代码"，
        用户自己另存的档案（builtin=False）不受影响。
        """

        removed: list[str] = []
        for name, entry in list(self._profiles["profiles"].items()):
            if not isinstance(entry, dict) or not entry.get("builtin") or name in keep:
                continue
            # 内置档案跟随代码：预设改名/合并后旧名字一律清掉。用户自己另存的档案
            # （builtin=False）不在这里处理，永远不会被删。
            del self._profiles["profiles"][name]
            removed.append(name)
        if removed:
            if self._profiles.get("last") in removed:
                self._profiles["last"] = None
            self._write_json(self.profiles_path, self._profiles)
        return removed

    def import_presets(self, overwrite: bool = False) -> list[str]:
        """导入内置预设；默认只补缺失的，并刷新已有内置档案的硬件元数据。返回新增的名字。"""

        added: list[str] = []
        metadata_changed = False
        previous_last = self._profiles.get("last")
        settings_roots = [str(path) for path in (self.settings.get("models_roots") or []) if str(path).strip()]
        for preset in builtin_presets(settings_roots or None):
            name = preset["name"]
            if name in self._profiles["profiles"] and not overwrite:
                entry = self._profiles["profiles"][name]
                if isinstance(entry, dict) and entry.get("builtin"):
                    # The model choices stay as the user saved them, but hardware metadata follows
                    # the current code so an upgraded launcher filters by RAM without a reset.
                    for key in ("arch", "min_vram_gb", "min_ram_gb", "group"):
                        if entry.get(key) != preset.get(key):
                            entry[key] = preset.get(key)
                            metadata_changed = True
                continue
            self.save_profile(
                name,
                preset["values"],
                builtin=True,
                arch=preset.get("arch"),
                min_vram_gb=preset.get("min_vram_gb"),
                min_ram_gb=preset.get("min_ram_gb"),
                group=preset.get("group"),
            )
            added.append(name)
        # save_profile 会把 last 改成最后一个预设；首次导入时改为第一个，其余情况保持原值。
        if previous_last is not None:
            self._profiles["last"] = previous_last
        elif added:
            self._profiles["last"] = added[0]
        if added or metadata_changed:
            self._write_json(self.profiles_path, self._profiles)
        return added
