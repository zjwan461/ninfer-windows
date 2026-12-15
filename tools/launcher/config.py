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
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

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
#: （字节数 / 1e9，2026-12 用 ``/api/models/<repo>/tree/main`` 逐个核对）；括号里的字节数是核对
#: 依据，不要换算成 GiB——换过去会显示成 6.56 而 HF 页面写 7.05，用户会以为两边对不上。
#: ``preset`` 是开箱可用的内置档案（空表示要用同架构档案换 artifact）。
MODEL_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "label": "Ternary Bonsai 2.5 27B（文本+视觉+MTP，推荐）",
        "repo": "zjwan461/bonsai2.5-27b-ninfer",
        "filename": "bonsai25-VL-MTP.ninfer",
        "size_gb": 7.05,  # 7 047 514 880 B
        "preset": "Bonsai2.5-27B VL · 4080s",
        "note": "2.5 同上代一样只支持 --spec mtp；同一仓库另有纯文本 bonsai25.ninfer（5.94 GB）、"
                "text+MTP（6.75 GB）、text+视觉（6.24 GB）三个更小的产物",
    },
    {
        "label": "Ternary Bonsai 2.5 27B（纯文本，最小）",
        "repo": "zjwan461/bonsai2.5-27b-ninfer",
        "filename": "bonsai25.ninfer",
        "size_gb": 5.94,  # 5 943 384 576 B
        "preset": "",
        "note": "无 vision、无 mtp 组件：载入 Bonsai2.5 预设后取消「启用视觉」并清空 --spec 即可",
    },
    {
        "label": "Ternary Bonsai 2.5 27B（文本+MTP，无视觉）",
        "repo": "zjwan461/bonsai2.5-27b-ninfer",
        "filename": "bonsai25-MTP.ninfer",
        "size_gb": 6.75,  # 6 751 696 384 B
        "preset": "",
        "note": "有 mtp、无 vision：载入 Bonsai2.5 预设后取消「启用视觉」，其余照旧",
    },
    {
        "label": "Ternary Bonsai 2.5 27B（文本+视觉，无 MTP）",
        "repo": "zjwan461/bonsai2.5-27b-ninfer",
        "filename": "bonsai25-VL.ninfer",
        "size_gb": 6.24,  # 6 239 203 072 B
        "preset": "",
        "note": "有 vision、无 mtp：载入 Bonsai2.5 预设后清空 --spec / --draft-tokens / --lm-head-draft",
    },
    {
        "label": "Ternary Bonsai 2 27B（文本+视觉+MTP+proposal，推荐）",
        "repo": "zjwan461/bonsai2-27b-ninfer",
        "filename": "bonsai2-27b-vl-mtp.ninfer",
        "size_gb": 7.05,  # 7 047 514 880 B
        "preset": "Bonsai2-27B VL · 4080s",
        "note": "Q4/Q5 三元权重 + vision + MTP + indexed proposal head（预设的 --lm-head-draft 需要它）；"
                "只支持 --spec mtp（24/32 GB 用 4080s/4090 预设，16 GB 的 5060 Ti 用 5060Ti 预设）",
    },
    {
        "label": "Ternary Bonsai 2 27B（文本+视觉+MTP，无 proposal）",
        "repo": "zjwan461/bonsai2-27b-ninfer",
        "filename": "bonsai2-27b.ninfer",
        "size_gb": 6.69,  # 6 690 474 752 B
        "preset": "",
        "note": "同一份权重的旧文件，没有 indexed proposal head：载入预设后必须去掉 --lm-head-draft",
    },
    {
        "label": "Qwen3.8-27B int8 prefill（带 MTP 与 DFlash2，推荐）",
        "repo": "zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer",
        "filename": "qwen3_8_27b_a8.ninfer",
        "size_gb": 20.44,  # 20 437 521 664 B
        "preset": "Qwen3.8-27B int8 · 4080s",
        "note": "Q4/Q5 权重 + int8 prefill，带 MTP 与 DFlash2（可直接用内置预设）",
    },
    {
        "label": "Qwen3.8-27B + DSpine int8（社区构建）",
        "repo": "zjwan461/Qwen3.8-27B-DSpine-int8-ninfer",
        "filename": "qwen3_8_27b_dspine.ninfer",
        "size_gb": 20.64,  # 20 639 484 160 B
        "preset": "Qwen3.8-27B int8 + DSpine · 4080s",
        "note": "int8 权重 + MTP + DSpine 草稿（--spec dspine --draft-tokens 15）；"
                "需要含 dspine Ops 的引擎构建（feat/dspine-draft）",
    },
    {
        "label": "Qwen3.8-27B GSQ-RCO IQ3_S（GGUF 块，全功能，推荐）",
        "repo": "zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer",
        "filename": "Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer",
        "size_gb": 13.67,  # 13 674 133 760 B
        "preset": "GSQ-RCO IQ3_S · 5060Ti",
        "note": "llama.cpp 的 ggml 块直接沿用（IQ3_S/IQ4_XS/IQ3_XXS 混合 3.5 bpw）；"
                "一个文件同时带文本、视觉塔、MTP 草稿和 indexed proposal head；"
                "需要含 GGUF 块支持的引擎构建（0.8.0 起；更早的构建要切 feat/gsq-rco 分支）",
    },
    {
        "label": "Qwen3.8-27B GSQ-RCO IQ3_XXS（GGUF 块，全功能，省 1.6 GB）",
        "repo": "zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer",
        "filename": "Qwen3.8-27B-GSQ-RCO-IQ3_XXS.ninfer",
        "size_gb": 12.07,  # 12 069 529 856 B
        "preset": "GSQ-RCO IQ3_XXS · 4080s",
        "note": "同 IQ3_S 的四个组件，量化更激进；内置预设覆盖三张卡的 IQ3_XXS 档",
    },
    {
        "label": "Qwen3.8-27B GSQ-RCO IQ2_S（GGUF 块，全功能，最小）",
        "repo": "zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer",
        "filename": "Qwen3.8-27B-GSQ-RCO-IQ2_S.ninfer",
        "size_gb": 11.66,  # 11 660 294 400 B
        "preset": "GSQ-RCO IQ2_S · 4080s",
        "note": "最小的一档，质量代价可见；长上下文优先时选它，内置预设覆盖三张卡的 IQ2_S 档",
    },
)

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
SPECS = ("mtp", "dflash", "dflash2", "dspark", "dspine")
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
        help="启动的子进程；界面载入时按 NINFER_SERVER → build → build-5060ti → build-4080s "
             "→ build-4090 → dist 顺序探测本机产物，探测不到就留空，需要手动选择",
    ),
    Field(
        "artifact", "model", "模型文件（.ninfer）", kind="path", default="",
        help="v3 .ninfer 产物；也可选包含它的目录",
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
        help="启动期固定；留空 = 不加载投机后端",
        choice_info={
            "mtp": {
                "label": "MTP",
                "note": "共享权重的单层提案头；建议草稿 2-3；可配 --lm-head-draft。",
                "draft_tokens": 3,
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
                        "（不支持 --lm-head-draft）；artifact 需含 dspine 组件。",
                "draft_tokens": 15,
            },
        },
    ),
    Field(
        "draft_tokens", "perf", "草稿 token 数（--draft-tokens）", kind="int",
        cli="--draft-tokens", minimum=1, maximum=15,
        show_if={"key": "spec", "nonempty": True},
    ),
    Field(
        "lm_head_draft", "perf", "优化提案头（--lm-head-draft）", kind="bool",
        cli="--lm-head-draft", show_if={"key": "spec", "nonempty": True},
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
        "config", "model", "启动配置文件（--config）", kind="path", cli="--config",
        help="INI/JSON；后出现的文件与命令行覆盖先前的，文件里的 model 可指定 artifact",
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
    3. 都不匹配时退化为构建目录名（``build-4080s``），不臆造版本号。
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

    candidates: list[Path] = [
        REPO_ROOT / "build" / "apps" / "ninfer-serve.exe",
        REPO_ROOT / "build-5060ti" / "apps" / "ninfer-serve.exe",
        REPO_ROOT / "build-4080s" / "apps" / "ninfer-serve.exe",
        REPO_ROOT / "build-4090" / "apps" / "ninfer-serve.exe",
    ]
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
    """列出 roots 下的 .ninfer（含一层子目录，兼容 ``<name>/<name>.ninfer`` 容器）。"""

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
            found[key] = {
                "path": str(path),
                "name": path.name,
                "size": stat.st_size,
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
    #: artifact 文件大小（字节）；显存预检要从「当前空闲」里再扣掉这块权重。
    size_bytes: int = 0
    #: ``--lm-head-draft`` 用的是 text 组件里的 proposal 成员，不是顶层组件。
    proposal: bool = False
    #: 文本配置里的路由专家数。0 表示稠密模型：``--expert-residency`` 一类的开关对它没有意义。
    experts: int = 0
    error: str = ""

    @property
    def has_experts(self) -> bool:
        """是否 MoE：只有带路由专家的 artifact 才认 ``--expert-residency`` 一族开关。"""
        return self.experts > 0

    @property
    def speculative_backends(self) -> tuple[str, ...]:
        return tuple(
            name for name in ("mtp", "dflash", "dflash2", "dspine") if name in self.components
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
            "proposal": self.proposal,
            "error": self.error,
        }


#: (路径, mtime_ns, 大小) → 能力信息；读目录 JSON 很便宜，但表单预览会频繁调用。
_ARTIFACT_CACHE: dict[tuple[str, int, int], ArtifactInfo] = {}


def inspect_artifact(path: str) -> ArtifactInfo:
    """用项目自带的 artifact 读取器列组件；失败只返回错误，不抛异常。"""

    resolved = expand_artifact(path)
    if not resolved:
        return ArtifactInfo(path="", ok=False, error="未选择模型文件")
    try:
        stat = Path(resolved).stat()
    except OSError as exc:
        return ArtifactInfo(path=resolved, ok=False, error=f"无法访问：{exc}")

    key = (resolved, stat.st_mtime_ns, stat.st_size)
    cached = _ARTIFACT_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        from tools.artifact.reader import Artifact  # 延迟导入：仅在选择模型文件时需要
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
        size_bytes=int(stat.st_size),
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
    if spec and spec not in components:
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


def resolve_config_path(path: str) -> str:
    """``--config`` 一律给绝对路径。

    launcher 用引擎二进制所在目录当工作目录起服务进程，相对路径在那边解析不到；
    相对仓库根的写法（configs/*.ini）按仓库根解析，其余原样返回。
    """

    if not path:
        return path
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    rooted = REPO_ROOT / candidate
    return str(rooted) if rooted.exists() else str(candidate)


def build_argv(values: dict[str, Any], engine_binary: str | None = None) -> list[str]:
    """参数字典 → 完整 argv（不含 shell 引号）。"""

    binary = engine_binary or str(values.get("engine_binary") or "").strip()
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
            if fld.cli == "--config":
                text = resolve_config_path(text)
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
    if not artifact:
        errors.append("请选择 .ninfer 模型文件")
    elif not Path(artifact).is_file():
        errors.append(f"模型文件不存在：{artifact}")

    # artifact 能力校验：--spec / --vision / --lm-head-draft 都要求产物里带对应组件，
    # 缺失时引擎会在加载阶段直接拒绝启动，这里提前拦住。
    info = inspect_artifact(artifact) if artifact and Path(artifact).is_file() else None
    if info is not None:
        if info.ok:
            errors.extend(capability_errors(values, info))
        else:
            warnings.append(f"无法读取 artifact 组件，跳过能力校验（{info.error}）")

    def as_int(key: str) -> int | None:
        value = values.get(key)
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    concurrency = as_int("max_concurrency")
    # 引擎按行解析 ini，带 UTF-8 BOM 时会把 BOM 当成参数名并拒绝启动。
    config_path = str(values.get("config") or "").strip()
    if config_path:
        candidate = Path(config_path) if Path(config_path).is_absolute() else REPO_ROOT / config_path
        try:
            if candidate.is_file() and candidate.read_bytes()[:3] == b"\xef\xbb\xbf":
                errors.append(
                    f"配置文件 {config_path} 带 UTF-8 BOM，引擎会拒绝启动；请另存为 UTF-8 without BOM"
                )
        except OSError:
            pass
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
    draft = as_int("draft_tokens")
    if spec:
        if draft is None:
            errors.append("使用 --spec 时必须填写 --draft-tokens")
        elif spec in ("dflash2", "dspine") and not 1 <= draft <= 15:
            errors.append(f"{spec} 的 --draft-tokens 合法范围是 1–15")
        if spec == "dspine" and values.get("lm_head_draft"):
            errors.append("DSpine 必须用全词表 head，不能配 --lm-head-draft")
    elif draft is not None:
        warnings.append("填写了 --draft-tokens 但未选择 --spec，该参数不会生效")
    if values.get("lm_head_draft") and not spec:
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


#: 显卡型号关键字 → 预设的卡型后缀。先按名字精确认，认不出再按显存分档。
_GPU_CARD_HINTS: tuple[tuple[str, str], ...] = (
    ("5060", "5060Ti"),
    ("5070", "5060Ti"),
    ("4090", "4090"),
    ("4080", "4080s"),
)
#: 预设家族，从新到旧；同一次建议优先挑最新的模型。
_PRESET_FAMILIES: tuple[str, ...] = ("Bonsai2.5-27B VL", "Bonsai2-27B VL")


# ---------------------------------------------------------------- 显存估算

#: 运行时预留的经验模型：固定开销约 1.36 GiB（CUDA 图、staging、日志缓冲），再按
#: 「每个 token × 每个并发序列」8.7 KiB 增长。系数是在 Qwen3.5/3.8 27B 混合架构
#: （48 GDN + 16 全注意力、KV 4 头）上用 `--kv-capacity auto` 的实测反推出来的：
#:   32 k×2 = 1.86 GiB、98 k×2 = 2.93 GiB、131 k×2 = 3.46 GiB，三点共线。
_RUNTIME_BASE_MIB = 1364.0
_RUNTIME_PER_TOKEN_SEQUENCE_MIB = 0.0083
#: 带投机后端时草稿头自己的状态（实测 64 k×2 比无投机多约 0.2 GiB）。
_RUNTIME_SPEC_EXTRA_MIB = 210.0
#: 估算「可用」时留给驱动/碎片的安全余量。
_FIT_SAFETY_MIB = 512.0
#: ``--kv-capacity auto``（预设默认）会自己再留 1 GiB 余量，估算时必须扣掉，否则会高估。
_AUTO_HEADROOM_MIB = 1024.0


def _headroom_mib(values: dict[str, Any]) -> float:
    capacity = values.get("kv_capacity")
    return 0.0 if capacity not in (None, "", "auto") else _AUTO_HEADROOM_MIB


def runtime_need_mib(context_tokens: int, concurrency: int, spec: bool = False) -> float:
    """估一次启动要预留多少运行时显存（不含权重本身）。"""

    tokens = max(0, int(context_tokens))
    lanes = max(1, int(concurrency))
    need = _RUNTIME_BASE_MIB + tokens * lanes * _RUNTIME_PER_TOKEN_SEQUENCE_MIB
    if spec:
        need += _RUNTIME_SPEC_EXTRA_MIB
    return need


def suggest_context(
    available_mib: float | None,
    concurrency: int,
    limit: int | None,
    spec: bool = False,
) -> int | None:
    """按可用的运行时显存反推一个「能启动且尽量大」的上下文，按 4096 向下取整。

    ``available_mib`` 是**已经扣掉**权重、auto 余量与安全余量之后、留给运行时的那部分。
    返回 None 表示连最小档都放不下。
    """

    if available_mib is None or available_mib <= 0:
        return None
    budget = available_mib - _RUNTIME_BASE_MIB
    if spec:
        budget -= _RUNTIME_SPEC_EXTRA_MIB
    if budget <= 0:
        return None
    lanes = max(1, int(concurrency))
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
) -> dict[str, Any]:
    """给界面用的预检：这次启动大概要多少运行时显存、现在够不够。

    ``free_mib`` 传权重加载之后剩下的显存；这里会再扣掉 ``--kv-capacity auto`` 的余量与
    安全余量，然后与运行时预留比较。
    """

    context = values.get("max_context") or 0
    concurrency = values.get("max_concurrency") or 1
    spec = bool(values.get("spec"))
    need = runtime_need_mib(int(context), int(concurrency), spec)
    free = None
    if free_mib is not None:
        free = max(0.0, float(free_mib) - _headroom_mib(values) - _FIT_SAFETY_MIB)
    result: dict[str, Any] = {
        "need_mib": round(need),
        "free_mib": None if free is None else round(free),
        "ok": None,
        "context": int(context),
        "concurrency": int(concurrency),
        "suggested": suggest_context(free, int(concurrency), limit, spec),
        "note": None,
    }
    if free is not None:
        result["ok"] = need <= free
        if not result["ok"]:
            short = need - free
            result["note"] = (
                f"估算需要 {need / 1024:.1f} GiB 运行时显存，当前只剩 {free / 1024:.1f} GiB"
                f"（差 {short / 1024:.1f} GiB）；调小 --max-context / --max-concurrency，"
                "或换更小的 KV 类型"
            )
    return result


def card_bucket(gpu: dict[str, Any] | None) -> str | None:
    """从 nvidia-smi 的读数判断该用哪一档卡型预设。

    先按型号名精确认（4080/4090/5060 的 SM 数与显存差异是预设的全部依据）；名字认不出时按显存
    归到**最接近且更保守**的一档：≤20 GiB 当作 16 GB 档，20-40 GiB 当作 24 GB 档，≥40 GiB 才用
    32 GB 档——预设里上下文×并发是按显存算的，往上归类只会在启动时报显存不足。
    """

    if not gpu:
        return None
    name = str(gpu.get("name") or "").lower()
    if not name and not gpu.get("ok"):
        return None
    for needle, card in _GPU_CARD_HINTS:
        if needle in name:
            return card
    total = gpu.get("total_mib")
    if total is None:
        # 型号没认出来、显存也读不到：不猜，界面就保持原样。
        return None
    try:
        total = float(total)
    except (TypeError, ValueError):
        return None
    if total <= 20480:
        return "5060Ti"
    if total >= 40960:
        return "4080s"
    return "4090"


#: 低于这个显存就不在预设的覆盖范围内（最小的一档按 16 GB 卡调的上下文×并发）。
_PRESET_MEMORY_FLOOR_MIB = 12288.0


def card_info(gpu: dict[str, Any] | None) -> dict[str, Any]:
    """把 ``card_bucket`` 的判断结果连同「是精确型号还是按显存猜的」一起交给界面。

    界面据此决定要不要提示用户：预设是按卡型写死上下文/并发的，型号没认出来时那些值只是近似。
    """

    card = card_bucket(gpu)
    info: dict[str, Any] = {"card": card, "exact": False, "note": None, "low_memory": False}
    if not card:
        if gpu and gpu.get("ok") is False:
            info["note"] = "读不到显卡信息（nvidia-smi 不可用），内置预设全部显示"
        return info
    name = str((gpu or {}).get("name") or "").strip()
    lowered = name.lower()
    exact = any(needle in lowered for needle, _ in _GPU_CARD_HINTS)
    info["exact"] = exact
    try:
        total_mib = float((gpu or {}).get("total_mib"))
    except (TypeError, ValueError):
        total_mib = None
    if total_mib is not None and total_mib < _PRESET_MEMORY_FLOOR_MIB:
        info["low_memory"] = True
        info["note"] = (
            f"{name or '本机显卡'} 只有 {total_mib / 1024:.0f} GiB 显存，低于预设覆盖范围"
            f"（最小一档按 16 GB 卡设定），载入预设后需要自己调小 --max-context / --max-concurrency"
        )
    elif not exact:
        shown = name or "未知型号"
        info["note"] = (
            f"{shown} 不在预设覆盖范围内，已按显存归到 {card} 档；"
            "上下文与并发可以先用，启动前建议核对"
        )
    return info


def suggest_preset(
    gpu: dict[str, Any] | None, available: Iterable[str]
) -> str | None:
    """给这张卡推荐一个已存在的档案名；没有合适的返回 None（界面就保持原样）。"""

    card = card_bucket(gpu)
    if not card:
        return None
    names = set(available)
    for family in _PRESET_FAMILIES:
        candidate = f"{family} · {card}"
        if candidate in names:
            return candidate
    return None


def builtin_presets(roots: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """仓库 ``start-*.bat`` 的等价档案（值逐字段对照脚本；三张卡、每个模型族的全部量化）。

    ``roots`` 是用户配置的模型目录（settings.models_roots）；它排在最前面，这样尚未下载的
    artifact 会落到用户真正使用的目录，而不是仓库里的 ``out/``。
    """

    search = [str(path) for path in (roots or []) if str(path).strip()]
    seen = {path.lower() for path in search}
    for fallback in default_models_roots():
        if fallback.lower() not in seen:
            search.append(fallback)
    roots = search or [str(REPO_ROOT / "models")]
    engine_4080s = str(REPO_ROOT / "build-4080s" / "apps" / "ninfer-serve.exe")
    engine_4090 = str(REPO_ROOT / "build-4090" / "apps" / "ninfer-serve.exe")
    engine_5060ti = str(REPO_ROOT / "build-5060ti" / "apps" / "ninfer-serve.exe")
    if not Path(engine_4080s).is_file():
        engine_4080s = default_engine_binary()
    if not Path(engine_4090).is_file():
        engine_4090 = engine_4080s
    if not Path(engine_5060ti).is_file():
        engine_5060ti = default_engine_binary()

    qwen = resolve_artifact("qwen3_8_27b_a8.ninfer", roots)
    bonsai = resolve_artifact("bonsai2-27b.ninfer", roots)
    bonsai25 = resolve_artifact("bonsai25-VL-MTP.ninfer", roots)
    # 下载目录（DOWNLOAD_CATALOG）用的名字是 qwen3_8_27b_dspine.ninfer，旧档案曾用
    # qwen3_8_27b_a8_dspine.ninfer；两个都认，否则预设会因为文件名对不上而消失。
    dspine = resolve_artifact("qwen3_8_27b_dspine.ninfer", roots)
    if not Path(dspine).is_file():
        dspine = resolve_artifact("qwen3_8_27b_a8_dspine.ninfer", roots)
    gsq = resolve_artifact("Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer", roots)
    gsq_xxs = resolve_artifact("Qwen3.8-27B-GSQ-RCO-IQ3_XXS.ninfer", roots)
    gsq_iq2 = resolve_artifact("Qwen3.8-27B-GSQ-RCO-IQ2_S.ninfer", roots)
    # 容器目录布局（<name>/<name>.ninfer）在 .bat 里是靠目录参数解析的，这里直接指向文件。
    qwen = qwen if qwen.lower().endswith(".ninfer") else str(Path(qwen) / "qwen3_8_27b_a8.ninfer")
    bonsai = bonsai if bonsai.lower().endswith(".ninfer") else str(Path(bonsai) / "bonsai2-27b.ninfer")
    bonsai25 = (
        bonsai25
        if bonsai25.lower().endswith(".ninfer")
        else str(Path(bonsai25) / "bonsai25-VL-MTP.ninfer")
    )
    dspine = (
        dspine
        if dspine.lower().endswith(".ninfer")
        else str(Path(dspine) / Path(dspine).name)
    )

    base = {
        "kv_capacity": "auto",
        "kv_dtype": "rk4v4-e8",
        "host": "127.0.0.1",
        "port": 8080,
        "default_max_tokens": 32768,
        # 脚本都不传 --log-level（serve 的缺省就是 info）：预设也不该凭空多出一条，
        # 否则「预设 == 脚本」这条不变式只在这一个字段上失效。
        "log_level": None,
    }

    def profile(name: str, engine: str, artifact: str, **overrides: Any) -> dict[str, Any]:
        values = default_values(engine)
        values.update(base)
        values["artifact"] = artifact
        values.update(overrides)
        return {"name": name, "values": values}

    presets = [
        profile(
            "Qwen3.8-27B int8 · 4080s", engine_4080s, qwen,
            model_id="qwen3.8-27b",
            max_context=262144,
            max_concurrency=2,
            prefill_chunk=1024,
            max_pending_requests=10,
            pending_timeout_ms=600000,
            spec="mtp",
            draft_tokens=3,
            lm_head_draft=True,
            ngram_draft_tokens=15,
            preserve_thinking=True,
            device_state_slots=3,
            host_state_slots=4,
            host_kv_mib=4096,
        ),
        profile(
            "Qwen3.8-27B int8 · 4090", engine_4090, qwen,
            model_id="qwen3.8-27b",
            max_context=100000,
            max_concurrency=3,
            prefill_chunk=1408,
            max_pending_requests=10,
            pending_timeout_ms=600000,
            spec="mtp",
            draft_tokens=3,
            lm_head_draft=True,
            ngram_draft_tokens=15,
            preserve_thinking=True,
            device_state_slots=3,
            host_state_slots=4,
            host_kv_mib=4096,
        ),
        profile(
            "Bonsai2-27B VL · 4080s", engine_4080s, bonsai,
            model_id="bonsai-27b",
            max_context=262144,
            max_concurrency=3,
            prefill_chunk=1024,
            default_max_tokens=65536,
            default_thinking_budget=32768,
            spec="mtp",
            draft_tokens=2,
            lm_head_draft=True,
            ngram_draft_tokens=15,
            vision=True,
        ),
        profile(
            "Bonsai2-27B VL · 4090", engine_4090, bonsai,
            model_id="bonsai-27b",
            max_context=262144,
            max_concurrency=3,
            prefill_chunk=1408,
            default_max_tokens=65536,
            default_thinking_budget=32768,
            spec="mtp",
            draft_tokens=2,
            lm_head_draft=True,
            ngram_draft_tokens=15,
            vision=True,
        ),
        profile(
            "Bonsai2-27B VL · 5060Ti", engine_5060ti, bonsai,
            model_id="bonsai-27b",
            max_context=131072,
            max_concurrency=2,
            prefill_chunk=768,
            default_max_tokens=65536,
            default_thinking_budget=32768,
            host_kv_mib=2048,
            spec="mtp",
            draft_tokens=2,
            lm_head_draft=True,
            ngram_draft_tokens=15,
            vision=True,
        ),
    ]
    for card, engine, card_overrides in (
        ("4080s", engine_4080s,
         {"max_context": 262144, "max_concurrency": 3, "prefill_chunk": 1024}),
        ("4090", engine_4090,
         {"max_context": 262144, "max_concurrency": 3, "prefill_chunk": 1408}),
        ("5060Ti", engine_5060ti,
         {"max_context": 131072, "max_concurrency": 2, "prefill_chunk": 768,
          "host_kv_mib": 2048}),
    ):
        presets.append(
            profile(
                f"Bonsai2.5-27B VL · {card}", engine, bonsai25,
                model_id="bonsai25-27b",
                default_max_tokens=65536,
                default_thinking_budget=32768,
                spec="mtp",
                draft_tokens=2,
                lm_head_draft=True,
                ngram_draft_tokens=15,
                vision=True,
                **card_overrides,
            )
        )
    # 同一个 GSQ-RCO 产物有三种量化档（IQ3_S / IQ3_XXS / IQ2_S），组件完全相同，只是量化
    # 激进程度不同；每档都在三张卡上给一份预设，否则界面里只有 IQ3_S 可选。
    for quant, gsq_artifact in (
        ("IQ3_S", gsq),
        ("IQ3_XXS", gsq_xxs),
        ("IQ2_S", gsq_iq2),
    ):
        for card, engine, card_overrides in (
            ("4080s", engine_4080s,
             {"max_context": 262144, "max_concurrency": 2, "prefill_chunk": 1024}),
            ("4090", engine_4090,
             {"max_context": 131072, "max_concurrency": 2, "prefill_chunk": 1408}),
            # 16 GB: 49152 tokens at concurrency 2 with --spec mtp is the largest pairing measured to
            # start (65536 needs 2.80 GiB of runtime reservation against 2.60 GiB free after the 12.13
            # GiB artifact). Without speculation 81920 fits, and the automatic capacity mode reserves an
            # extra 1 GiB of headroom that does not, so the token count is explicit here. 更小的量化
            # 档沿用同一保守配对（没有在 16 GB 卡上实测过更大的上下文）。
            ("5060Ti", engine_5060ti,
             {"max_context": 49152, "max_concurrency": 2, "prefill_chunk": 768,
              "kv_capacity": 49152}),
        ):
            # The artifact does carry the indexed proposal head, but on this 12 GiB trunk
            # --lm-head-draft measured inside the run-to-run noise (45.8 -> 46.1 tok/s at one draft),
            # so the preset leaves it off and spends the 0.33 GiB on context instead. Two drafts of the
            # full-vocabulary MTP head measure best on prose.
            presets.append(
                profile(
                    f"GSQ-RCO {quant} · {card}", engine, gsq_artifact,
                    model_id="qwen3.8-27b-gsq-rco",
                    kv_capacity=card_overrides.get("kv_capacity", "auto"),
                    spec="mtp",
                    draft_tokens=2,
                    default_max_tokens=32768,
                    **{k: v for k, v in card_overrides.items() if k != "kv_capacity"},
                )
            )
    if Path(dspine).is_file():
        # DSpine 只换 draft：目标权重与上面的 int8 产物相同（新产物从旧产物导入）。
        presets.append(
            profile(
                "Qwen3.8-27B int8 + DSpine · 4080s", engine_4080s, dspine,
                model_id="qwen3.8-27b",
                max_context=262144,
                max_concurrency=2,
                prefill_chunk=1024,
                max_pending_requests=10,
                pending_timeout_ms=600000,
                spec="dspine",
                draft_tokens=15,
                preserve_thinking=True,
                device_state_slots=3,
                host_state_slots=4,
                host_kv_mib=4096,
            )
        )
        presets.append(
            profile(
                "Qwen3.8-27B int8 + DSpine · 4090", engine_4090, dspine,
                model_id="qwen3.8-27b",
                max_context=100000,
                max_concurrency=3,
                prefill_chunk=1408,
                max_pending_requests=10,
                pending_timeout_ms=600000,
                spec="dspine",
                draft_tokens=15,
                preserve_thinking=True,
                device_state_slots=3,
                host_state_slots=4,
                host_kv_mib=4096,
            )
        )
    # -- Qwen4-35B-A3B：走本仓库现用的上游引擎（build-4080s），配置见 configs/qwen4-*.ini --
    upstream_engine = str(REPO_ROOT / "build-4080s" / "apps" / "ninfer-serve.exe")

    def qwen4_artifact(filename: str) -> str:
        """模型目录里找，其次 D:/models，最后落到首个配置目录（下载后会出现在那里）。"""
        candidates = [Path(root) / filename for root in roots]
        candidates.append(Path("E:/models") / filename)
        candidates.append(Path("D:/models") / filename)
        candidates.append(REPO_ROOT / "models" / filename)
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return str(Path(roots[0]) / filename)

    qwen4_artifacts = {
        "q4": qwen4_artifact("qwen4-35b-a3b-q4-ninfer-v3.ninfer"),
        "q4v": qwen4_artifact("qwen4-35b-a3b-q4v-ninfer-v3.ninfer"),
        # Unsloth UD-IQ4_XS 的块直拷版：专家更小、表是 IQ4_NL、带 proposal 头。
        "iq4xs": qwen4_artifact("qwen4-35b-a3b-iq4xs-ninfer-v3.ninfer"),
    }
    qwen4_common = dict(
        model_id="qwen4-35b-a3b",
        port=8083,
        kv_dtype="int8",
        spec="mtp",
        adaptive_mtp=True,
        default_max_tokens=2048,
    )
    presets.extend(
        [
            profile(
                "Qwen4-35B-A3B Q4/Q5（32 GB 卡，专家进显存）",
                upstream_engine,
                qwen4_artifacts["q4"],
                config="configs/qwen4-35b-a3b-4080s.ini",
                max_context=16384,
                max_concurrency=2,
                expert_residency="device",
                ngram_residency="ram",
                draft_tokens=7,
                draft_min_p=0.6,
                **qwen4_common,
            ),
            profile(
                "Qwen4-35B-A3B Q4/Q5 + Vision（32 GB 卡）",
                upstream_engine,
                qwen4_artifacts["q4v"],
                config="configs/qwen4-35b-a3b-4080s-vision.ini",
                max_context=16384,
                max_concurrency=2,
                vision=True,
                expert_residency="device",
                ngram_residency="ram",
                draft_tokens=7,
                draft_min_p=0.6,
                **qwen4_common,
            ),
            profile(
                "Qwen4-35B-A3B IQ4_XS/IQ4_NL（最快，32 GB 卡）",
                upstream_engine,
                qwen4_artifacts["iq4xs"],
                config="configs/qwen4-35b-a3b-iq4xs.ini",
                max_context=16384,
                max_concurrency=2,
                vision=True,
                expert_residency="device",
                ngram_residency="ram",
                draft_tokens=7,
                draft_min_p=0.6,
                **qwen4_common,
            ),
            profile(
                "Qwen4-35B-A3B Q4/Q5（16 GB 卡，专家放内存）",
                upstream_engine,
                qwen4_artifacts["q4"],
                config="configs/qwen4-35b-a3b-16gb.ini",
                max_context=8192,
                max_concurrency=1,
                expert_residency="host",
                ngram_residency="ram",
                draft_tokens=3,
                draft_min_p=0.5,
                **qwen4_common,
            ),
        ]
    )
    return presets


# ---------------------------------------------------------------------- 存储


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
        return settings

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        settings = self.settings
        for key in ("ui_port", "engine_binary", "models_roots", "last_values", "last_profile",
                    "hf_endpoint", "hf_proxy"):
            if key in patch:
                settings[key] = patch[key]
        self._settings = settings
        self._write_json(self.settings_path, settings)
        return settings

    # -- profiles ----------------------------------------------------------
    def _fill_engine(self, values: dict[str, Any]) -> dict[str, Any]:
        """用本机当前配置补上为空的引擎路径。

        引擎是机器级设置：内置预设里写的是仓库内的构建路径（``build-4080s/apps/...``），而本机
        引擎可能来自下载的 release——bootstrap 用 ``--engine`` 把它写进 settings，预设并不知道。
        档案里的引擎为空时不补，载入预设与「导出 .bat」都会带着一个空路径。
        """

        if values.get("engine_binary"):
            return values
        engine = str(self.settings.get("engine_binary") or "")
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
            out.append({
                "name": name,
                "values": self._fill_engine(values),
                "builtin": bool(entry.get("builtin")),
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

    def save_profile(self, name: str, values: dict[str, Any], builtin: bool = False) -> dict[str, Any]:
        import datetime as _dt

        name = name.strip()
        if not name:
            raise ValueError("档案名不能为空")
        normalized, errors = normalize(values)
        self._profiles["profiles"][name] = {
            "values": normalized,
            "builtin": builtin,
            "updated": _dt.datetime.now().isoformat(timespec="seconds"),
        }
        self._profiles["last"] = name
        self._write_json(self.profiles_path, self._profiles)
        return {"name": name, "values": normalized, "builtin": builtin, "errors": errors}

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
            # 预设可能因为 artifact 暂时找不到而不出现在集合里（文件名/目录变化），
            # 只要档案指向的权重还在盘上就别动它，避免把用户正在用的配置删掉。
            values = entry.get("values") or {}
            artifact = str(values.get("artifact") or "")
            if artifact and Path(artifact).is_file():
                continue
            del self._profiles["profiles"][name]
            removed.append(name)
        if removed:
            if self._profiles.get("last") in removed:
                self._profiles["last"] = None
            self._write_json(self.profiles_path, self._profiles)
        return removed

    def import_presets(self, overwrite: bool = False) -> list[str]:
        """导入内置预设；默认只补缺失的。返回新增的名字。"""

        added: list[str] = []
        previous_last = self._profiles.get("last")
        settings_roots = [str(path) for path in (self.settings.get("models_roots") or []) if str(path).strip()]
        for preset in builtin_presets(settings_roots or None):
            name = preset["name"]
            if name in self._profiles["profiles"] and not overwrite:
                continue
            self.save_profile(name, preset["values"], builtin=True)
            added.append(name)
        # save_profile 会把 last 改成最后一个预设；首次导入时改为第一个，其余情况保持原值。
        if previous_last is not None:
            self._profiles["last"] = previous_last
        elif added:
            self._profiles["last"] = added[0]
        self._write_json(self.profiles_path, self._profiles)
        return added