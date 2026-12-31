"""对话（Agent）：单会话持久历史 + 只读工具调用。

- :class:`ChatHistory` 把单个会话写到 ``<launcher home>/chat/session.json``（原子写），供界面刷新
  和 launcher 重启后恢复。
- :func:`run_agent` 是一轮“多轮对话 + 工具调用”循环：把最近的历史交给 serve 的
  ``/v1/chat/completions``，模型返回 ``tool_calls`` 就调用本进程的只读工具并把结果作为 ``tool``
  消息续一轮，最多 ``max_rounds`` 轮；serve 不接受 ``tools`` 时退回普通单轮对话。
- 工具都只读（进程状态、指标、日志、本地模型文件、下载目录）；``chat`` 是注入的一轮聊天调用，
  由 launcher 接到 serve，测试里可以替换成假的响应。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

from . import config

MAX_MESSAGES = 200       # rows kept in session.json
CONTEXT_MESSAGES = 30    # most recent rows sent back to the model
CONTEXT_CHARS = 80_000   # character budget for that history
MAX_ROUNDS = 6           # tool-call rounds per user turn
TOOL_RESULT_CHARS = 4_000
STEP_PREVIEW_CHARS = 600
MAX_TOOL_LINES = 60
MAX_IMAGES_PER_MESSAGE = 4
MAX_IMAGES_PER_CONTEXT = 8
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_MESSAGE_IMAGE_BYTES = 16 * 1024 * 1024
IMAGE_MIME_SUFFIXES = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "image/bmp": "bmp",
}
_IMAGE_ID = re.compile(r"^[0-9a-f]{32}$")

SYSTEM_PROMPT = (
    "你是 NInfer Launcher 的内置助手。你可以调用只读工具查询本机 serve 的运行状态、实时指标、"
    "最近的日志、本地模型文件和下载目录里的模型。回答用户的问题时，需要事实数据就先调用工具；"
    "工具失败或没有数据就如实说明。用用户提问的语言回答，保持简洁。不要编造工具没有返回的信息。"
)


class ChatError(RuntimeError):
    """One chat-completions round failed against the serve endpoint."""

    def __init__(self, message: str, *, tools_rejected: bool = False) -> None:
        super().__init__(message)
        self.tools_rejected = tools_rejected


def decode_image_data_url(data_url: str) -> tuple[str, bytes]:
    """Validate one uploaded image data URL and return ``(mime, bytes)``."""

    if not isinstance(data_url, str):
        raise ValueError("图片必须是 base64 data URL")
    header, separator, payload = data_url.partition(",")
    if not separator or not header.startswith("data:") or not header.endswith(";base64"):
        raise ValueError("图片必须是 base64 data URL")
    mime = header[5:-7].strip().lower()
    if mime not in IMAGE_MIME_SUFFIXES:
        raise ValueError("不支持的图片格式（仅支持 PNG、JPEG、WebP、GIF、BMP）")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("图片 base64 数据无效") from None
    if not raw:
        raise ValueError("图片不能为空")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f"单张图片不能超过 {MAX_IMAGE_BYTES // (1024 * 1024)} MiB")
    magic_ok = {
        "image/png": raw.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg": raw.startswith(b"\xff\xd8\xff"),
        "image/webp": len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP",
        "image/gif": raw[:6] in (b"GIF87a", b"GIF89a"),
        "image/bmp": raw.startswith(b"BM"),
    }[mime]
    if not magic_ok:
        raise ValueError("图片内容与声明的格式不符")
    return mime, raw


def _image_name(name: Any) -> str:
    text = str(name or "image").replace("\\", "/").split("/")[-1]
    text = "".join(ch for ch in text if ch.isprintable()).strip()
    return (text or "image")[:120]


# ---------------------------------------------------------------- history


class ChatHistory:
    """The single conversation, persisted as ``chat/session.json`` under the launcher home."""

    def __init__(self, home: Path | str) -> None:
        self.path = Path(home) / "chat" / "session.json"
        self.images_dir = self.path.parent / "images"
        self._lock = threading.Lock()
        self.messages: list[dict[str, Any]] = []
        self.updated_at: float | None = None
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        messages = data.get("messages") if isinstance(data, dict) else None
        if isinstance(messages, list):
            self.messages = [
                item for item in messages
                if isinstance(item, dict) and item.get("role") in ("user", "assistant")
            ]
        else:
            self.messages = []
        self.updated_at = data.get("updated_at") if isinstance(data, dict) else None

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.updated_at = time.time()
        payload = {"updated_at": self.updated_at, "messages": self.messages}
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temporary, self.path)

    def append(self, message: dict[str, Any]) -> dict[str, Any]:
        item = dict(message)
        item.setdefault("id", uuid.uuid4().hex[:12])
        item["created_at"] = time.time()
        with self._lock:
            self.messages.append(item)
            if len(self.messages) > MAX_MESSAGES:
                dropped = self.messages[: len(self.messages) - MAX_MESSAGES]
                del self.messages[: len(self.messages) - MAX_MESSAGES]
                self._delete_images(dropped)
            self._save_locked()
        return item

    def remove(self, message_id: str) -> None:
        """Remove one row (used to roll back a user turn that failed before any reply)."""

        with self._lock:
            for index in range(len(self.messages) - 1, -1, -1):
                if self.messages[index].get("id") != message_id:
                    continue
                removed = self.messages.pop(index)
                self._delete_images([removed])
                self._save_locked()
                return

    def clear(self) -> None:
        with self._lock:
            removed = self.messages
            self.messages = []
            self._save_locked()
            self._delete_images(removed)

    def public(self) -> dict[str, Any]:
        with self._lock:
            return {"messages": [dict(item) for item in self.messages], "updated_at": self.updated_at}

    def save_images(self, images: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Decode and persist uploaded images, returning metadata safe for session.json."""

        if len(images) > MAX_IMAGES_PER_MESSAGE:
            raise ValueError(f"每条消息最多 {MAX_IMAGES_PER_MESSAGE} 张图片")
        decoded: list[tuple[str, str, bytes]] = []
        total = 0
        for item in images:
            if not isinstance(item, dict):
                raise ValueError("图片项格式无效")
            mime, raw = decode_image_data_url(str(item.get("data_url") or ""))
            total += len(raw)
            if total > MAX_MESSAGE_IMAGE_BYTES:
                raise ValueError(
                    f"单条消息的图片合计不能超过 {MAX_MESSAGE_IMAGE_BYTES // (1024 * 1024)} MiB"
                )
            decoded.append((_image_name(item.get("name")), mime, raw))
        stored: list[dict[str, Any]] = []
        with self._lock:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            for name, mime, raw in decoded:
                image_id = uuid.uuid4().hex
                target = self.images_dir / f"{image_id}.{IMAGE_MIME_SUFFIXES[mime]}"
                temporary = target.with_name(target.name + ".tmp")
                temporary.write_bytes(raw)
                os.replace(temporary, target)
                stored.append({"id": image_id, "name": name, "mime": mime, "size": len(raw)})
        return stored

    def _image_path(self, image: dict[str, Any]) -> Path | None:
        image_id = image.get("id") if isinstance(image, dict) else None
        mime = str(image.get("mime") or "") if isinstance(image, dict) else ""
        if not isinstance(image_id, str) or not _IMAGE_ID.fullmatch(image_id):
            return None
        suffix = IMAGE_MIME_SUFFIXES.get(mime)
        return self.images_dir / f"{image_id}.{suffix}" if suffix else None

    def image_file(self, image_id: str) -> tuple[Path, str] | None:
        if not isinstance(image_id, str) or not _IMAGE_ID.fullmatch(image_id):
            return None
        for mime, suffix in IMAGE_MIME_SUFFIXES.items():
            candidate = self.images_dir / f"{image_id}.{suffix}"
            if candidate.is_file():
                return candidate, mime
        return None

    def image_data_url(self, image: dict[str, Any]) -> str | None:
        path = self._image_path(image)
        if path is None:
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        mime = str(image.get("mime") or "")
        if mime not in IMAGE_MIME_SUFFIXES:
            return None
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    def _delete_images(self, messages: list[dict[str, Any]]) -> None:
        for message in messages:
            images = message.get("images") if isinstance(message, dict) else None
            if not isinstance(images, list):
                continue
            for image in images:
                path = self._image_path(image)
                if path is not None:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass


def build_context(
    messages: list[dict[str, Any]],
    *,
    include_images: bool = True,
    image_loader: Callable[[dict[str, Any]], str | None] | None = None,
) -> list[dict[str, Any]]:
    """System prompt plus the newest history rows that fit the count and character budget.

    Images are loaded as data-URL ``image_url`` content parts. At most
    ``MAX_IMAGES_PER_CONTEXT`` images from the newest rows are resent; older image
    attachments fall back to their text so a long conversation stays bounded.
    """

    context: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    selected: list[dict[str, Any]] = []
    budget = CONTEXT_CHARS
    image_budget = MAX_IMAGES_PER_CONTEXT
    for item in reversed(messages):
        role = item.get("role")
        if role not in ("user", "assistant"):
            continue
        text = str(item.get("content") or "")
        if selected and (len(selected) >= CONTEXT_MESSAGES or len(text) > budget):
            break
        image_parts: list[dict[str, Any]] = []
        if include_images and image_loader is not None and image_budget > 0:
            images = item.get("images")
            if isinstance(images, list):
                for image in images:
                    if image_budget <= 0:
                        break
                    if not isinstance(image, dict):
                        continue
                    url = image_loader(image)
                    if not url:
                        continue
                    image_parts.append({"type": "image_url", "image_url": {"url": url}})
                    image_budget -= 1
        content: Any = text
        if image_parts:
            content = ([{"type": "text", "text": text}] if text else []) + image_parts
        selected.append({"role": role, "content": content})
        budget -= len(text)
        if budget <= 0:
            break
    context.extend(reversed(selected))
    return context


# ------------------------------------------------------------------ tools


class ToolContext:
    """What the read-only tools need from the running launcher."""

    def __init__(
        self,
        *,
        manager: Any = None,
        logbus: Any = None,
        gpu: Callable[[], dict[str, Any]] | None = None,
        models_roots: list[str] | None = None,
        catalog: Any = None,
    ) -> None:
        self.manager = manager
        self.logbus = logbus
        self.gpu = gpu
        self.models_roots = list(models_roots or [])
        self.catalog = tuple(catalog) if catalog is not None else tuple(config.MODEL_CATALOG)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _tool_status(ctx: ToolContext) -> dict[str, Any]:
    snapshot = ctx.manager.snapshot() if ctx.manager is not None else {}
    argv = list(snapshot.get("argv") or [])
    model_id = None
    if "--model-id" in argv:
        index = argv.index("--model-id")
        if index + 1 < len(argv):
            model_id = argv[index + 1]
    result: dict[str, Any] = {
        "state": snapshot.get("state"),
        "pid": snapshot.get("pid"),
        "host": snapshot.get("host"),
        "port": snapshot.get("port"),
        "model_id": model_id,
        "artifact": argv[1] if len(argv) > 1 else None,
        "uptime_s": snapshot.get("uptime_s"),
    }
    if ctx.gpu is not None:
        try:
            gpu = ctx.gpu()
            if gpu:
                result["gpu"] = {
                    key: gpu.get(key)
                    for key in ("name", "total_mib", "used_mib", "free_mib", "util_percent", "temp_c", "ok")
                }
        except Exception as exc:  # noqa: BLE001 - the tool reports what it can read
            result["gpu"] = {"error": str(exc)}
    return result


def _tool_logs(ctx: ToolContext, lines: Any = 40) -> dict[str, Any]:
    try:
        count = int(lines)
    except (TypeError, ValueError):
        count = 40
    count = max(1, min(count, MAX_TOOL_LINES))
    if ctx.logbus is None:
        return {"lines": []}
    return {"lines": [str(item.get("text") or "") for item in ctx.logbus.tail(count)]}


def _tool_models(ctx: ToolContext) -> dict[str, Any]:
    models = config.scan_models(ctx.models_roots) if ctx.models_roots else []
    return {
        "roots": ctx.models_roots,
        "count": len(models),
        "models": [
            {
                "name": model.get("name"),
                "size_gib": round((model.get("size") or 0) / 1024 ** 3, 2),
                "parts": model.get("parts") or 0,
            }
            for model in models[:40]
        ],
    }


def _tool_catalog(ctx: ToolContext, query: Any = "") -> dict[str, Any]:
    text = str(query or "").strip().lower()
    matches = []
    for entry in ctx.catalog:
        haystack = " ".join(str(entry.get(key) or "") for key in (
            "label", "note", "repo", "filename", "preset", "group")).lower()
        if text and text not in haystack:
            continue
        matches.append({
            "label": entry.get("label"),
            "size_gb": entry.get("size_gb"),
            "repo": entry.get("repo"),
            "filename": entry.get("filename"),
            "preset": entry.get("preset") or None,
            "note": _truncate(str(entry.get("note") or ""), 160),
        })
        if len(matches) >= 15:
            break
    return {"query": text, "total": len(ctx.catalog), "matches": matches}


def _metric(text: str, name: str) -> float | None:
    prefix = "ninfer:" + name
    for line in text.splitlines():
        if line.startswith(prefix + " "):
            try:
                return float(line[len(prefix) + 1 :].strip())
            except ValueError:
                return None
    return None


async def _tool_metrics(ctx: ToolContext) -> dict[str, Any]:
    manager = ctx.manager
    if manager is None or manager.state not in ("ready", "external"):
        return {"ok": False, "error": "serve 未运行"}
    import httpx

    base = f"http://{manager.host}:{manager.port}"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            stats = (await client.get(base + "/stats")).json()
            try:
                slots = (await client.get(base + "/slots")).json()
            except Exception:  # noqa: BLE001 - slots are optional decoration
                slots = []
            try:
                metrics_text = (await client.get(base + "/metrics")).text
            except Exception:  # noqa: BLE001 - metrics are optional decoration
                metrics_text = ""
    except Exception as exc:  # noqa: BLE001 - the tool reports what it can read
        return {"ok": False, "error": f"读取 serve 指标失败：{exc}"}
    capacity = stats.get("capacity") or {}
    counters = stats.get("counters") or {}
    scheduler = stats.get("scheduler") or {}
    occupancy = stats.get("occupancy") or {}
    slot_list = slots if isinstance(slots, list) else []
    return {
        "ok": True,
        "model": stats.get("model") or "",
        "scheduler": {
            "running": scheduler.get("running"),
            "waiting": scheduler.get("waiting"),
            "prefilling": scheduler.get("prefilling"),
        },
        "kv": {
            "pages": capacity.get("kv_capacity_pages"),
            "occupied_pages": occupancy.get("device_main_kv_pages"),
            "capacity_tokens": capacity.get("kv_capacity_tokens"),
        },
        "slots": {
            "total": len(slot_list),
            "busy": sum(1 for slot in slot_list if slot.get("is_processing")),
        },
        "counters": {
            key: counters.get(key)
            for key in ("computed_prefill_tokens", "committed_decode_tokens",
                        "reused_prompt_tokens", "terminal_pending")
        },
        "metrics": {
            name: _metric(metrics_text, name)
            for name in ("requests_total", "draft_tokens_total", "draft_accepted_tokens_total",
                         "prefix_cache_hit_tokens_total", "throughput_tokens_per_second")
        },
    }


def _fn(name: str, description: str, properties: dict[str, Any] | None = None,
        required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }


TOOL_SPECS: list[dict[str, Any]] = [
    _fn("launcher_status", "Query the running ninfer-serve state, its model and the GPU memory."),
    _fn("launcher_metrics", "Query live inference metrics: throughput counters, KV pages, queue, slots, draft acceptance."),
    _fn("launcher_logs", "Read the most recent launcher and serve log lines.",
        {"lines": {"type": "integer", "description": "how many lines (1-60), default 40"}}),
    _fn("launcher_models", "List the local .ninfer model files found in the configured model folders."),
    _fn("launcher_catalog", "Search the launcher's model download catalog and presets by keyword.",
        {"query": {"type": "string", "description": "model name, quantisation, repository or preset keyword"}},
        ["query"]),
]

TOOLS: dict[str, Callable[..., Any]] = {
    "launcher_status": _tool_status,
    "launcher_metrics": _tool_metrics,
    "launcher_logs": _tool_logs,
    "launcher_models": _tool_models,
    "launcher_catalog": _tool_catalog,
}


async def call_tool(ctx: ToolContext, name: str, arguments: dict[str, Any]) -> Any:
    func = TOOLS.get(name)
    if func is None:
        return {"error": f"unknown tool: {name}"}
    try:
        if asyncio.iscoroutinefunction(func):
            return await func(ctx, **arguments)
        return await asyncio.to_thread(func, ctx, **arguments)
    except TypeError as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
    except Exception as exc:  # noqa: BLE001 - a failing tool reports back to the model
        return {"error": f"{name} failed: {exc}"}


# ------------------------------------------------------------------ agent


ChatCall = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
EventSink = Callable[[dict[str, Any]], Any]


async def _emit(sink: EventSink | None, event: dict[str, Any]) -> None:
    if sink is None:
        return
    result = sink(event)
    if inspect.isawaitable(result):
        await result


async def run_agent(
    history: ChatHistory,
    content: str,
    *,
    chat: ChatCall,
    ctx: ToolContext,
    images: list[dict[str, Any]] | None = None,
    include_images: bool = True,
    use_tools: bool = True,
    max_tokens: int = 8192,
    temperature: float | None = None,
    max_rounds: int = MAX_ROUNDS,
    on_event: EventSink | None = None,
) -> dict[str, Any]:
    """Run one user turn: append it, loop through tool calls, append and return the reply."""

    text = (content or "").strip()
    image_meta = [dict(image) for image in (images or []) if isinstance(image, dict)]
    if not text and not image_meta:
        raise ValueError("消息或图片不能为空")
    if len(image_meta) > MAX_IMAGES_PER_MESSAGE:
        raise ValueError(f"每条消息最多 {MAX_IMAGES_PER_MESSAGE} 张图片")
    user_message: dict[str, Any] = {"role": "user", "content": text}
    if image_meta:
        user_message["images"] = image_meta
    user_row = history.append(user_message)
    tools_enabled = bool(use_tools)
    rounds = max(1, min(int(max_rounds or MAX_ROUNDS), 10))
    steps: list[dict[str, Any]] = []
    reply_content = ""
    reply_reasoning = ""
    timings: Any = None

    try:
        messages = build_context(
            history.messages,
            include_images=include_images,
            image_loader=history.image_data_url,
        )
        for index in range(rounds):
            await _emit(on_event, {"type": "round", "round": index + 1, "tools": tools_enabled})
            request: dict[str, Any] = {"messages": messages, "max_tokens": max_tokens}
            if temperature is not None and temperature >= 0:
                request["temperature"] = temperature
            if tools_enabled:
                request["tools"] = TOOL_SPECS
            try:
                response = await chat(request, on_event)
            except ChatError as exc:
                if tools_enabled and index == 0 and exc.tools_rejected:
                    # The serve build does not accept `tools`: fall back to a plain chat completion.
                    tools_enabled = False
                    try:
                        response = await chat(
                            {k: v for k, v in request.items() if k != "tools"}, on_event)
                    except ChatError as retry_exc:
                        raise retry_exc from exc
                else:
                    raise

            choice = (response.get("choices") or [{}])[0] or {}
            message = choice.get("message") or {}
            reply_content = str(message.get("content") or "")
            reply_reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
            if response.get("timings") is not None:
                timings = response.get("timings")
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                break

            messages.append({"role": "assistant", "content": reply_content, "tool_calls": tool_calls})
            for call in tool_calls:
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                raw = function.get("arguments") or "{}"
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) else dict(raw)
                except Exception:  # noqa: BLE001 - malformed arguments reach the tool as empty
                    arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {}
                await _emit(on_event, {"type": "tool_call", "tool": name, "args": arguments})
                started = time.time()
                result = await call_tool(ctx, name, arguments)
                elapsed_ms = round((time.time() - started) * 1000, 1)
                payload = _truncate(json.dumps(result, ensure_ascii=False, default=str), TOOL_RESULT_CHARS)
                steps.append({
                    "tool": name,
                    "args": arguments,
                    "result_preview": _truncate(payload, STEP_PREVIEW_CHARS),
                    "ms": elapsed_ms,
                })
                await _emit(on_event, {
                    "type": "tool_result", "tool": name,
                    "result_preview": steps[-1]["result_preview"], "ms": elapsed_ms,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id") or f"call_{len(steps)}",
                    "content": payload,
                })
        else:
            if not reply_content:
                reply_content = "（已达到工具调用轮次上限）"
    except BaseException:
        # Failed turns keep no orphaned user rows or uploaded image files.
        try:
            history.remove(str(user_row.get("id") or ""))
        except Exception:  # noqa: BLE001
            pass
        raise

    reply: dict[str, Any] = {"role": "assistant", "content": reply_content, "steps": steps}
    if reply_reasoning:
        reply["reasoning"] = reply_reasoning
    if timings is not None:
        reply["timings"] = timings
    return history.append(reply)
