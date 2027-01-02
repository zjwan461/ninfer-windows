"""NInfer Launcher：本地 WebUI + serve 进程监督（FastAPI 应用）。

启动方式（由仓库根目录的 start-launcher.bat 调用）::

    python tools/launcher/launcher.py [--port 8100] [--no-browser]

只绑定 127.0.0.1：这是单机、单属主的本地工具。
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import shutil
import sys
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# 允许 ``python tools/launcher/launcher.py`` 与 ``python -m tools.launcher.launcher`` 两种入口。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.launcher import config  # noqa: E402
from tools.launcher import agent  # noqa: E402
from tools.launcher.downloads import (  # noqa: E402
    MAX_CONCURRENT,
    MAX_CONNECTIONS,
    DownloadManager,
)
from tools.launcher import process  # noqa: E402
from tools.launcher.process import GpuMonitor, LogBus, ServeManager, kill_pid, port_in_use  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"


# --------------------------------------------------------------------- 请求模型


class ValuesBody(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)


class PlanBody(ValuesBody):
    min_vram_gb: int | None = None


class ProfileBody(BaseModel):
    name: str
    values: dict[str, Any] = Field(default_factory=dict)


class SettingsBody(BaseModel):
    ui_port: int | None = None
    engine_binary: str | None = None
    models_roots: list[str] | None = None
    last_profile: str | None = None
    hf_endpoint: str | None = None
    hf_proxy: str | None = None
    hf_connections: int | None = None


class DownloadBody(BaseModel):
    repo: str
    filename: str
    dest_root: str | None = None
    endpoint: str | None = None
    proxy: str | None = None
    connections: int | None = None
    bundle: str | None = None
    role: str | None = None
    table_key: str | None = None


class ChatImageBody(BaseModel):
    name: str = ""
    data_url: str


class ChatSendBody(BaseModel):
    content: str = ""
    images: list[ChatImageBody] = Field(default_factory=list)
    tools: bool = True
    max_tokens: int = 8192
    temperature: float | None = None
    max_rounds: int = 6


class KillExternalBody(BaseModel):
    pid: int


# ----------------------------------------------------------------------- 应用


def build_app(store: config.Store, ui_port: int) -> FastAPI:
    logbus = LogBus()
    manager = ServeManager(logbus, log_dir=store.home / "logs")
    # 记住上次用的端口：否则重启 launcher 后 status/monitor 还去探 8080，
    # 而服务在别的端口上（configs/*.ini 里写的是 8083），面板就会一直显示“未运行”。
    saved_values = store.settings.get("last_values") or {}
    if isinstance(saved_values, dict) and (saved_values.get("host") or saved_values.get("port")):
        try:
            manager.bind(
                str(saved_values.get("host") or "127.0.0.1"),
                int(saved_values.get("port") or 8080),
            )
        except (TypeError, ValueError):
            pass
    gpu = GpuMonitor()
    downloads = DownloadManager(state_path=store.home / "downloads.json")
    chat_history = agent.ChatHistory(store.home)
    chat_lock = asyncio.Lock()


    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        logbus.bind_loop(loop)
        manager.bind_loop(loop)
        gpu.start()
        # 首次运行：导入内置预设。
        # 每次启动补齐新增的内置预设；同名条目不会被覆盖，用户改动保留。
        added = store.import_presets()
        removed = store.prune_builtin_profiles(
            {preset["name"] for preset in config.builtin_presets()}
        )
        if removed:
            logbus.append(f"已清理 {len(removed)} 个改名或移除的内置预设", "launcher")
        if added:
            logbus.append(f"已导入 {len(added)} 个内置预设", "launcher")
        forgotten = store.forget_missing_profile()
        if forgotten:
            logbus.append(f"上次选中的档案已不存在，已清除：{forgotten}", "launcher")

        last = store.settings.get("last_values") or {}
        host = str(last.get("host") or "127.0.0.1")
        port = int(last.get("port") or 8080)
        await manager.check_external(host, port)
        logbus.append(f"NInfer Launcher 启动（UI {ui_port}，serve 端口 {port}）", "launcher")
        try:
            yield
        finally:
            await gpu.stop()
            await downloads.shutdown()
            await manager.shutdown()

    app = FastAPI(title="NInfer Launcher", lifespan=lifespan)
    app.state.logbus = logbus
    app.state.manager = manager
    app.state.gpu = gpu
    app.state.store = store
    app.state.downloads = downloads
    app.state.chat_history = chat_history

    # ------------------------------------------------------------- 静态页面
    # 本地工具：页面资源一律禁止缓存，且资源 URL 带修改时间戳，改完代码刷新即生效。
    @app.middleware("http")
    async def no_cache_static(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> HTMLResponse:
        """Vite 构建产物（tools/launcher/web → tools/launcher/static）；未构建时给出中文提示。"""

        path = STATIC_DIR / "index.html"
        if not path.is_file():
            return HTMLResponse(
                "<!doctype html><meta charset='utf-8'><title>NInfer Launcher</title>"
                "<body style='font-family: sans-serif; padding: 2em'>"
                "<h1>前端尚未构建</h1>"
                "<p>在仓库根目录运行：</p>"
                "<pre>npm --prefix tools/launcher/web install\n"
                "npm --prefix tools/launcher/web run build</pre>"
                "<p>（需要 Node.js 18+；start-launcher.bat 检测到缺少构建产物时也会尝试自动构建。）</p>",
                status_code=503,
            )
        return HTMLResponse(
            path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )

    # ------------------------------------------------------------ 元信息
    @app.get("/api/schema")
    async def schema() -> dict[str, Any]:
        settings = store.settings
        return {
            # 引擎构建标识：卖的是二进制来自哪个档位，不是仓库级版本标签。
            "build": config.engine_identity(config.resolve_engine(settings["engine_binary"])),
            "ui_port": settings["ui_port"],
            "groups": [{"id": gid, "title": title} for gid, title in config.GROUPS],
            "fields": [fld.to_json() for fld in config.FIELDS],
            "defaults": config.default_values(config.resolve_engine(settings["engine_binary"])),
            "models_roots": settings["models_roots"],
            "context_ceiling": config.CONTEXT_CEILING,
            "presets": [preset["name"] for preset in config.builtin_presets()],
        }

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return store.settings

    @app.post("/api/settings")
    async def post_settings(body: SettingsBody) -> dict[str, Any]:
        patch = body.model_dump(exclude_none=True)
        return store.update_settings(patch)

    # -------------------------------------------------------------- 模型下载
    @app.get("/api/downloads")
    async def list_downloads() -> dict[str, Any]:
        settings = store.settings
        catalog = [dict(item) for item in config.MODEL_CATALOG]
        required_keys = {
            str(ref) for item in catalog for ref in (item.get("requires") or [])
            if isinstance(ref, str)
        }
        checked_entries = [
            item for item in catalog
            if item.get("kind") == "table" or str(item.get("key") or "") in required_keys
        ]
        files: dict[str, dict[str, Any]] = {}
        free_bytes: dict[str, int | None] = {}
        for root in settings["models_roots"]:
            base = Path(root).expanduser()
            root_files: dict[str, Any] = {}
            for item in checked_entries:
                filename = str(item.get("filename") or "")
                if not filename:
                    continue
                target = base / filename
                try:
                    present = target.is_file()
                    root_files[filename] = {
                        "exists": present,
                        "size": target.stat().st_size if present else None,
                    }
                except OSError:
                    root_files[filename] = {"exists": False, "size": None}
            files[root] = root_files
            try:
                free_bytes[root] = int(shutil.disk_usage(base).free)
            except OSError:
                free_bytes[root] = None
        return {
            "endpoint": settings["hf_endpoint"],
            "proxy": settings["hf_proxy"],
            "connections": settings["hf_connections"],
            "max_connections": MAX_CONNECTIONS,
            "job_concurrency": MAX_CONCURRENT,
            "mirrors": [{"value": url, "label": label} for url, label in config.HF_MIRRORS],
            "catalog": catalog,
            "roots": settings["models_roots"],
            "files": files,
            "free_bytes": free_bytes,
            "jobs": downloads.snapshot(),
        }

    @app.post("/api/downloads")
    async def start_download(body: DownloadBody) -> dict[str, Any]:
        settings = store.settings
        roots = settings["models_roots"]
        dest_root = body.dest_root or (roots[0] if roots else str(config.REPO_ROOT / "models"))
        endpoint = body.endpoint or settings["hf_endpoint"]
        proxy = settings["hf_proxy"] if body.proxy is None else body.proxy.strip()
        connections = settings["hf_connections"] if body.connections is None else body.connections
        try:
            job = downloads.start(
                body.repo, body.filename, dest_root, endpoint, proxy, connections=connections,
                bundle=body.bundle or "", role=body.role or "", table_key=body.table_key or "",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"errors": [str(exc)]}) from exc
        store.update_settings(
            {"hf_endpoint": endpoint, "hf_proxy": proxy, "hf_connections": connections}
        )
        suffix = f"（代理 {proxy}）" if proxy else "（直连/系统代理）"
        logbus.append(
            f"开始下载 {body.repo}/{body.filename} → {job['dest']} {suffix} · {connections} 线程",
            "launcher",
        )
        return job

    @app.post("/api/downloads/{job_id}/pause")
    async def pause_download(job_id: str) -> dict[str, Any]:
        if not downloads.pause(job_id):
            raise HTTPException(status_code=409, detail={"errors": ["任务不在下载中"]})
        return {"ok": True}

    @app.post("/api/downloads/{job_id}/resume")
    async def resume_download(job_id: str) -> dict[str, Any]:
        if not await downloads.resume(job_id):
            raise HTTPException(status_code=409, detail={"errors": ["任务无法继续（状态不支持）"]})
        return {"ok": True}

    @app.post("/api/downloads/{job_id}/cancel")
    async def cancel_download(job_id: str) -> dict[str, Any]:
        if not downloads.cancel(job_id):
            raise HTTPException(status_code=409, detail={"errors": ["任务不存在或已结束"]})
        return {"ok": True}

    @app.post("/api/downloads/{job_id}/clear")
    async def clear_download(job_id: str) -> dict[str, Any]:
        if not downloads.clear(job_id):
            raise HTTPException(status_code=409, detail={"errors": ["任务仍在进行中"]})
        return {"ok": True}

    @app.get("/api/models")
    async def models(roots: str | None = Query(default=None)) -> dict[str, Any]:
        settings = store.settings
        root_list = [item for item in (roots or ",").split(",") if item.strip()] if roots else settings["models_roots"]
        return {"roots": root_list, "models": config.scan_models(root_list)}

    @app.get("/api/artifact")
    async def artifact(path: str = Query(...)) -> dict[str, Any]:
        """artifact 的组件/架构/上下文上限，供表单提示与能力校验。"""

        info = await asyncio.to_thread(config.inspect_artifact, path)
        return info.to_json()

    # ------------------------------------------------------------- 命令行预览
    @app.post("/api/preview")
    async def preview(body: ValuesBody) -> dict[str, Any]:
        values, errors = config.normalize(body.values)
        semantic_errors, warnings = config.validate(values)
        argv = config.build_argv(values)
        return {
            "values": values,
            "argv": argv,
            "display": config.display_command(argv),
            "errors": errors + semantic_errors,
            "warnings": warnings,
        }

    @app.post("/api/estimate")
    async def estimate(body: ValuesBody) -> dict[str, Any]:
        """启动前预检：按当前空闲显存与主机内存估算够不够，并给出可用的上下文上限。"""

        values, _ = config.normalize(body.values)
        gpu = app.state.gpu.snapshot() if app.state.gpu else {}
        memory = config.host_memory()
        info = await asyncio.to_thread(config.inspect_artifact, values.get("artifact") or "")
        table_mib = await asyncio.to_thread(config.ngram_table_mib, values, info)
        free_now = gpu.get("free_mib") if gpu.get("ok") else None
        weights_mib = config.device_weights_mib(info, values)
        host_need = config.host_need_mib(info, values, table_mib=table_mib)
        free_after = None if free_now is None else float(free_now) - weights_mib
        host_available = memory.get("available_mib") if memory else None
        result = config.estimate_fit(
            free_after,
            values,
            limit=info.max_context,
            info=info,
            host_need_mib=host_need,
            host_available_mib=host_available,
        )
        result["weights_mib"] = round(weights_mib)
        result["free_now_mib"] = None if free_now is None else round(float(free_now))
        result["artifact_ok"] = info.ok
        result["moe"] = info.has_experts
        result["table_mib"] = round(table_mib)
        result["host_total_mib"] = None if memory is None else round(float(memory.get("total_mib") or 0))
        return result

    @app.post("/api/plan")
    async def plan(body: PlanBody) -> dict[str, Any]:
        """按本机当前空闲显存/可用内存选最大上下文与专家/embedding/表的放置方式。"""

        values, errors = config.normalize(body.values)
        info = await asyncio.to_thread(config.inspect_artifact, values.get("artifact") or "")
        gpu = app.state.gpu.snapshot() if app.state.gpu else {}
        memory = config.host_memory()
        result = config.optimize_plan(
            info, values, gpu, memory, min_vram_gb=body.min_vram_gb
        )
        result["errors"] = errors
        return result

    # ------------------------------------------------------------- 进程
    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        snapshot = manager.snapshot()
        snapshot["gpu"] = gpu.snapshot()
        snapshot["ui_port"] = store.settings["ui_port"]
        engine = snapshot["argv"][0] if snapshot["argv"] else store.settings["engine_binary"]
        snapshot["build"] = config.engine_identity(engine)
        return snapshot

    @app.post("/api/start")
    async def start(body: ValuesBody) -> dict[str, Any]:
        values, errors = config.normalize(body.values)
        semantic_errors, warnings = config.validate(values)
        if errors or semantic_errors:
            raise HTTPException(status_code=400, detail={"errors": errors + semantic_errors, "warnings": warnings})
        if manager.alive():
            raise HTTPException(status_code=409, detail={"errors": ["serve 已经在运行，请先停止"]})

        host = str(values.get("host") or "127.0.0.1")
        port = int(values.get("port") or 8080)
        started = await asyncio.to_thread(port_in_use, host, port, 0.5)
        if started:
            await manager.check_external(host, port)
            pid = manager.external_pid
            raise HTTPException(
                status_code=409,
                detail={
                    "errors": [
                        f"端口 {port} 已被占用（PID {pid}），请先停止该实例或换端口"
                        if pid else f"端口 {port} 已被占用，请换端口"
                    ],
                    "warnings": warnings,
                },
            )

        argv = config.build_argv(values)
        # 服务进程的工作目录用仓库根（上游资料/相对文件按它定位）。
        engine_dir = str(config.REPO_ROOT)
        store.update_settings({"last_values": values})
        snapshot = await manager.start(argv, engine_dir, host, port)
        snapshot["warnings"] = warnings
        return snapshot

    @app.post("/api/stop")
    async def stop() -> dict[str, Any]:
        try:
            return await manager.stop()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail={"errors": [str(exc)]}) from exc

    @app.post("/api/kill-external")
    async def kill_external(body: KillExternalBody) -> dict[str, Any]:
        ok, message = await asyncio.to_thread(kill_pid, body.pid)
        logbus.append(message, "launcher")
        if not ok:
            raise HTTPException(status_code=400, detail={"errors": [message]})
        await asyncio.sleep(0.5)
        last = store.settings.get("last_values") or {}
        await manager.check_external(str(last.get("host") or "127.0.0.1"), int(last.get("port") or 8080))
        return {"ok": True, "message": message}

    # ------------------------------------------------------------- 日志
    @app.get("/api/logs")
    async def logs(request: Request, history: int = Query(default=300, ge=0, le=4096)) -> StreamingResponse:
        async def event_stream() -> AsyncIterator[bytes]:
            queue = logbus.subscribe()
            try:
                for line in logbus.tail(history):
                    yield _sse(line)
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield b": ping\n\n"
                        continue
                    yield _sse(item)
            finally:
                logbus.unsubscribe(queue)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    @app.post("/api/logs/clear")
    async def clear_logs() -> dict[str, Any]:
        logbus.clear()
        return {"ok": True}

    # ------------------------------------------------------------- 观测代理
    @app.get("/api/monitor")
    async def monitor() -> JSONResponse:
        """把上游的 /stats + /slots 翻译成首页监控面板用的形状。

        面板最初对着旧引擎的 /monitor/stats，上游没有那条路由；这里逐项映射，
        前端不需要改动。速率用上游的 throughput_tokens_per_second 反推累计秒数。
        """

        import httpx

        if manager.state not in ("ready", "starting", "external"):
            return JSONResponse({"ok": False, "error": "serve 未运行"})
        base = f"http://{manager.host}:{manager.port}"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                stats = (await client.get(base + "/stats")).json()
                try:
                    slots = (await client.get(base + "/slots")).json()
                except Exception:  # noqa: BLE001 - 槽位信息是可选装饰
                    slots = []
                try:
                    metrics_text = (await client.get(base + "/metrics")).text
                except Exception:  # noqa: BLE001 - 指标缺失时退回 /stats
                    metrics_text = ""
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)})

        def metric(name: str) -> float | None:
            """从 Prometheus 文本里取一个 ninfer: 指标；取不到返回 None。"""

            prefix = "ninfer:" + name
            for line in metrics_text.splitlines():
                if line.startswith(prefix + " "):
                    try:
                        return float(line[len(prefix) + 1 :].strip())
                    except ValueError:
                        return None
            return None

        capacity = stats.get("capacity") or {}
        counters = stats.get("counters") or {}
        scheduler = stats.get("scheduler") or {}
        occupancy = stats.get("occupancy") or {}
        context_occupancy = (stats.get("context_cache") or {}).get("occupancy") or {}

        prefill_total = float(counters.get("computed_prefill_tokens") or 0)
        decode_total = float(counters.get("committed_decode_tokens") or 0)
        prefill_delta, window_seconds, decode_delta, _ = _windowed_rates(
            prefill_total, decode_total
        )

        slot_list = slots if isinstance(slots, list) else []
        # 草稿与命中计数只在 /metrics 里；/stats 与 /slots 都不给。
        drafted = int(metric("draft_tokens_total") or 0)
        accepted = int(metric("draft_accepted_tokens_total") or 0)
        cache_hit_tokens = metric("prefix_cache_hit_tokens_total")
        if cache_hit_tokens is None:
            cache_hit_tokens = float(counters.get("reused_prompt_tokens") or 0)
        completed_requests = metric("requests_total")

        return JSONResponse(
            {
                "ok": True,
                "object": stats.get("object") or "ninfer.stats",
                "model": stats.get("model") or "",
                "window_seconds": _MONITOR_WINDOW_SECONDS,
                "lanes": capacity.get("max_concurrency") or 0,
                "max_context": capacity.get("max_context") or 0,
                "draft_window": None,
                "totals": {
                    # 面板用 tokens/seconds 算速率，所以这里给窗口内的增量与窗口时长。
                    "prefill_tokens": prefill_delta,
                    "prefill_seconds": window_seconds,
                    "decode_tokens": decode_delta,
                    "decode_seconds": window_seconds,
                    "generated_tokens": decode_total,
                    "requests": int(
                        completed_requests
                        if completed_requests is not None
                        else (scheduler.get("terminal_pending") or 0)
                    ),
                    "prompt_tokens": prefill_total,
                    "cached_prompt_tokens": cache_hit_tokens,
                    "drafted": drafted,
                    "accepted": accepted,
                    "ngram_drafted": 0,
                    "ngram_accepted": 0,
                },
                "kv": {
                    "pages": int(capacity.get("kv_capacity_pages") or 0),
                    "occupied_pages": int(occupancy.get("device_main_kv_pages") or 0),
                    "capacity_tokens": int(capacity.get("kv_capacity_tokens") or 0),
                    "host_occupied_bytes": int(
                        context_occupancy.get("host_kv_bytes")
                        or occupancy.get("host_kv_bytes")
                        or 0
                    ),
                },
                "scheduler": {
                    "in_flight": int(scheduler.get("running") or 0),
                    "running": int(scheduler.get("running") or 0),
                    "prefilling": int(scheduler.get("prefilling") or 0),
                    "waiting": int(scheduler.get("waiting") or 0),
                },
                "slots": [
                    {
                        # 面板按 id/processing/retained/prompt_tokens/cached_tokens/checkpoints 渲染。
                        # 上游的 checkpoints 是数组，这里给数量（面板直接把该格当文本显示）。
                        "id": slot.get("id"),
                        "processing": bool(slot.get("is_processing")),
                        "retained": bool(slot.get("retained")),
                        "prompt_tokens": slot.get("n_prompt_tokens"),
                        "cached_tokens": slot.get("n_prompt_tokens_cache"),
                        "checkpoints": len(slot.get("checkpoints") or []),
                        "n_ctx": slot.get("n_ctx"),
                        "session": slot.get("session_digest"),
                    }
                    for slot in slot_list
                ],
            }
        )

    @app.get("/api/proxy/health")
    async def proxy_health() -> JSONResponse:
        return await _serve_json(manager, "/health")

    @app.get("/api/proxy/models")
    async def proxy_models() -> JSONResponse:
        return await _serve_json(manager, "/v1/models")

    # --------------------------------------------------------- 对话（Agent）
    @app.get("/api/chat/capabilities")
    async def chat_capabilities() -> dict[str, Any]:
        return await _chat_capabilities(manager)

    @app.get("/api/chat/history")
    async def chat_history_get() -> dict[str, Any]:
        return chat_history.public()

    @app.post("/api/chat/clear")
    async def chat_clear() -> dict[str, Any]:
        chat_history.clear()
        return chat_history.public()

    @app.get("/api/chat/images/{image_id}")
    async def chat_image(image_id: str) -> FileResponse:
        found = await asyncio.to_thread(chat_history.image_file, image_id)
        if found is None:
            raise HTTPException(status_code=404, detail={"errors": ["图片不存在或已清理"]})
        path, mime = found
        return FileResponse(
            path,
            media_type=mime,
            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=86400"},
        )

    @app.post("/api/chat/send")
    async def chat_send(body: ChatSendBody) -> StreamingResponse:
        """One user turn streamed as SSE: round / reasoning / content / tool events, then done."""

        text = (body.content or "").strip()
        if not text and not body.images:
            raise HTTPException(status_code=400, detail={"errors": ["消息或图片不能为空"]})
        capabilities = await _chat_capabilities(manager)
        if manager.state not in ("ready", "external"):
            raise HTTPException(status_code=409, detail={"errors": ["serve 尚未就绪，无法对话"]})
        if body.images and not capabilities["vision"]:
            raise HTTPException(
                status_code=400,
                detail={"errors": [capabilities.get("reason") or "当前模型不支持图片输入"]},
            )
        saved_images: list[dict[str, Any]] = []
        if body.images:
            try:
                saved_images = await asyncio.to_thread(
                    chat_history.save_images,
                    [{"name": image.name, "data_url": image.data_url} for image in body.images],
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail={"errors": [str(exc)]}) from exc
        model_id = capabilities.get("model_id") or "default"
        url = f"http://{manager.host}:{manager.port}/v1/chat/completions"
        use_tools = body.tools

        async def chat(request: dict[str, Any], emit: Any = None) -> dict[str, Any]:
            import httpx

            payload = {"model": model_id, "stream": True, **request}
            content = ""
            reasoning = ""
            calls: dict[int, dict[str, Any]] = {}
            timings: Any = None

            async def send(event: dict[str, Any]) -> None:
                if emit is not None:
                    maybe = emit(event)
                    if asyncio.iscoroutine(maybe):
                        await maybe

            async def consume(fragment: dict[str, Any]) -> None:
                nonlocal content, reasoning
                text = fragment.get("content")
                if isinstance(text, str) and text:
                    content += text
                    await send({"type": "content", "delta": text})
                think = fragment.get("reasoning_content") or fragment.get("reasoning")
                if isinstance(think, str) and think:
                    reasoning += think
                    await send({"type": "reasoning", "delta": think})
                for position, part in enumerate(fragment.get("tool_calls") or []):
                    if not isinstance(part, dict):
                        continue
                    raw_index = part.get("index")
                    index = int(raw_index) if raw_index is not None else position
                    slot = calls.setdefault(
                        index,
                        {"id": None, "type": "function",
                         "function": {"name": "", "arguments": ""}},
                    )
                    if part.get("type"):
                        slot["type"] = str(part["type"])
                    if part.get("id"):
                        slot["id"] = part["id"]
                    function = part.get("function") or {}
                    if function.get("name"):
                        slot["function"]["name"] = str(function["name"])
                    if function.get("arguments"):
                        slot["function"]["arguments"] += str(function["arguments"])

            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream("POST", url, json=payload) as response:
                        if response.status_code != 200:
                            detail = (await response.aread()).decode("utf-8", "replace")[:2000]
                            rejected = (
                                use_tools
                                and response.status_code in (400, 422)
                                and "tool" in detail.lower()
                            )
                            raise agent.ChatError(
                                f"HTTP {response.status_code}: {detail}", tools_rejected=rejected)
                        async for line in response.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if not raw:
                                continue
                            if raw == "[DONE]":
                                break
                            try:
                                chunk = json.loads(raw)
                            except ValueError:
                                continue
                            if chunk.get("timings") is not None:
                                timings = chunk["timings"]
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            choice = choices[0] or {}
                            await consume(choice.get("delta") or {})
                            message = choice.get("message")
                            if isinstance(message, dict):
                                # Some servers send the whole message in the final chunk instead of
                                # deltas; only take the fields that were not streamed already.
                                fallback: dict[str, Any] = {}
                                if not content and message.get("content"):
                                    fallback["content"] = message["content"]
                                if not reasoning and (
                                    message.get("reasoning_content") or message.get("reasoning")
                                ):
                                    fallback["reasoning_content"] = (
                                        message.get("reasoning_content") or message.get("reasoning"))
                                if not calls and message.get("tool_calls"):
                                    fallback["tool_calls"] = message["tool_calls"]
                                if fallback:
                                    await consume(fallback)
            except agent.ChatError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise agent.ChatError(f"请求失败：{exc}") from exc

            tool_calls: list[dict[str, Any]] = []
            for k in sorted(calls):
                slot = calls[k]
                if not (slot.get("function") or {}).get("name"):
                    continue
                # The serve requires `type: "function"` on every forwarded tool call, and the
                # assistant message must carry matching ids for the following tool results.
                slot["type"] = slot.get("type") or "function"
                slot["id"] = slot.get("id") or f"call_{len(tool_calls) + 1}"
                tool_calls.append(slot)
            message: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                message["reasoning_content"] = reasoning
            if tool_calls:
                message["tool_calls"] = tool_calls
            result: dict[str, Any] = {"choices": [{"message": message}]}
            if timings is not None:
                result["timings"] = timings
            return result

        context = agent.ToolContext(
            manager=manager,
            logbus=logbus,
            gpu=process.read_gpu,
            models_roots=store.settings.get("models_roots") or [],
        )
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        async def emit_event(event: dict[str, Any]) -> None:
            await queue.put(event)

        async def run_turn() -> None:
            async with chat_lock:
                try:
                    message = await agent.run_agent(
                        chat_history,
                        text,
                        chat=chat,
                        ctx=context,
                        images=saved_images,
                        include_images=bool(capabilities["vision"]),
                        use_tools=body.tools,
                        max_tokens=body.max_tokens,
                        temperature=body.temperature,
                        max_rounds=body.max_rounds,
                        on_event=emit_event,
                    )
                except agent.ChatError as exc:
                    await queue.put({"type": "error", "error": str(exc)})
                    return
                except ValueError as exc:
                    await queue.put({"type": "error", "error": str(exc)})
                    return
                except Exception as exc:  # noqa: BLE001
                    await queue.put({"type": "error", "error": f"内部错误：{exc}"})
                    return
                result = chat_history.public()
                await queue.put({
                    "type": "done", "messages": result["messages"], "message": message})

        task = asyncio.create_task(run_turn())

        async def relay() -> AsyncIterator[bytes]:
            try:
                while True:
                    event = await queue.get()
                    yield _sse(event)
                    if event.get("type") in ("done", "error"):
                        break
            finally:
                # Let the turn finish so the conversation is persisted even if the browser went away.
                if not task.done():
                    task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

        return StreamingResponse(relay(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------- 档案
    @app.get("/api/profiles")
    async def profiles() -> dict[str, Any]:
        entries = store.list_profiles()
        # 首次运行（还没有「上次使用」）时按显卡推荐一个已导入的预设；用户选过之后就不再干预。
        gpu = await asyncio.to_thread(process.read_gpu)
        memory = config.host_memory()
        suggested = config.suggest_preset(gpu, entries, memory)
        hardware = config.hardware_info(gpu, memory)
        # 上次「载入」过的档案优先；没有记录时退回按硬件推荐的预设，再退回内置导入时的默认项。
        last_used = store.settings.get("last_profile") or None
        auto = False
        if not last_used:
            # 显存/架构不满足时 suggest_preset 已跳过，套上去不会启动失败。
            if suggested:
                last_used = suggested
                auto = True
            else:
                last_used = store.last_profile
        return {
            "profiles": entries,
            "last": last_used,
            #: 这个默认选择是「按硬件推荐」的，界面应当顺手载入它。
            "auto": auto,
            "suggested": suggested,
            #: 本机算力架构（sm89 / sm120a / 其它）：界面据此收起不适用的内置预设。
            "arch": hardware.get("arch"),
            #: 显存 GiB：预设按 min_vram_gb 过滤。
            "vram_gb": hardware.get("vram_gb"),
            #: 物理内存 GiB（总量 / 当前可用）：host 专家与 RAM 表按 min_ram_gb 过滤。
            "ram_gb": hardware.get("ram_gb"),
            "ram_available_gb": hardware.get("ram_available_gb"),
            #: 本机架构是否有官方构建（只发布 sm89 与 sm120a）。
            "arch_supported": hardware.get("supported"),
            "hardware_note": hardware.get("note"),
            "gpu": {"name": gpu.get("name"), "total_mib": gpu.get("total_mib"),
                    "ok": gpu.get("ok")},
        }

    @app.get("/api/gpu")
    async def gpu_info() -> dict[str, Any]:
        return await asyncio.to_thread(process.read_gpu)

    @app.post("/api/profiles")
    async def save_profile(body: ProfileBody) -> dict[str, Any]:
        try:
            return store.save_profile(body.name, body.values)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"errors": [str(exc)]}) from exc

    @app.delete("/api/profiles")
    async def delete_profile(name: str = Query(...)) -> dict[str, Any]:
        if not store.delete_profile(name):
            raise HTTPException(status_code=404, detail={"errors": [f"档案不存在：{name}"]})
        return {"ok": True}

    @app.post("/api/profiles/presets")
    async def import_presets(overwrite: bool = Query(default=False)) -> dict[str, Any]:
        added = store.import_presets(overwrite=overwrite)
        removed = store.prune_builtin_profiles(
            {preset["name"] for preset in config.builtin_presets()}
        )
        return {"added": added, "removed": removed, "profiles": store.list_profiles()}

    @app.get("/api/profiles/bat")
    async def export_bat(name: str = Query(...)) -> PlainTextResponse:
        entry = store.get_profile(name)
        if entry is None:
            raise HTTPException(status_code=404, detail={"errors": [f"档案不存在：{name}"]})
        text = render_bat(name, entry["values"])
        return PlainTextResponse(text, media_type="text/plain; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{_safe_filename(name)}.bat"'})

    return app


# ------------------------------------------------------------------- 工具函数


def _sse(item: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(item, ensure_ascii=False).encode("utf-8") + b"\n\n"


#: 首页指标的滑动窗口：每次 /api/monitor 记录一次累计计数，用窗口内增量算速率，
#: 这样空闲时会自然回到 0，而不是一直显示启动以来的平均值。首页每 2 秒轮询一次，
#: 所以 2 秒窗口的读数基本就是最近一个轮询间隔的速率。
_MONITOR_WINDOW_SECONDS = 2.0
#: 2 秒窗口和 2 秒轮询正好在边界上：允许窗口比 2 秒长这么一点，保留上一次样本做基线。
_MONITOR_SPAN_SLACK_SECONDS = 1.0
_MONITOR_SAMPLES: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=16)


def _windowed_rates(
    prefill_tokens: float, decode_tokens: float, *, now: float | None = None
) -> tuple[float, float, float, float]:
    """返回 (prefill 增量, 窗口秒数, decode 增量, 窗口秒数)；没有可测的增量时返回 0。"""

    now = time.monotonic() if now is None else float(now)
    _MONITOR_SAMPLES.append((now, prefill_tokens, decode_tokens))
    # 丢掉窗口外的旧样本，但至少留两条：2 秒轮询与 2 秒窗口在边界上，上一次样本通常正好
    # 超出窗口，它正是最近一个轮询间隔的基线；只留当前样本的话会每两次才有一个读数。
    while len(_MONITOR_SAMPLES) > 2 and now - _MONITOR_SAMPLES[0][0] > _MONITOR_WINDOW_SECONDS:
        _MONITOR_SAMPLES.popleft()
    oldest = _MONITOR_SAMPLES[0]
    span = now - oldest[0]
    if span < 0.5 or span > _MONITOR_WINDOW_SECONDS + _MONITOR_SPAN_SLACK_SECONDS:
        # 样本不足、刚清空，或上一条样本太旧（页面刚打开、上一次采样在很久以前）：
        # 没有可测的增量，按 0 处理，不要退回累计值或算出一个跨了很久的平均。
        return 0.0, 1.0, 0.0, 1.0
    prefill_delta = max(0.0, prefill_tokens - oldest[1])
    decode_delta = max(0.0, decode_tokens - oldest[2])
    return prefill_delta, span, decode_delta, span


async def _serve_json(manager: ServeManager, path: str) -> JSONResponse:
    import httpx

    if manager.state not in ("ready", "starting", "external"):
        return JSONResponse({"ok": False, "error": "serve 未运行"})
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"http://{manager.host}:{manager.port}{path}")
        try:
            return JSONResponse(response.json())
        except ValueError:
            return JSONResponse({"ok": False, "error": f"非 JSON 响应（HTTP {response.status_code}）"})
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc)})


async def _serve_model(manager: ServeManager) -> dict[str, Any] | None:
    """The served model's `/v1/models` description, or None when it cannot be read."""

    import httpx

    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"http://{manager.host}:{manager.port}/v1/models")
        items = (response.json() or {}).get("data") or []
        if items and isinstance(items[0], dict):
            return items[0]
    except Exception:  # noqa: BLE001
        pass
    return None


def _declared_vision(model: dict[str, Any] | None) -> bool | None:
    """Read llama.cpp's `modalities.vision` or OpenRouter's `architecture` input list."""

    if not isinstance(model, dict):
        return None
    modalities = model.get("modalities")
    if isinstance(modalities, dict) and isinstance(modalities.get("vision"), bool):
        return bool(modalities["vision"])
    architecture = model.get("architecture")
    if isinstance(architecture, dict):
        inputs = architecture.get("input_modalities")
        if isinstance(inputs, list):
            return any(str(item).lower() in ("image", "image_url") for item in inputs)
    return None


async def _chat_capabilities(manager: ServeManager) -> dict[str, Any]:
    """Detect image input support from the running serve and its artifact."""

    limits = {
        "image_types": list(agent.IMAGE_MIME_SUFFIXES),
        "max_images": agent.MAX_IMAGES_PER_MESSAGE,
        "max_image_bytes": agent.MAX_IMAGE_BYTES,
        "max_total_bytes": agent.MAX_MESSAGE_IMAGE_BYTES,
    }
    if manager.state not in ("ready", "external"):
        return {
            "ok": False, "serve_ready": False, "vision": False, "model_id": "",
            "reason": "serve 未就绪，运行后自动检测图片输入能力", **limits,
        }
    model = await _serve_model(manager)
    if model is None:
        return {
            "ok": False, "serve_ready": True, "vision": False, "model_id": "default",
            "reason": "无法读取服务的模型信息，暂不开放图片上传", **limits,
        }
    model_id = str(model.get("id") or "default")
    declared = _declared_vision(model)
    snapshot = manager.snapshot()
    argv = snapshot.get("argv") or []
    # An external process keeps no launcher argv we can trust (a previous managed launch may
    # have left one behind), so its artifact is only inspected for launcher-managed instances.
    managed = snapshot.get("state") != "external" and len(argv) > 1
    artifact = str(argv[1]) if managed and not str(argv[1]).startswith("-") else ""
    artifact_info = None
    if artifact:
        try:
            artifact_info = await asyncio.to_thread(config.inspect_artifact, artifact)
        except Exception:  # noqa: BLE001 - capability detection must not fail the endpoint
            artifact_info = None
    has_vision_component = bool(
        artifact_info is not None and artifact_info.ok and "vision" in artifact_info.components
    )
    # The server's own declaration wins. Older builds may omit it; for a launcher-managed
    # process we can still infer from its argv and artifact.
    vision = declared if declared is not None else (
        managed and "--vision" in argv and has_vision_component
    )
    reason = ""
    if not vision:
        if artifact_info is not None and artifact_info.ok and not has_vision_component:
            reason = "当前模型不含 vision 组件，不能上传图片"
        elif artifact_info is not None and artifact_info.ok and has_vision_component:
            reason = "当前模型含 vision 组件，但 serve 启动时未启用 --vision"
        elif declared is False:
            reason = "当前 serve 未启用视觉输入（启动时需加 --vision）"
        else:
            reason = "当前服务未声明图片输入能力，暂不开放图片上传"
    return {
        "ok": True, "serve_ready": True, "vision": vision, "model_id": model_id,
        "reason": reason, **limits,
    }


def _safe_filename(name: str) -> str:
    cleaned = "".join(
        ch if (ch.isascii() and (ch.isalnum() or ch in "-_.")) else "_" for ch in name
    ).strip("_")
    return cleaned or "profile"


def _cmd_escape(value: str) -> str:
    """cmd.exe 批处理里 ``%`` 需要写成 ``%%``。"""

    return value.replace("%", "%%")


def render_bat(name: str, values: dict[str, Any]) -> str:
    """把档案渲染成与仓库 start-*.bat 同形的可执行脚本。"""

    argv = config.build_argv(values)
    engine = _cmd_escape(argv[0])
    artifact = _cmd_escape(argv[1]) if len(argv) > 1 else ""
    rest = [_cmd_escape(part) for part in argv[2:]]
    # 生成的 .bat 保持纯 ASCII（与仓库其他脚本一致），档案名里的非 ASCII 字符换成 ?。
    note = name.encode("ascii", "replace").decode("ascii")
    lines = [
        "@echo off",
        "setlocal",
        f"rem Generated by NInfer Launcher from profile: {note}",
        "rem Append extra ninfer-serve arguments after the script; they are forwarded via %*.",
        f'set "NINFER_SERVER={engine}"',
        "",
        'if not exist "%NINFER_SERVER%" (',
        "  echo Missing %NINFER_SERVER%",
        "  pause",
        "  exit /b 1",
        ")",
        "",
    ]
    head = f'"%NINFER_SERVER%" "{artifact}"'
    if not rest:
        lines.append(head + ' %*')
    else:
        lines.append(head + " ^")
        groups: list[list[str]] = []
        for token in rest:
            if token.startswith("--") or not groups:
                groups.append([token])
            else:
                groups[-1].append(token)
        for index, group in enumerate(groups):
            suffix = ' %*' if index == len(groups) - 1 else " ^"
            lines.append("  " + " ".join(group) + suffix)
    lines.append("pause")
    return "\r\n".join(lines) + "\r\n"


# --------------------------------------------------------------------- 入口


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NInfer Launcher（本地 WebUI 启动器）")
    parser.add_argument("--port", type=int, default=None, help=f"UI 端口（默认 {config.UI_PORT}）")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    parser.add_argument("--home", default=None, help="launcher 数据目录（默认 %%LOCALAPPDATA%%\\NInfer-Launcher）")
    parser.add_argument(
        "--engine",
        default=None,
        help="ninfer-serve.exe 的路径；写入设置后再启动（bootstrap 的引导流程用它交付选择）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    store = config.Store(Path(args.home) if args.home else None)
    if args.engine:
        store.update_settings({"engine_binary": str(Path(args.engine))})
    settings = store.settings
    port = args.port or int(settings.get("ui_port") or config.UI_PORT)

    # 单实例：端口已被占用说明已有 launcher 在跑，只打开浏览器。
    if port_in_use("127.0.0.1", port, timeout=0.5):
        url = f"http://127.0.0.1:{port}"
        print(f"launcher 已在 {url} 运行，直接打开界面。")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    if port != settings.get("ui_port"):
        store.update_settings({"ui_port": port})

    app = build_app(store, port)
    url = f"http://127.0.0.1:{port}"
    print(f"NInfer Launcher  {url}")
    print(f"  数据目录: {store.home}")
    print(f"  serve 引擎: {settings.get('engine_binary')}")

    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
