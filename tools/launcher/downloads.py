"""模型下载：从 Hugging Face（或其镜像）拉取 `.ninfer` 产物到本地模型目录。

要点：

- 传输由 ``tools/launcher/transfer.py`` 自己走 HTTP ``Range``：8 路连接并行下载固定大小的
  分段文件 ``<file>.part-<i>``，暂停/续传按每段当前大小接着传；官方 ``huggingface_hub`` /
  ``hf_xet`` 不保留可续传的临时文件（每次尝试用随机名，失败即删），所以不能再依赖它；
- 传输跑在**子进程**里：暂停/取消直接结束进程，已经落盘的字节留在各个 ``.part-*`` 里；
- 只接受 ``owner/name`` 形式的仓库与裸文件名，拒绝路径穿越；
- 单进程内存作业表，最多两个并发；进度以字节计数 + EMA 速度暴露，前端轮询。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MAX_CONCURRENT = 2
#: 每个文件默认的并行 HTTP Range 连接数；与 transfer.py 的 CONNECTIONS 缺省值一致。
DEFAULT_CONNECTIONS = 8
MIN_CONNECTIONS = 1
MAX_CONNECTIONS = 32

_REPO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

TERMINAL = ("done", "failed", "cancelled")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PROXY_KEYS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")

#: 进度回调：(已下载字节, 总字节或 None)。
ProgressSink = Callable[[int, "int | None"], None]
#: 是否应当立刻停下（暂停或取消）。
StopCheck = Callable[[], bool]


def _progress_claims_complete_without_file(job: "DownloadJob") -> bool:
    """进度声称已经下满，但目标文件并不存在。

    旧版本会把「已下载」累加成 100%，却没有真正落地；这种记录不能当断点用。
    """

    return bool(job.total) and job.done >= job.total and not job.dest.is_file()


def partial_path(job: "DownloadJob") -> Path:
    """旧版单文件下载器的临时文件；续传时会拆成分段文件。"""

    return job.dest.with_name(job.dest.name + ".part")


def partial_paths(job: "DownloadJob") -> list[Path]:
    """续传时可能存在的全部临时文件：分段文件与旧版单文件 ``.part``。"""

    dest = job.dest
    return sorted(dest.parent.glob(dest.name + ".part-*")) + [partial_path(job)]


def artifact_parts(entry: Path) -> list[tuple[str, int]]:
    """拆分产物（入口 + 续卷）的续卷名与应有字节数；单文件产物返回空表。"""

    try:
        from tools.artifact.reader import Artifact  # 延迟导入：单文件产物用不到
    except Exception:  # noqa: BLE001 - 读取器缺失时按单文件处理
        return []
    try:
        with Artifact(str(entry)) as artifact:
            return [
                (str(file.path), 4096 + int(file.payload_bytes))
                for file in artifact.directory.files[1:]
            ]
    except Exception:  # noqa: BLE001 - 不是完整入口时按单文件处理，由传输和大小校验兜底
        return []


def remote_artifact_layout(
    url: str, proxy: str = ""
) -> tuple[int, list[tuple[str, int]]] | None:
    """下载开始前用 Range 读入口的 header 与目录，得到 (入口字节, [(续卷名, 字节)])。

    续卷清单只写在入口的目录里；先读这几 MB 就能让进度条从第一秒起按「入口 + 续卷」
    计总大小。读不到（网络、非 v3 产物、单文件）返回 None，下载退回入口下完再读目录。
    """

    try:
        import httpx
        from tools.artifact.framing import HEADER, MAGIC, PAYLOAD_ALIGNMENT
        from tools.artifact.schema import decode_directory
    except Exception:  # noqa: BLE001 - 读取器缺失时按单文件处理
        return None

    entry_name = url.rsplit("/", 1)[-1]

    def read(client: Any, start: int, length: int) -> tuple[bytes, int]:
        if length <= 0 or length > 512 * 1024 * 1024:
            raise ValueError("unreasonable artifact header length")
        with client.stream(
            "GET", url, headers={"Range": f"bytes={start}-{start + length - 1}"}
        ) as response:
            if response.status_code != 206:
                raise ValueError(f"range request returned {response.status_code}")
            content_range = response.headers.get("Content-Range", "")
            total_text = content_range.rsplit("/", 1)[-1] if "/" in content_range else ""
            total = int(total_text) if total_text.isdigit() else -1
            data = b"".join(response.iter_bytes())
        if len(data) != length or total <= 0:
            raise ValueError("short range response")
        return data, total

    try:
        timeout = httpx.Timeout(90.0, connect=20.0)
        with httpx.Client(follow_redirects=True, timeout=timeout, proxy=proxy or None) as client:
            raw_header, entry_total = read(client, 0, HEADER.size)
            magic, json_bytes, _artifact_id = HEADER.unpack(raw_header)
            if magic != MAGIC:
                return None
            raw_json, _ = read(client, HEADER.size, json_bytes)
            directory = decode_directory(raw_json, entry_name=entry_name)
            parts = [
                (str(file.path), PAYLOAD_ALIGNMENT + int(file.payload_bytes))
                for file in directory.files[1:]
            ]
            return entry_total, parts
    except Exception:  # noqa: BLE001 - 探测失败不挡下载
        return None


class TransferError(RuntimeError):
    """子进程传输失败（网络错误、鉴权失败、磁盘写满都走这里）。"""


@dataclass
class DownloadJob:
    id: str
    repo: str
    filename: str
    dest: Path
    url: str
    endpoint: str = ""
    state: str = "queued"
    total: int | None = None
    done: int = 0
    #: 拆分产物的续卷文件名（入口目录 files[1:]），进度界面据此显示「入口 + N 个续卷」。
    parts: list[str] = field(default_factory=list)
    #: 这个任务每个文件同时使用的 HTTP Range 连接数（开始下载时定下，暂停/继续沿用）。
    connections: int = DEFAULT_CONNECTIONS
    error: str = ""
    proxy: str = ""
    #: Download-action and dependency metadata used by the UI to group a model bundle. Jobs
    #: created before these fields existed keep empty values and remain standalone.
    bundle: str = ""
    role: str = ""
    table_key: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    speed_bps: float = 0.0
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    #: 暂停与取消分离：暂停让传输停下并保留已下载的块，之后可原地续传。
    pause_requested: asyncio.Event = field(default_factory=asyncio.Event)
    _last_ts: float = 0.0
    _last_done: int = 0

    def sample(self) -> None:
        """EMA 速度：避免瞬时抖动让 UI 跳。"""

        now = time.time()
        if self._last_ts and now > self._last_ts:
            instant = (self.done - self._last_done) / (now - self._last_ts)
            self.speed_bps = instant if self.speed_bps <= 0 else self.speed_bps * 0.7 + instant * 0.3
        self._last_ts = now
        self._last_done = self.done

    def report(self, done: int, total: int | None = None) -> None:
        """记录一次来自传输子进程的进度，以文件大小为硬上限。

        每一轮传输开始时 ``done`` 会被清零，子进程按各分段文件的总大小重新上报，
        所以这里取 max 只是防止单轮内的抖动，不会把上一轮的旧进度带进来。
        """

        if total:
            self.total = int(total)
        value = max(self.done, int(done))
        if self.total:
            value = min(value, self.total)
        self.done = value
        self.sample()

    def to_json(self) -> dict[str, Any]:
        remaining = None
        if self.total and self.speed_bps > 0 and self.done < self.total:
            remaining = (self.total - self.done) / self.speed_bps
        percent = None
        if self.total:
            percent = min(100.0, self.done / self.total * 100)
        return {
            "id": self.id,
            "repo": self.repo,
            "filename": self.filename,
            "dest": str(self.dest),
            "url": self.url,
            "state": self.state,
            "total": self.total,
            "done": self.done,
            "parts": list(self.parts),
            "connections": self.connections,
            "percent": percent,
            "speed_bps": self.speed_bps,
            "eta_s": remaining,
            "error": self.error,
            "proxy": self.proxy,
            "bundle": self.bundle,
            "role": self.role,
            "table_key": self.table_key,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    #: 跨重启持久化的字段。刻意不含 speed_bps / 事件对象这些瞬时状态。
    _RECORD_FIELDS = (
        "id", "repo", "filename", "dest", "url", "endpoint", "state", "total", "done",
        "parts", "connections", "error", "proxy", "bundle", "role", "table_key",
        "created_at", "started_at", "finished_at",
    )

    def record(self) -> dict[str, Any]:
        """写进 downloads.json 的最小状态：重启后能还原任务、继续续传。"""

        payload: dict[str, Any] = {key: getattr(self, key) for key in self._RECORD_FIELDS}
        payload["dest"] = str(self.dest)
        return payload

    @classmethod
    def from_record(cls, data: dict[str, Any]) -> "DownloadJob":
        job = cls(
            id=str(data["id"]),
            repo=str(data["repo"]),
            filename=str(data["filename"]),
            dest=Path(str(data["dest"])),
            url=str(data.get("url") or ""),
            endpoint=str(data.get("endpoint") or ""),
        )
        job.state = str(data.get("state") or "paused")
        job.total = data.get("total") if isinstance(data.get("total"), int) else None
        job.done = int(data.get("done") or 0)
        job.parts = [str(name) for name in data.get("parts") or [] if isinstance(name, str)]
        try:
            job.connections = int(data.get("connections") or DEFAULT_CONNECTIONS)
        except (TypeError, ValueError):
            job.connections = DEFAULT_CONNECTIONS
        job.error = str(data.get("error") or "")
        job.bundle = str(data.get("bundle") or "")
        job.role = str(data.get("role") or "")
        job.table_key = str(data.get("table_key") or "")
        job.proxy = str(data.get("proxy") or "")
        job.created_at = float(data.get("created_at") or time.time())
        job.started_at = data.get("started_at")
        job.finished_at = data.get("finished_at")
        return job


class SubprocessTransfer:
    """在子进程里跑一次可续传的 HTTP 下载，进度从 JSON 文件读回来。

    暂停/取消＝结束子进程；已经写进 ``<file>.part-*`` 的字节就是下一次的起点。
    """

    #: 轮询进度文件的间隔；太密没必要，太疏会让暂停看着迟钝。
    POLL_SECONDS = 0.2

    def probe_parts(self, url: str, proxy: str = "") -> tuple[int, list[tuple[str, int]]] | None:
        """开始下载前探测拆分产物的入口大小与续卷清单（见 ``remote_artifact_layout``）。"""

        return remote_artifact_layout(url, proxy)

    async def run(self, job: DownloadJob, on_progress: ProgressSink, should_stop: StopCheck) -> str:
        """返回 ``"done"`` 或 ``"stopped"``。"""

        progress_path = Path(tempfile.gettempdir()) / f"ninfer-dl-{job.id}.json"
        out_path = progress_path.with_suffix(".out")
        err_path = progress_path.with_suffix(".err")
        for stale in (progress_path, out_path, err_path):
            stale.unlink(missing_ok=True)

        url = job.url or f"{job.endpoint.rstrip('/')}/{job.repo}/resolve/main/{job.filename}"
        # Run the script by path rather than ``-m tools.launcher.transfer``: the launcher's private
        # runtime is an embeddable CPython whose ``._pth`` isolates sys.path, so it cannot import the
        # ``tools`` package even with the repository as cwd (the download page failed with
        # "No module named 'tools'"). transfer.py imports nothing from the package.
        command = [
            sys.executable,
            str(Path(__file__).resolve().with_name("transfer.py")),
            "--url", url,
            "--dest", str(job.dest),
            "--progress", str(progress_path),
            "--connections", str(job.connections or DEFAULT_CONNECTIONS),
        ]
        if job.proxy:
            command += ["--proxy", job.proxy]

        env = os.environ.copy()
        if job.proxy:
            for key in _PROXY_KEYS:
                env[key] = job.proxy

        with out_path.open("wb") as out, err_path.open("wb") as err:
            process = subprocess.Popen(
                command, cwd=str(_REPO_ROOT), env=env, stdout=out, stderr=err,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

        try:
            while True:
                if should_stop():
                    await asyncio.to_thread(self._terminate, process)
                    return "stopped"
                self._read_progress(progress_path, on_progress)
                code = process.poll()
                if code is not None:
                    if code != 0:
                        raise TransferError(self._tail(err_path) or f"传输进程退出码 {code}")
                    self._read_progress(progress_path, on_progress)
                    return "done"
                await asyncio.sleep(self.POLL_SECONDS)
        finally:
            if process.poll() is None:  # 被取消的作业也要收尾，别留孤儿进程
                await asyncio.to_thread(self._terminate, process)
            self._read_progress(progress_path, on_progress)
            self._cleanup(progress_path, out_path, err_path)

    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        try:
            process.terminate()
        except OSError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)

    @staticmethod
    def _cleanup(*paths: Path) -> None:
        """删掉进度与日志文件；Windows 上子进程刚退出时句柄可能还没释放，重试几次。"""

        for path in paths:
            for _ in range(10):
                try:
                    path.unlink()
                except FileNotFoundError:
                    break
                except OSError:
                    time.sleep(0.05)
                else:
                    break

    @staticmethod
    def _read_progress(path: Path, on_progress: ProgressSink) -> None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        done = payload.get("done")
        total = payload.get("total")
        if isinstance(done, int):
            on_progress(done, total if isinstance(total, int) else None)

    @staticmethod
    def _tail(path: Path, limit: int = 400) -> str:
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""
        return text[-limit:] if text else ""


class DownloadManager:
    """作业表 + 一个 JSON 状态文件。

    传输本身靠分段文件续传；作业表原来只活在内存里：关掉启动器再打开，上一次的任务连同
    「已下载多少」一起消失，用户只能自己记住重新点一次下载。这里把作业记录写到
    ``downloads.json``，重启后按原样恢复；上次正在跑的任务不可能还活着，恢复成「已暂停」，
    点「继续」就从各分段接着传。
    """

    #: 保存状态的最小间隔：进度回调每 0.2s 一次，没必要每次都落盘。
    SAVE_INTERVAL_SECONDS = 2.0

    def __init__(self, transfer: Any | None = None, state_path: Path | None = None) -> None:
        self._jobs: dict[str, DownloadJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._sem = asyncio.Semaphore(MAX_CONCURRENT)
        self._transfer = transfer or SubprocessTransfer()
        self._state_path = Path(state_path) if state_path else None
        self._last_save = 0.0
        self._load()

    # -- 持久化 ------------------------------------------------------------
    def _load(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for record in payload.get("jobs") or []:
            if not isinstance(record, dict):
                continue
            try:
                job = DownloadJob.from_record(record)
            except (KeyError, TypeError, ValueError):
                continue  # 单条坏记录不该让整张表都读不出来
            self._reconcile(job)
            self._jobs[job.id] = job

    @staticmethod
    def _reconcile(job: DownloadJob) -> None:
        """把记录对齐到磁盘上的真实情况。"""

        try:
            size = job.dest.stat().st_size if job.dest.is_file() else None
        except OSError:
            size = None
        parts = artifact_parts(job.dest) if size is not None else []
        if size is not None and parts:
            # 拆分产物：入口在不算完，续卷齐全才算下完；入口大小永远小于总大小，
            # 不能套下面「大小 == 总大小」的完成判断。
            total = size + sum(part_size for _, part_size in parts)
            base = size
            complete = True
            for name, part_size in parts:
                try:
                    actual = (job.dest.parent / name).stat().st_size
                except OSError:
                    complete = False
                    continue
                if actual != part_size:
                    complete = False
                    continue
                base += part_size
            job.total = total
            job.done = min(base, total)
            job.parts = [name for name, _ in parts]
            if complete:
                job.done = total
                job.state = "done"
                job.error = ""
                if job.finished_at is None:
                    job.finished_at = time.time()
                return
            if job.state in ("running", "queued", "done"):
                job.state = "paused"
                job.finished_at = None
                job.error = ""
            return
        if size is not None and (job.total is None or size == job.total):
            # 上次其实下完了，只是没来得及标记。
            job.total = job.done = size
            job.state = "done"
            if job.finished_at is None:
                job.finished_at = time.time()
            return
        if _progress_claims_complete_without_file(job):
            # 没有目标文件支撑的 100% 是坏记录，续传从 0 重新上报。
            job.done = 0
        if not job.dest.is_file():
            # 分段文件（或旧版 .part）的总大小就是已经落盘的字节数，
            # 比记录里的 done 更可信。
            on_disk = 0
            for partial in partial_paths(job):
                try:
                    on_disk += partial.stat().st_size
                except OSError:
                    continue
            if on_disk:
                job.done = min(on_disk, job.total) if job.total else on_disk
        if job.state in ("running", "queued"):
            job.state = "paused"
            job.error = ""

    def _save(self) -> None:
        if self._state_path is None:
            return
        payload = {"jobs": [job.record() for job in self._jobs.values()]}
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._state_path)
            self._last_save = time.time()
        except OSError:
            pass  # 任务记录只是便利功能，写不进去不该打断下载

    def _save_throttled(self) -> None:
        if time.time() - self._last_save >= self.SAVE_INTERVAL_SECONDS:
            self._save()

    # -- 查询 --------------------------------------------------------------
    def snapshot(self) -> list[dict[str, Any]]:
        ordered = sorted(self._jobs.values(), key=lambda job: job.created_at)
        return [job.to_json() for job in ordered]

    def get(self, job_id: str) -> DownloadJob | None:
        return self._jobs.get(job_id)

    # -- 启动 --------------------------------------------------------------
    def start(
        self,
        repo: str,
        filename: str,
        dest_root: str,
        endpoint: str,
        proxy: str = "",
        connections: int | None = None,
        bundle: str = "",
        role: str = "",
        table_key: str = "",
    ) -> dict[str, Any]:
        repo = (repo or "").strip().strip("/")
        filename = (filename or "").strip().strip("/")
        proxy = (proxy or "").strip()
        if not _REPO_PATTERN.match(repo):
            raise ValueError("仓库要写成 owner/name，例如 zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer")
        if not _NAME_PATTERN.match(filename):
            raise ValueError("文件名只能是裸文件名（不能带路径分隔符或 ..）")
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("镜像地址必须以 http:// 或 https:// 开头")
        if proxy and not proxy.startswith(("http://", "https://")):
            raise ValueError("代理地址必须以 http:// 或 https:// 开头，例如 http://127.0.0.1:7897")
        if connections is None:
            connections = DEFAULT_CONNECTIONS
        try:
            connections = int(connections)
        except (TypeError, ValueError) as exc:
            raise ValueError("下载线程数必须是整数") from exc
        if not MIN_CONNECTIONS <= connections <= MAX_CONNECTIONS:
            raise ValueError(
                f"下载线程数要在 {MIN_CONNECTIONS}–{MAX_CONNECTIONS} 之间，收到 {connections}"
            )

        root = Path(dest_root).expanduser()
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError(f"无法创建保存目录：{exc}") from exc

        endpoint = endpoint.rstrip("/")
        job = DownloadJob(
            id=uuid.uuid4().hex[:12],
            repo=repo,
            filename=filename,
            dest=root / filename,
            url=f"{endpoint}/{repo}/resolve/main/{filename}",
            endpoint=endpoint,
            proxy=proxy,
            connections=connections,
            bundle=(bundle or "").strip()[:64],
            role=(role or "").strip() if (role or "").strip() in ("model", "dependency") else "",
            table_key=(table_key or "").strip()[:256],
        )
        self._jobs[job.id] = job
        self._save()
        self._tasks[job.id] = asyncio.create_task(self._run(job))
        return job.to_json()

    async def _run(self, job: DownloadJob) -> None:
        async with self._sem:
            if job.cancel.is_set():
                job.state = "cancelled"
                job.finished_at = time.time()
                self._save()
                return
            if job.pause_requested.is_set():
                job.state = "paused"
                self._save()
                return
            job.state = "running"
            if job.started_at is None:
                job.started_at = time.time()
            self._save()
            try:
                finished = await self._download(job)
                if finished:
                    job.state = "done"
            except asyncio.CancelledError:
                if job.state != "paused":
                    job.state = "cancelled"
                raise
            except Exception as exc:  # noqa: BLE001 - 网络/磁盘错误都要显示给用户
                job.state = "failed"
                job.error = str(exc) or exc.__class__.__name__
            finally:
                if job.state in TERMINAL:
                    job.finished_at = time.time()
                self._save()

    async def _download(self, job: DownloadJob) -> bool:
        """返回是否完整下完；暂停/取消时返回 False（分段文件保留，供续传）。

        拆分产物（入口 + 续卷 ``.part-NNNN``）把续卷也算作下载的一部分。开始前先用两次
        HTTP Range 读入口的目录，拿到续卷清单，总大小从第一秒起就是「入口 + 全部续卷」；
        入口下完后再按本地目录核对并继续下续卷。探测失败时退回「入口下完再读目录」。
        """

        def on_progress(done: int, total: int | None) -> None:
            job.report(done, total)
            self._save_throttled()

        def should_stop() -> bool:
            return job.pause_requested.is_set() or job.cancel.is_set()

        async def fetch(
            name: str, dest: Path, identity: str, base: int, overall: int | None = None
        ) -> str:
            child = DownloadJob(
                id=identity,
                repo=job.repo,
                filename=name,
                dest=dest,
                url=f"{job.endpoint}/{job.repo}/resolve/main/{name}" if job.endpoint else "",
                endpoint=job.endpoint,
                proxy=job.proxy,
                connections=job.connections,
            )
            return await self._transfer.run(
                child,
                lambda done, total: on_progress(
                    base + done,
                    overall if overall is not None
                    else (None if total is None else base + total),
                ),
                should_stop,
            )

        # 新一轮的进度以磁盘上的分段文件为准，先把上一轮的读数清掉。
        job.done = 0
        remote_parts: list[tuple[str, int]] = []
        overall: int | None = None
        probe = getattr(self._transfer, "probe_parts", None)
        if callable(probe):
            try:
                layout = await asyncio.to_thread(probe, job.url, job.proxy)
            except Exception:  # noqa: BLE001 - 探测只用来提前算总大小
                layout = None
            if layout is not None:
                entry_bytes, remote_parts = layout
                if entry_bytes:
                    overall = entry_bytes + sum(size for _, size in remote_parts)
                    job.total = overall
                    job.parts = [name for name, _ in remote_parts]
        outcome = await fetch(job.filename, job.dest, job.id, 0, overall)
        if outcome == "stopped":
            job.state = "paused" if job.pause_requested.is_set() else "cancelled"
            return False
        if not job.dest.is_file():
            # 传输进程返回成功，但文件没落到目标位置——不能把这种任务标成已完成。
            raise TransferError("传输结束但目标文件不存在，请重新下载")
        size = job.dest.stat().st_size
        parts = artifact_parts(job.dest) or remote_parts
        if not parts:
            if job.total and size != job.total:
                raise TransferError(f"传输结束但文件大小不符（{size} / {job.total} 字节）")
            job.total = job.done = size
            return True
        # 拆分产物：入口 + 全部续卷。入口下完才读得到目录里的续卷清单（探测成功时已经知道）。
        total = size + sum(part_size for _, part_size in parts)
        base = size
        job.total = total
        job.parts = [name for name, _ in parts]
        for index, (name, part_size) in enumerate(parts, start=1):
            dest = job.dest.parent / name
            if dest.is_file() and dest.stat().st_size == part_size:
                base += part_size
                job.report(base, total)
                continue
            outcome = await fetch(name, dest, f"{job.id}-p{index}", base, total)
            if outcome == "stopped":
                job.state = "paused" if job.pause_requested.is_set() else "cancelled"
                return False
            if not dest.is_file():
                raise TransferError(f"传输结束但续卷 {name} 不存在，请重新下载")
            base += part_size
        job.total = job.done = base
        return True

    # -- 控制 --------------------------------------------------------------
    def pause(self, job_id: str) -> bool:
        """请求暂停：结束传输子进程，已下载的块保留用于续传。"""

        job = self._jobs.get(job_id)
        if job is None or job.state not in ("running", "queued"):
            return False
        job.pause_requested.set()
        return True

    async def resume(self, job_id: str) -> bool:
        """继续（暂停/失败/取消后都可用）：子进程从各分段文件的当前大小接着传。"""

        job = self._jobs.get(job_id)
        if job is None or job.state not in ("paused", "failed", "cancelled"):
            return False

        previous = self._tasks.get(job_id)
        if previous is not None and not previous.done():
            try:
                await asyncio.wait_for(asyncio.shield(previous), timeout=15.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
            except Exception:  # noqa: BLE001 - 旧任务的失败不影响续传
                pass

        job.pause_requested.clear()
        job.cancel.clear()
        job.error = ""
        job.finished_at = None
        # 真实进度由分段文件决定；先清零，避免旧读数在界面里多停一拍。
        job.done = 0
        job.state = "queued"
        self._save()
        self._tasks[job_id] = asyncio.create_task(self._run(job))
        return True

    def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.state in TERMINAL:
            return False
        job.cancel.set()
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        else:  # 暂停中的任务没有活跃 task，直接落终态
            job.state = "cancelled"
            job.finished_at = time.time()
            self._save()
        return True

    def clear(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.state not in TERMINAL:
            return False
        del self._jobs[job_id]
        self._tasks.pop(job_id, None)
        # 清除记录就不再保留半截文件，否则 10 GB 量级的分段文件会永远留在模型目录里。
        # 拆分产物已经下好的续卷属于 artifact 本身，不能当临时文件删掉。
        continuation = (
            {job.dest.parent / name for name, _ in artifact_parts(job.dest)}
            if job.dest.is_file()
            else set()
        )
        for partial in partial_paths(job):
            if partial in continuation:
                continue
            try:
                partial.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            job.dest.with_name(job.dest.name + ".part.json").unlink(missing_ok=True)
        except OSError:
            pass
        self._save()
        return True

    async def shutdown(self) -> None:
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        for task in list(self._tasks.values()):
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._tasks.clear()
        self._save()
