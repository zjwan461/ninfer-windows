"""模型下载：从 Hugging Face（或其镜像）拉取 `.ninfer` 产物到本地模型目录。

要点：

- 传输交给官方 ``huggingface_hub``（配合 ``hf_xet``）：分块多连接、断点续传、鉴权都由它负责，
  本模块不再自己拼 Range 请求；
- 只接受 ``owner/name`` 形式的仓库与裸文件名，拒绝路径穿越；
- 单进程内存作业表，最多两个并发；进度以字节计数 + EMA 速度暴露，前端轮询；
- 暂停 = 在进度回调里抛出中止异常，``hf_xet`` 会保留已下载的块，下次调用自动续传。
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm

MAX_CONCURRENT = 2

_REPO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

TERMINAL = ("done", "failed", "cancelled")

#: hf_xet 的高性能传输（多连接 + 分块并行）；用户在环境里显式关掉时不覆盖。
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")


class _Aborted(Exception):
    """暂停/取消：从 tqdm 回调里抛出，让 hf_xet 停下并保留已下载的块。"""

    def __init__(self, state: str) -> None:
        super().__init__(state)
        self.state = state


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
    error: str = ""
    proxy: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    speed_bps: float = 0.0
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    #: 暂停与取消分离：暂停让传输自己收尾，之后可原地续传。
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

    def to_json(self) -> dict[str, Any]:
        remaining = None
        if self.total and self.speed_bps > 0 and self.done < self.total:
            remaining = (self.total - self.done) / self.speed_bps
        return {
            "id": self.id,
            "repo": self.repo,
            "filename": self.filename,
            "dest": str(self.dest),
            "url": self.url,
            "state": self.state,
            "total": self.total,
            "done": self.done,
            "percent": (self.done / self.total * 100) if self.total else None,
            "speed_bps": self.speed_bps,
            "eta_s": remaining,
            "error": self.error,
            "proxy": self.proxy,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


@contextmanager
def _proxy_env(proxy: str) -> Iterator[None]:
    """把启动器里设置的代理临时交给 huggingface_hub（它只认环境变量）。

    作业的代理值来自同一份设置，所以并发作业拿到的值相同；仍按作业设置一次，行为最直观。
    """

    keys = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        if proxy:
            for key in keys:
                os.environ[key] = proxy
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _progress_bar(job: DownloadJob) -> type[tqdm]:
    """按作业生成 tqdm 子类：把字节数喂给作业，并在暂停/取消时抛异常收尾。"""

    class JobProgress(tqdm):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["disable"] = True  # 服务端不需要往控制台画进度条
            super().__init__(*args, **kwargs)
            if self.total:
                job.total = int(self.total)
            # 续传时 hub 会用 initial 告诉进度条已完成的字节；把它并进作业计数。
            job.done = max(job.done, int(getattr(self, "initial", 0) or 0))

        def update(self, n: int | float = 1) -> bool:
            if job.cancel.is_set():
                raise _Aborted("cancelled")
            if job.pause_requested.is_set():
                raise _Aborted("paused")
            # 不能用 tqdm 自己的计数：disable=True 时它的 update 直接返回，n 不会累加。
            job.done += int(n)
            job.sample()
            return True

    return JobProgress


class DownloadManager:
    def __init__(self) -> None:
        self._jobs: dict[str, DownloadJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._sem = asyncio.Semaphore(MAX_CONCURRENT)

    # -- 查询 --------------------------------------------------------------
    def snapshot(self) -> list[dict[str, Any]]:
        ordered = sorted(self._jobs.values(), key=lambda job: job.created_at)
        return [job.to_json() for job in ordered]

    def get(self, job_id: str) -> DownloadJob | None:
        return self._jobs.get(job_id)

    # -- 启动 --------------------------------------------------------------
    def start(
        self, repo: str, filename: str, dest_root: str, endpoint: str, proxy: str = ""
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
        )
        self._jobs[job.id] = job
        self._tasks[job.id] = asyncio.create_task(self._run(job))
        return job.to_json()

    async def _run(self, job: DownloadJob) -> None:
        async with self._sem:
            if job.cancel.is_set():
                job.state = "cancelled"
                job.finished_at = time.time()
                return
            if job.pause_requested.is_set():
                job.state = "paused"
                return
            job.state = "running"
            if job.started_at is None:
                job.started_at = time.time()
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

    async def _download(self, job: DownloadJob) -> bool:
        """返回是否完整下完；暂停/取消时返回 False（已下载的块保留，供续传）。"""

        bar = _progress_bar(job)
        try:
            with _proxy_env(job.proxy):
                path = await asyncio.to_thread(
                    hf_hub_download,
                    job.repo,
                    job.filename,
                    revision="main",
                    local_dir=str(job.dest.parent),
                    endpoint=job.endpoint,
                    tqdm_class=bar,
                )
        except _Aborted as aborted:
            job.state = aborted.state
            return False

        size = Path(path).stat().st_size if Path(path).is_file() else job.done
        job.total = job.done = int(size)
        return True

    # -- 控制 --------------------------------------------------------------
    def pause(self, job_id: str) -> bool:
        """请求暂停：传输在下个分块处收尾，已下载的块保留用于续传。"""

        job = self._jobs.get(job_id)
        if job is None or job.state not in ("running", "queued"):
            return False
        job.pause_requested.set()
        return True

    async def resume(self, job_id: str) -> bool:
        """继续（暂停/失败/取消后都可用）：hf_xet 会从已下载的块接着传。

        先等旧的传输任务退出，避免两个任务同时写同一批块。
        """

        job = self._jobs.get(job_id)
        if job is None or job.state not in ("paused", "failed", "cancelled"):
            return False

        previous = self._tasks.get(job_id)
        if previous is not None and not previous.done():
            try:
                await asyncio.wait_for(asyncio.shield(previous), timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
            except Exception:  # noqa: BLE001 - 旧任务的失败不影响续传
                pass

        job.pause_requested.clear()
        job.cancel.clear()
        job.error = ""
        job.finished_at = None
        job.state = "queued"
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
        return True

    def clear(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.state not in TERMINAL:
            return False
        del self._jobs[job_id]
        self._tasks.pop(job_id, None)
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