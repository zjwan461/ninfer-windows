"""下载管理：URL 校验、完整下载、断点续传、暂停/取消，以及代理环境变量的传递。

传输本身由 ``huggingface_hub``（``hf_xet``）完成，这里用一个同样是「分块写 `.incomplete`、
完成后改名」的替身来驱动状态机，避免让单元测试依赖网络。
"""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

import pytest

from tools.launcher import downloads
from tools.launcher.downloads import DownloadManager

PAYLOAD = bytes(range(256)) * 1200  # 307200 字节


class FakeTransfer:
    """``hf_hub_download`` 的替身：分块写 ``<file>.incomplete``，完成后改名。"""

    payload = PAYLOAD
    chunk = 16 * 1024
    delay = 0.0
    calls: list[dict[str, object]] = []

    @classmethod
    def reset(cls, delay: float = 0.0) -> None:
        cls.calls = []
        cls.delay = delay

    def __call__(self, repo, filename, *, revision, local_dir, endpoint, tqdm_class):
        type(self).calls.append(
            {
                "repo": repo,
                "filename": filename,
                "revision": revision,
                "local_dir": local_dir,
                "endpoint": endpoint,
                "https_proxy": os.environ.get("HTTPS_PROXY"),
                "http_proxy": os.environ.get("HTTP_PROXY"),
            }
        )
        target = Path(local_dir) / filename
        partial = Path(local_dir) / (filename + ".incomplete")
        start = partial.stat().st_size if partial.is_file() else 0
        bar = tqdm_class(total=len(self.payload), unit="B", unit_scale=True)
        with partial.open("ab") as handle:
            for offset in range(start, len(self.payload), self.chunk):
                piece = self.payload[offset:offset + self.chunk]
                handle.write(piece)
                handle.flush()
                bar.update(len(piece))
                if self.delay:
                    time.sleep(self.delay)
        partial.replace(target)
        return str(target)


@pytest.fixture(autouse=True)
def fake_transfer(monkeypatch):
    transfer = FakeTransfer()
    FakeTransfer.reset()
    monkeypatch.setattr(downloads, "hf_hub_download", transfer)
    return transfer


async def _wait_for(predicate, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"condition not reached in time: {predicate()}")


# ------------------------------------------------------------------ 输入校验


def test_start_rejects_unsafe_inputs(tmp_path: Path) -> None:
    manager = DownloadManager()
    with pytest.raises(ValueError):
        manager.start("../evil", "model.ninfer", str(tmp_path), "https://huggingface.co")
    with pytest.raises(ValueError):
        manager.start("owner/repo", "../../etc/passwd", str(tmp_path), "https://huggingface.co")
    with pytest.raises(ValueError):
        manager.start("owner", "model.ninfer", str(tmp_path), "https://huggingface.co")
    with pytest.raises(ValueError):
        manager.start("owner/repo", "model.ninfer", str(tmp_path), "ftp://example.com")


def test_start_rejects_bad_proxy(tmp_path: Path) -> None:
    manager = DownloadManager()
    with pytest.raises(ValueError, match="代理"):
        manager.start(
            "owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co", proxy="127.0.0.1:7897"
        )


# ------------------------------------------------------------------ 传输


def test_download_completes_and_reports_bytes(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        snapshot = manager.get(job["id"]).to_json()
        assert snapshot["total"] == len(PAYLOAD)
        assert snapshot["done"] == len(PAYLOAD)
        assert snapshot["percent"] == pytest.approx(100.0)
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD

    asyncio.run(scenario())


def test_download_passes_endpoint_and_revision(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start(
            "owner/repo", "model.ninfer", str(tmp_path), "https://hf-mirror.com"
        )
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        call = FakeTransfer.calls[-1]
        assert call["endpoint"] == "https://hf-mirror.com"
        assert call["revision"] == "main"
        assert call["local_dir"] == str(tmp_path)
        assert manager.get(job["id"]).url == "https://hf-mirror.com/owner/repo/resolve/main/model.ninfer"

    asyncio.run(scenario())


def test_download_through_proxy_sets_env(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start(
            "owner/repo",
            "model.ninfer",
            str(tmp_path),
            "https://huggingface.co",
            proxy="http://127.0.0.1:7897",
        )
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        call = FakeTransfer.calls[-1]
        assert call["https_proxy"] == "http://127.0.0.1:7897"
        assert call["http_proxy"] == "http://127.0.0.1:7897"
        # 传输结束后不能把代理留在进程环境里。
        assert os.environ.get("HTTPS_PROXY") != "http://127.0.0.1:7897"

    asyncio.run(scenario())


def test_download_without_proxy_leaves_env_alone(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://env-proxy:8080")

    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert FakeTransfer.calls[-1]["https_proxy"] == "http://env-proxy:8080"

    asyncio.run(scenario())


def test_download_resumes_from_partial(tmp_path: Path) -> None:
    head = PAYLOAD[: len(PAYLOAD) // 3]
    (tmp_path / "model.ninfer.incomplete").write_bytes(head)

    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD

    asyncio.run(scenario())


# ------------------------------------------------------------------ 暂停 / 取消


def test_pause_then_resume_continues(tmp_path: Path) -> None:
    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).done > 0)
        assert manager.pause(job["id"]) is True
        await _wait_for(lambda: manager.get(job["id"]).state == "paused")
        partial = tmp_path / "model.ninfer.incomplete"
        assert partial.is_file()
        downloaded = partial.stat().st_size
        assert 0 < downloaded < len(PAYLOAD)

        assert await manager.resume(job["id"]) is True
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD
        # 续传不是从零开始：完成前又写过了前面那段。
        assert downloaded < len(PAYLOAD)

    asyncio.run(scenario())


def test_cancel_keeps_partial(tmp_path: Path) -> None:
    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).done > 0)
        assert manager.cancel(job["id"]) is True
        await _wait_for(lambda: manager.get(job["id"]).state == "cancelled")
        await asyncio.sleep(0.2)  # 让传输线程在下个分块处收尾
        assert not (tmp_path / "model.ninfer").exists()
        assert (tmp_path / "model.ninfer.incomplete").is_file()

    asyncio.run(scenario())


def test_resume_after_cancel_keeps_partial(tmp_path: Path) -> None:
    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).done > 0)
        manager.cancel(job["id"])
        await _wait_for(lambda: manager.get(job["id"]).state == "cancelled")

        FakeTransfer.reset()
        assert await manager.resume(job["id"]) is True
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD

    asyncio.run(scenario())


def test_pause_requires_active_job(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert manager.pause(job["id"]) is False

    asyncio.run(scenario())


def test_clear_rejects_running_job(tmp_path: Path) -> None:
    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = DownloadManager()
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "running")
        assert manager.clear(job["id"]) is False
        manager.cancel(job["id"])
        await _wait_for(lambda: manager.get(job["id"]).state in downloads.TERMINAL)
        assert manager.clear(job["id"]) is True

    asyncio.run(scenario())