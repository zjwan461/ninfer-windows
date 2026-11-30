"""下载管理：URL 校验、完整下载、断点续传、暂停/取消，以及代理的传递。

真正的传输跑在子进程里（`tools/launcher/transfer.py`，由 `huggingface_hub` + `hf_xet` 执行），
单元测试用一个同样「分块写 `.incomplete`、完成后改名、检查停止信号」的替身驱动状态机。
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from tools.launcher import downloads
from tools.launcher.downloads import DownloadManager

PAYLOAD = bytes(range(256)) * 1200  # 307200 字节


class FakeTransfer:
    """`SubprocessTransfer` 的替身：分块写 `<file>.incomplete`，完成后改名。"""

    payload = PAYLOAD
    chunk = 16 * 1024
    delay = 0.0
    seen: list[dict[str, str]] = []

    @classmethod
    def reset(cls, delay: float = 0.0) -> None:
        cls.seen = []
        cls.delay = delay

    async def run(self, job, on_progress, should_stop) -> str:
        type(self).seen.append(
            {"repo": job.repo, "filename": job.filename, "endpoint": job.endpoint, "proxy": job.proxy}
        )
        target = job.dest
        partial = target.with_name(target.name + ".incomplete")
        start = partial.stat().st_size if partial.is_file() else 0
        with partial.open("ab") as handle:
            for offset in range(start, len(self.payload), self.chunk):
                if should_stop():
                    return "stopped"
                piece = self.payload[offset:offset + self.chunk]
                handle.write(piece)
                handle.flush()
                on_progress(offset + len(piece), len(self.payload))
                if self.delay:
                    await asyncio.sleep(self.delay)
        partial.replace(target)
        return "done"


@pytest.fixture(autouse=True)
def transfer():
    fake = FakeTransfer()
    FakeTransfer.reset()
    return fake


def manager_with(fake: FakeTransfer) -> DownloadManager:
    return DownloadManager(transfer=fake)


async def _wait_for(predicate, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached in time")


# ------------------------------------------------------------------ 输入校验


def test_start_rejects_unsafe_inputs(tmp_path: Path, transfer: FakeTransfer) -> None:
    manager = manager_with(transfer)
    with pytest.raises(ValueError):
        manager.start("../evil", "model.ninfer", str(tmp_path), "https://huggingface.co")
    with pytest.raises(ValueError):
        manager.start("owner/repo", "../../etc/passwd", str(tmp_path), "https://huggingface.co")
    with pytest.raises(ValueError):
        manager.start("owner", "model.ninfer", str(tmp_path), "https://huggingface.co")
    with pytest.raises(ValueError):
        manager.start("owner/repo", "model.ninfer", str(tmp_path), "ftp://example.com")


def test_start_rejects_bad_proxy(tmp_path: Path, transfer: FakeTransfer) -> None:
    manager = manager_with(transfer)
    with pytest.raises(ValueError, match="代理"):
        manager.start(
            "owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co", proxy="127.0.0.1:7897"
        )


# ------------------------------------------------------------------ 传输


def test_download_completes_and_reports_bytes(tmp_path: Path, transfer: FakeTransfer) -> None:
    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        snapshot = manager.get(job["id"]).to_json()
        assert snapshot["total"] == len(PAYLOAD)
        assert snapshot["done"] == len(PAYLOAD)
        assert snapshot["percent"] == pytest.approx(100.0)
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD

    asyncio.run(scenario())


def test_download_passes_endpoint_and_proxy(tmp_path: Path, transfer: FakeTransfer) -> None:
    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start(
            "owner/repo",
            "model.ninfer",
            str(tmp_path),
            "https://hf-mirror.com",
            proxy="http://127.0.0.1:7897",
        )
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        call = FakeTransfer.seen[-1]
        assert call["endpoint"] == "https://hf-mirror.com"
        assert call["proxy"] == "http://127.0.0.1:7897"
        assert manager.get(job["id"]).url == "https://hf-mirror.com/owner/repo/resolve/main/model.ninfer"

    asyncio.run(scenario())


def test_download_without_proxy_passes_empty(tmp_path: Path, transfer: FakeTransfer) -> None:
    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert FakeTransfer.seen[-1]["proxy"] == ""

    asyncio.run(scenario())


def test_download_resumes_from_partial(tmp_path: Path, transfer: FakeTransfer) -> None:
    head = PAYLOAD[: len(PAYLOAD) // 3]
    (tmp_path / "model.ninfer.incomplete").write_bytes(head)

    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD

    asyncio.run(scenario())


# ------------------------------------------------------------------ 暂停 / 取消


def test_pause_then_resume_continues(tmp_path: Path, transfer: FakeTransfer) -> None:
    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = manager_with(transfer)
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
        assert downloaded < len(PAYLOAD)

    asyncio.run(scenario())


def test_cancel_keeps_partial(tmp_path: Path, transfer: FakeTransfer) -> None:
    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).done > 0)
        assert manager.cancel(job["id"]) is True
        await _wait_for(lambda: manager.get(job["id"]).state == "cancelled")
        await asyncio.sleep(0.2)
        assert not (tmp_path / "model.ninfer").exists()
        assert (tmp_path / "model.ninfer.incomplete").is_file()

    asyncio.run(scenario())


def test_resume_after_cancel_keeps_partial(tmp_path: Path, transfer: FakeTransfer) -> None:
    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).done > 0)
        manager.cancel(job["id"])
        await _wait_for(lambda: manager.get(job["id"]).state == "cancelled")

        FakeTransfer.reset()
        assert await manager.resume(job["id"]) is True
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD

    asyncio.run(scenario())


def test_pause_requires_active_job(tmp_path: Path, transfer: FakeTransfer) -> None:
    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert manager.pause(job["id"]) is False

    asyncio.run(scenario())


def test_clear_rejects_running_job(tmp_path: Path, transfer: FakeTransfer) -> None:
    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "running")
        assert manager.clear(job["id"]) is False
        manager.cancel(job["id"])
        await _wait_for(lambda: manager.get(job["id"]).state in downloads.TERMINAL)
        assert manager.clear(job["id"]) is True

    asyncio.run(scenario())


def test_transfer_failure_marks_job_failed(tmp_path: Path) -> None:
    class FailingTransfer:
        async def run(self, job, on_progress, should_stop) -> str:
            raise downloads.TransferError("连接被重置")

    async def scenario() -> None:
        manager = DownloadManager(transfer=FailingTransfer())
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "failed")
        assert "连接被重置" in manager.get(job["id"]).error

    asyncio.run(scenario())