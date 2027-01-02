"""下载管理：URL 校验、完整下载、断点续传、暂停/取消，以及代理的传递。

真正的传输跑在子进程里（`tools/launcher/transfer.py`，HTTP Range 写 `<file>.part-<i>` 分段），
单元测试用一个同样「从分段文件续写、完成后改名、检查停止信号」的替身驱动状态机。
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from tools.launcher import downloads
from tools.launcher.downloads import DownloadManager

PAYLOAD = bytes(range(256)) * 1200  # 307200 字节


class FakeTransfer:
    """`SubprocessTransfer` 的替身：从 `.part-0` 续写，完成后改名。"""

    payload = PAYLOAD
    chunk = 16 * 1024
    delay = 0.0
    seen: list[dict[str, str]] = []

    @classmethod
    def reset(cls, delay: float = 0.0) -> None:
        cls.seen = []
        cls.delay = delay

    async def run(self, job, on_progress, should_stop) -> str:
        target = job.dest
        partial = target.with_name(target.name + ".part-0")
        start = partial.stat().st_size if partial.is_file() else 0
        type(self).seen.append(
            {
                "repo": job.repo,
                "filename": job.filename,
                "endpoint": job.endpoint,
                "proxy": job.proxy,
                "offset": start,
                "connections": job.connections,
            }
        )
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


def test_start_rejects_an_out_of_range_connection_count(tmp_path: Path, transfer: FakeTransfer) -> None:
    manager = manager_with(transfer)
    for bad in (0, downloads.MAX_CONNECTIONS + 1):
        with pytest.raises(ValueError, match="线程"):
            manager.start(
                "owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co", connections=bad
            )


def test_connection_count_defaults_to_eight_and_reaches_the_transfer(
    tmp_path: Path, transfer: FakeTransfer
) -> None:
    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start(
            "owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co", connections=3
        )
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert FakeTransfer.seen[-1]["connections"] == 3
        assert manager.get(job["id"]).to_json()["connections"] == 3

        default_job = manager.start(
            "owner/repo", "other.ninfer", str(tmp_path), "https://huggingface.co"
        )
        await _wait_for(lambda: manager.get(default_job["id"]).state == "done")
        assert FakeTransfer.seen[-1]["connections"] == downloads.DEFAULT_CONNECTIONS
        assert downloads.DEFAULT_CONNECTIONS == 8

    asyncio.run(scenario())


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
    (tmp_path / "model.ninfer.part-0").write_bytes(head)

    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert FakeTransfer.seen[-1]["offset"] == len(head)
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
        partial = tmp_path / "model.ninfer.part-0"
        assert partial.is_file()
        downloaded = partial.stat().st_size
        assert 0 < downloaded < len(PAYLOAD)

        assert await manager.resume(job["id"]) is True
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert FakeTransfer.seen[-1]["offset"] == downloaded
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
        assert (tmp_path / "model.ninfer.part-0").is_file()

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


def test_clear_removes_partial_file(tmp_path: Path, transfer: FakeTransfer) -> None:
    """清除记录时不能再把 10 GB 量级的分段文件留在模型目录里。"""

    FakeTransfer.reset(delay=0.01)

    async def scenario() -> None:
        manager = manager_with(transfer)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).done > 0)
        manager.cancel(job["id"])
        await _wait_for(lambda: manager.get(job["id"]).state == "cancelled")
        assert (tmp_path / "model.ninfer.part-0").is_file()
        assert manager.clear(job["id"]) is True
        assert not (tmp_path / "model.ninfer.part-0").exists()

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


def test_transfer_that_finishes_without_a_file_fails_the_job(tmp_path: Path) -> None:
    class MissingFileTransfer:
        async def run(self, job, on_progress, should_stop) -> str:
            on_progress(len(PAYLOAD), len(PAYLOAD))
            return "done"

    async def scenario() -> None:
        manager = DownloadManager(transfer=MissingFileTransfer())
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "failed")
        assert "目标文件不存在" in manager.get(job["id"]).error
        assert not (tmp_path / "model.ninfer").exists()

    asyncio.run(scenario())

def test_progress_never_exceeds_the_file_size(tmp_path: Path) -> None:
    """文件大小是唯一可信的上界，坏读数不能把进度推过 100%。"""

    job = downloads.DownloadJob(
        id="job-1",
        repo="owner/repo",
        filename="m.ninfer",
        dest=tmp_path / "m.ninfer",
        url="https://example.invalid/m.ninfer",
    )

    job.report(100, 1000)
    assert job.done == 100
    assert job.to_json()["percent"] == 10.0

    # 续传后重复上报：累加会到 1100，必须夹在 1000。
    job.report(1100, 1000)
    assert job.done == 1000
    assert job.to_json()["percent"] == 100.0
    assert job.to_json()["eta_s"] is None

    # 已经留在作业里的坏值也要被夹紧，而不是原样保留。
    job.done = 5000
    job.report(900, 1000)
    assert job.done == 1000

def test_finished_download_is_restored_as_done(tmp_path: Path) -> None:
    """关掉启动器再打开，下完的任务仍然在列表里（不会被当成未知任务丢掉）。"""

    state = tmp_path / "downloads.json"

    async def first_run() -> str:
        manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        return job["id"]

    job_id = asyncio.run(first_run())
    assert state.is_file()
    assert (tmp_path / "model.ninfer").stat().st_size == len(PAYLOAD)

    async def second_run() -> None:
        manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
        restored = manager.get(job_id)
        assert restored is not None
        assert restored.state == "done"
        assert restored.done == len(PAYLOAD)
        assert manager.clear(job_id) is True

    asyncio.run(second_run())


def test_download_bundle_metadata_survives_restart(tmp_path: Path) -> None:
    state = tmp_path / "downloads.json"
    table_key = "qwen4-35b-a3b-ngram-q8_0"

    async def first_run() -> str:
        manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
        job = manager.start(
            "owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co",
            bundle="bundle-1", role="model", table_key=table_key)
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        snapshot = manager.get(job["id"]).to_json()
        assert snapshot["bundle"] == "bundle-1"
        assert snapshot["role"] == "model" and snapshot["table_key"] == table_key
        return job["id"]

    job_id = asyncio.run(first_run())
    restored = DownloadManager(transfer=FakeTransfer(), state_path=state).get(job_id)
    assert restored is not None
    assert restored.bundle == "bundle-1" and restored.role == "model"
    assert restored.table_key == table_key


def test_download_list_reports_table_presence_and_free_space(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from tools.launcher import config
    from tools.launcher import launcher as launcher_app
    from tools.launcher import upstream_catalog

    models = tmp_path / "models"
    models.mkdir()
    table = next(entry for entry in upstream_catalog.CATALOG
                 if entry["key"] == "qwen4-35b-a3b-ngram-bf16")
    q8 = next(entry for entry in upstream_catalog.CATALOG
              if entry["key"] == "qwen4-35b-a3b-ngram-q8_0")
    (models / table["filename"]).write_bytes(b"x" * 123)
    store = config.Store(tmp_path / "home")
    store.update_settings({"models_roots": [str(models)]})
    app = launcher_app.build_app(store, 8199)
    client = TestClient(app)
    data = client.get("/api/downloads").json()
    files = data["files"][str(models)]
    assert files[table["filename"]] == {"exists": True, "size": 123}
    assert files[q8["filename"]] == {"exists": False, "size": None}
    assert data["free_bytes"][str(models)] > 0


def test_record_claiming_full_progress_without_file_is_reset(tmp_path: Path) -> None:
    """记录写着 100%，但目标文件根本不存在：续传不能从「已下完」开始。"""

    state = tmp_path / "downloads.json"
    dest = tmp_path / "model.ninfer"
    state.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": "job-full",
                        "repo": "owner/repo",
                        "filename": "model.ninfer",
                        "dest": str(dest),
                        "url": "https://example.invalid/model.ninfer",
                        "endpoint": "https://huggingface.co",
                        "state": "paused",
                        "total": len(PAYLOAD),
                        "done": len(PAYLOAD),
                        "error": "",
                        "proxy": "",
                        "created_at": 1.0,
                        "started_at": 2.0,
                        "finished_at": None,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
        job = manager.get("job-full")
        assert job is not None
        assert job.state == "paused"
        assert job.done == 0
        assert job.to_json()["percent"] == 0.0

        assert await manager.resume("job-full") is True
        await _wait_for(lambda: manager.get("job-full").state == "done")
        assert FakeTransfer.seen[-1]["offset"] == 0
        assert dest.read_bytes() == PAYLOAD

    asyncio.run(scenario())


def test_restored_job_uses_the_part_size(tmp_path: Path) -> None:
    """跨重启恢复时，分段文件的字节数比记录里的 done 更可信。"""

    state = tmp_path / "downloads.json"
    (tmp_path / "model.ninfer.part-0").write_bytes(PAYLOAD[:1000])
    state.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": "job-part",
                        "repo": "owner/repo",
                        "filename": "model.ninfer",
                        "dest": str(tmp_path / "model.ninfer"),
                        "url": "https://example.invalid/model.ninfer",
                        "endpoint": "https://huggingface.co",
                        "state": "paused",
                        "total": len(PAYLOAD),
                        "done": 10,
                        "error": "",
                        "proxy": "",
                        "created_at": 1.0,
                        "started_at": 2.0,
                        "finished_at": None,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
    job = manager.get("job-part")
    assert job is not None
    assert job.done == 1000


def test_interrupted_job_is_restored_as_paused_and_resumes(tmp_path: Path) -> None:
    """上次正在跑、随启动器一起消失的任务：恢复成「已暂停」，点继续从已有块接着传。"""

    state = tmp_path / "downloads.json"
    dest = tmp_path / "model.ninfer"
    already = len(PAYLOAD) // 2
    state.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": "job-abc",
                        "repo": "owner/repo",
                        "filename": "model.ninfer",
                        "dest": str(dest),
                        "url": "https://example.invalid/model.ninfer",
                        "endpoint": "https://huggingface.co",
                        "state": "running",
                        "total": len(PAYLOAD),
                        "done": already,
                        "error": "",
                        "proxy": "",
                        "created_at": 1.0,
                        "started_at": 2.0,
                        "finished_at": None,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
        job = manager.get("job-abc")
        assert job is not None
        # 进程都没了，不可能还在跑。
        assert job.state == "paused"
        assert job.done == already
        assert await manager.resume("job-abc") is True
        await _wait_for(lambda: manager.get("job-abc").state == "done")
        assert dest.read_bytes() == PAYLOAD

    asyncio.run(scenario())


def test_resumed_job_keeps_its_connection_count(tmp_path: Path) -> None:
    state = tmp_path / "downloads.json"
    dest = tmp_path / "model.ninfer"
    state.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": "job-conn",
                        "repo": "owner/repo",
                        "filename": "model.ninfer",
                        "dest": str(dest),
                        "url": "https://example.invalid/model.ninfer",
                        "endpoint": "https://huggingface.co",
                        "state": "paused",
                        "total": len(PAYLOAD),
                        "done": 0,
                        "connections": 5,
                        "error": "",
                        "proxy": "",
                        "created_at": 1.0,
                        "started_at": 2.0,
                        "finished_at": None,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
        restored = manager.get("job-conn")
        assert restored is not None
        assert restored.connections == 5
        assert await manager.resume("job-conn") is True
        await _wait_for(lambda: manager.get("job-conn").state == "done")
        assert FakeTransfer.seen[-1]["connections"] == 5

    asyncio.run(scenario())


def test_restart_does_not_lose_a_paused_job(tmp_path: Path) -> None:
    """用户自己暂停的任务同样跨重启保留，且进度不归零。"""

    state = tmp_path / "downloads.json"
    FakeTransfer.reset(delay=0.01)

    async def first_run() -> None:
        manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
        job = manager.start("owner/repo", "model.ninfer", str(tmp_path), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).done > 0)
        assert manager.pause(job["id"]) is True
        await _wait_for(lambda: manager.get(job["id"]).state == "paused")

    asyncio.run(first_run())

    async def second_run() -> None:
        manager = DownloadManager(transfer=FakeTransfer(), state_path=state)
        restored = manager.snapshot()
        assert len(restored) == 1
        assert restored[0]["state"] == "paused"
        assert restored[0]["done"] > 0
        assert await manager.resume(restored[0]["id"]) is True
        await _wait_for(lambda: manager.snapshot()[0]["state"] == "done")

    asyncio.run(second_run())
    assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD


# ------------------------------------------------------------------ 拆分产物（入口 + .part-NNNN）

class MirrorTransfer:
    """把源目录里的同名文件写进下载目标；拆分产物测试用。"""

    def __init__(self, source: Path) -> None:
        self.source = source

    async def run(self, job, on_progress, should_stop) -> str:
        data = (self.source / job.filename).read_bytes()
        partial = job.dest.with_name(job.dest.name + ".part-0")
        partial.write_bytes(data)
        on_progress(len(data), len(data))
        partial.replace(job.dest)
        return "done"


def _build_split_artifact(root: Path) -> Path:
    from tools.artifact.schema import ResourceSpec
    from tools.artifact.writer import ArtifactWriter

    root.mkdir(parents=True, exist_ok=True)
    path = root / "split.ninfer"
    payload = bytes(range(256)) * 36  # 9216 字节，足以拆成入口 + 续卷
    with ArtifactWriter(
        path,
        [ResourceSpec("data", len(payload))],
        components={"text": {"config": {}, "resources": {"data": "data"}}},
        bindings={},
        max_file_bytes=8192,
    ) as writer:
        writer.write_object("data", payload)
    return path


def test_split_artifact_downloads_entry_and_parts(tmp_path: Path) -> None:
    source = tmp_path / "src"
    path = _build_split_artifact(source)
    names = sorted(item.name for item in source.iterdir())
    assert len(names) > 1, "门禁：拆分产物必须真的拆出了续卷"

    async def scenario() -> None:
        manager = DownloadManager(transfer=MirrorTransfer(source))
        job = manager.start("owner/repo", path.name, str(tmp_path / "out"), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        snapshot = manager.get(job["id"]).to_json()
        out = tmp_path / "out"
        total = sum((source / name).stat().st_size for name in names)
        assert snapshot["total"] == total
        assert snapshot["done"] == total
        assert snapshot["parts"] == [name for name, _ in downloads.artifact_parts(path)]
        for name in names:
            assert (out / name).is_file()
            assert (out / name).stat().st_size == (source / name).stat().st_size

    asyncio.run(scenario())


class ProbingTransfer:
    """MirrorTransfer with a probe: the launcher learns the continuation list up front."""

    def __init__(self, source: Path, gate: asyncio.Event) -> None:
        self.source = source
        self.gate = gate
        self.started = asyncio.Event()
        self.probed: list[str] = []
        self.connections: list[int] = []

    def probe_parts(self, url: str, proxy: str = "") -> tuple[int, list[tuple[str, int]]]:
        name = url.rsplit("/", 1)[-1]
        entry = self.source / name
        self.probed.append(name)
        return entry.stat().st_size, downloads.artifact_parts(entry)

    async def run(self, job, on_progress, should_stop) -> str:
        self.connections.append(job.connections)
        data = (self.source / job.filename).read_bytes()
        if downloads.artifact_parts(self.source / job.filename):
            # The entry: report an entry-only total, then wait so the test can inspect the job
            # while the entry is still downloading.
            on_progress(0, len(data))
            self.started.set()
            await self.gate.wait()
        job.dest.write_bytes(data)
        on_progress(len(data), len(data))
        return "done"


def test_split_download_shows_the_continuations_in_the_total_before_the_entry_lands(tmp_path):
    source = tmp_path / "src"
    entry = _build_split_artifact(source)
    total = sum(item.stat().st_size for item in source.iterdir())

    async def scenario() -> None:
        gate = asyncio.Event()
        transfer = ProbingTransfer(source, gate)
        manager = DownloadManager(transfer=transfer)
        job = manager.start(
            "owner/repo", entry.name, str(tmp_path / "out"), "https://huggingface.co", connections=4
        )
        await asyncio.wait_for(transfer.started.wait(), timeout=10)
        snapshot = manager.get(job["id"]).to_json()
        assert transfer.probed, "the entry's directory must be probed before downloading"
        assert snapshot["total"] == total
        assert snapshot["done"] == 0
        assert snapshot["connections"] == 4
        assert snapshot["parts"] == [name for name, _ in downloads.artifact_parts(entry)]
        gate.set()
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        snapshot = manager.get(job["id"]).to_json()
        assert snapshot["total"] == snapshot["done"] == total
        assert set(transfer.connections) == {4}, "continuation fetches keep the job's connection count"

    asyncio.run(scenario())


def test_clear_keeps_the_split_artifacts_continuation(tmp_path):
    source = tmp_path / "src"
    entry = _build_split_artifact(source)
    names = sorted(item.name for item in source.iterdir())

    async def scenario() -> None:
        manager = DownloadManager(transfer=MirrorTransfer(source))
        job = manager.start("owner/repo", entry.name, str(tmp_path / "out"), "https://huggingface.co")
        await _wait_for(lambda: manager.get(job["id"]).state == "done")
        assert manager.clear(job["id"])
        out = tmp_path / "out"
        for name in names:
            assert (out / name).is_file(), f"{name} must survive clearing the job record"

    asyncio.run(scenario())


def test_restored_split_job_without_its_continuation_is_not_done(tmp_path):
    source = tmp_path / "src"
    entry = _build_split_artifact(source)
    out = tmp_path / "out"
    out.mkdir()
    (out / entry.name).write_bytes(entry.read_bytes())
    job = downloads.DownloadJob(
        id="restored",
        repo="owner/repo",
        filename=entry.name,
        dest=out / entry.name,
        url="https://huggingface.co/owner/repo/resolve/main/" + entry.name,
    )
    job.total = job.done = (out / entry.name).stat().st_size
    job.state = "done"

    DownloadManager._reconcile(job)
    assert job.state == "paused", "the entry alone is not a finished split artifact"
    assert job.total == sum(item.stat().st_size for item in source.iterdir())
    assert job.done == (out / entry.name).stat().st_size

    for item in source.iterdir():
        (out / item.name).write_bytes(item.read_bytes())
    DownloadManager._reconcile(job)
    assert job.state == "done"
    assert job.total == job.done
