"""Launcher 进程监督：日志总线、端口探测、子进程生命周期。"""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path

import pytest

from tools.launcher import process as process_module
from tools.launcher.process import LogBus, ServeManager, kill_pid, port_in_use


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_logbus_tail_and_clear() -> None:
    bus = LogBus(capacity=3)
    for index in range(5):
        bus.append(f"line-{index}")
    tail = bus.tail(10)
    assert [item["text"] for item in tail] == ["line-2", "line-3", "line-4"]
    assert tail[0]["stream"] == "serve"

    bus.append("事件", stream="launcher")
    assert bus.tail(1)[0]["stream"] == "launcher"

    bus.clear()
    assert bus.tail(5) == []


def test_port_in_use_detects_listener() -> None:
    port = _free_port()
    assert port_in_use("127.0.0.1", port, timeout=0.2) is False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", port))
        server.listen(1)
        assert port_in_use("127.0.0.1", port, timeout=0.5) is True


def test_kill_pid_refuses_non_serve_process() -> None:
    ok, message = kill_pid(999_999)
    assert ok is False
    assert "不存在" in message


def test_serve_manager_lifecycle(tmp_path: Path) -> None:
    """假子进程：写一行日志、保持存活，验证 starting → 停止 与日志尾随。"""

    async def scenario() -> None:
        bus = LogBus()
        manager = ServeManager(bus, log_dir=tmp_path / "logs")
        port = _free_port()
        script = "import time\nprint('hello-serve', flush=True)\ntime.sleep(30)\n"
        argv = [sys.executable, "-u", "-c", script]

        await manager.start(argv, str(tmp_path), "127.0.0.1", port)
        assert manager.state == "starting"
        assert manager.pid is not None

        for _ in range(60):
            if any("hello-serve" in item["text"] for item in bus.tail(50)):
                break
            await asyncio.sleep(0.1)
        assert any("hello-serve" in item["text"] for item in bus.tail(50)), "子进程日志未送达"
        assert manager.log_path is not None and manager.log_path.is_file()

        snapshot = await manager.stop()
        assert snapshot["pid"] is None
        assert manager.pid is None
        await manager.shutdown()

    asyncio.run(scenario())


def test_stop_reports_failure_when_process_survives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """terminate 无效时不能返回「已停止」：强化结束失败必须抛错让 UI 如实提示。"""

    async def scenario() -> None:
        bus = LogBus()
        manager = ServeManager(bus, log_dir=tmp_path / "logs")
        port = _free_port()
        argv = [sys.executable, "-u", "-c", "import time\ntime.sleep(30)\n"]
        await manager.start(argv, str(tmp_path), "127.0.0.1", port)
        proc = manager._proc
        assert proc is not None

        monkeypatch.setattr(proc, "terminate", lambda: None)
        monkeypatch.setattr(process_module, "KILL_GRACE_SECONDS", 0.2)
        monkeypatch.setattr(process_module, "KILL_VERIFY_SECONDS", 0.2)
        monkeypatch.setattr(process_module, "kill_pid", lambda pid: (False, "模拟拒绝"))

        with pytest.raises(RuntimeError, match="仍在运行"):
            await manager.stop()
        assert manager.pid is not None, "进程还活着时 pid 必须保持可见"

        proc.kill()
        proc.wait()
        await manager.shutdown()

    asyncio.run(scenario())


def test_check_external_flips_between_states(tmp_path: Path) -> None:
    async def scenario() -> None:
        bus = LogBus()
        manager = ServeManager(bus, log_dir=tmp_path / "logs")
        port = _free_port()

        await manager.check_external("127.0.0.1", port)
        assert manager.state == "stopped"

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind(("127.0.0.1", port))
            server.listen(1)
            await manager.check_external("127.0.0.1", port)
            assert manager.state == "external"

        await manager.check_external("127.0.0.1", port)
        assert manager.state == "stopped"
        await manager.shutdown()

    asyncio.run(scenario())


def test_stop_refuses_external_mode(tmp_path: Path) -> None:
    async def scenario() -> None:
        bus = LogBus()
        manager = ServeManager(bus, log_dir=tmp_path / "logs")
        manager.state = "external"
        with pytest.raises(RuntimeError):
            await manager.stop()

    asyncio.run(scenario())


def test_shutdown_stops_the_owned_serve(tmp_path: Path) -> None:
    """Closing the launcher must stop the serve it started; no orphan inference process is left."""

    async def scenario() -> None:
        bus = LogBus()
        manager = ServeManager(bus, log_dir=tmp_path / "logs")
        argv = [sys.executable, "-u", "-c", "import time\ntime.sleep(60)\n"]
        await manager.start(argv, str(tmp_path), "127.0.0.1", _free_port())
        assert manager.pid is not None
        await manager.shutdown()
        assert manager.pid is None, "serve must not outlive the launcher"
        assert manager.state == "stopped"

    asyncio.run(scenario())


def test_shutdown_leaves_an_external_serve_alone(tmp_path: Path) -> None:
    async def scenario() -> None:
        manager = ServeManager(LogBus())
        manager.state = "external"
        manager.external_pid = 12345
        await manager.shutdown()
        assert manager.state == "external", "an external serve is not ours to stop"

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
def test_owned_serve_runs_inside_the_kill_on_close_job(tmp_path: Path) -> None:
    import ctypes

    async def scenario() -> None:
        manager = ServeManager(LogBus())
        argv = [sys.executable, "-u", "-c", "import time\ntime.sleep(60)\n"]
        await manager.start(argv, str(tmp_path), "127.0.0.1", _free_port())
        job = process_module._create_kill_job()
        assert job
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel32.IsProcessInJob.restype = ctypes.c_int
        kernel32.IsProcessInJob.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.OpenProcess(0x0400, False, manager.pid)  # PROCESS_QUERY_INFORMATION
        assert handle
        inside = ctypes.c_int()
        assert kernel32.IsProcessInJob(handle, ctypes.c_void_p(job), ctypes.byref(inside))
        assert inside.value == 1
        kernel32.CloseHandle(handle)
        await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
def test_killed_launcher_takes_its_serve_with_it(tmp_path: Path) -> None:
    """A launcher killed abruptly (no graceful shutdown at all) must not leave its serve running."""

    import ctypes
    import subprocess
    import time
    from ctypes import wintypes

    repo = Path(__file__).resolve().parents[2]
    parent_script = (
        "import asyncio, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from tools.launcher.process import LogBus, ServeManager\n"
        "async def main():\n"
        "    manager = ServeManager(LogBus())\n"
        "    snapshot = await manager.start("
        "[sys.executable, '-u', '-c', 'import time\\ntime.sleep(60)'], sys.argv[2], '127.0.0.1', 0)\n"
        "    print(snapshot['pid'], flush=True)\n"
        "    await asyncio.sleep(120)\n"
        "asyncio.run(main())\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_script, str(repo), str(tmp_path)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        line = parent.stdout.readline().strip()
        assert line.isdigit(), f"launcher helper printed {line!r}"
        child_pid = int(line)
        parent.kill()
        parent.wait(timeout=10)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        deadline = time.time() + 10
        gone = False
        while time.time() < deadline and not gone:
            handle = kernel32.OpenProcess(0x00100000, False, child_pid)  # SYNCHRONIZE
            if not handle:
                gone = True
                break
            try:
                gone = kernel32.WaitForSingleObject(handle, 300) == 0  # WAIT_OBJECT_0
            finally:
                kernel32.CloseHandle(handle)
        assert gone, "the serve child outlived a killed launcher"
    finally:
        parent.kill()
        parent.wait(timeout=10)
