"""HTTP Range 分段下载器的独立测试（不经过 launcher 状态机）。"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tools.launcher import transfer

PAYLOAD = bytes(range(256)) * 4000  # 1,024,000 字节


class _Server:
    def __init__(self, ignore_range: bool = False) -> None:
        self.requested: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if "missing" in self.path:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                header = "" if ignore_range else self.headers.get("Range", "")
                outer.requested.append(header)
                start = 0
                end = len(PAYLOAD)
                if header:
                    first, last = header.split("=", 1)[1].split("-", 1)
                    start = int(first)
                    if last:
                        end = int(last) + 1
                self.send_response(200 if ignore_range or not header else 206)
                body = PAYLOAD[start:end]
                if header and not ignore_range:
                    self.send_header(
                        "Content-Range", f"bytes {start}-{end - 1}/{len(PAYLOAD)}"
                    )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def url(self, path: str = "/owner/repo/resolve/main/model.ninfer") -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(autouse=True)
def _tiny_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transfer, "ATTEMPTS", 1)
    monkeypatch.setattr(transfer, "CONNECTIONS", 2)


def test_parse_range_shapes() -> None:
    assert transfer._parse_range("bytes 0-1023/4096") == (0, 4096)
    assert transfer._parse_range("bytes */4096") == (0, 4096)
    assert transfer._parse_range("") is None


def test_download_resumes_each_segment_from_its_size(tmp_path: Path) -> None:
    server = _Server()
    try:
        (tmp_path / "model.ninfer.part-0").write_bytes(PAYLOAD[:300_000])
        (tmp_path / "model.ninfer.part-1").write_bytes(PAYLOAD[1_000_000:1_010_000])
        progress = tmp_path / "progress.json"

        transfer.download(
            server.url(), tmp_path / "model.ninfer", progress,
            connections=2, segment_size=1_000_000,
        )

        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD
        assert not (tmp_path / "model.ninfer.part-0").exists()
        assert not (tmp_path / "model.ninfer.part-1").exists()
        assert not (tmp_path / "model.ninfer.part.json").exists()
        assert "bytes=300000-999999" in server.requested
        assert "bytes=1010000-1023999" in server.requested
        import json

        assert json.loads(progress.read_text())["done"] == len(PAYLOAD)
    finally:
        server.close()


def test_download_splits_into_parallel_segments(tmp_path: Path) -> None:
    server = _Server()
    try:
        transfer.download(
            server.url(), tmp_path / "model.ninfer",
            connections=2, segment_size=256_000,
        )
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD
        ranges = [r for r in server.requested if r and r != "bytes=0-0"]
        assert len(ranges) >= 4
        assert len(set(ranges)) >= 4
    finally:
        server.close()


def test_server_without_range_support_fails(tmp_path: Path) -> None:
    server = _Server(ignore_range=True)
    try:
        with pytest.raises(transfer.TransferError, match="不支持 Range"):
            transfer.download(
                server.url(), tmp_path / "model.ninfer",
                connections=1, segment_size=256_000,
            )
    finally:
        server.close()


def test_http_error_is_reported(tmp_path: Path) -> None:
    server = _Server()
    try:
        with pytest.raises(transfer.TransferError, match="404"):
            transfer.download(server.url("/missing/model.ninfer"), tmp_path / "model.ninfer")
    finally:
        server.close()


def test_legacy_partial_is_split_into_segments(tmp_path: Path) -> None:
    server = _Server()
    try:
        (tmp_path / "model.ninfer.part").write_bytes(PAYLOAD[:500_000])
        transfer.download(
            server.url(), tmp_path / "model.ninfer",
            connections=2, segment_size=400_000,
        )
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD
        assert not (tmp_path / "model.ninfer.part").exists()
        assert "bytes=500000-799999" in server.requested
    finally:
        server.close()

def test_probe_retries_a_transient_network_failure(tmp_path: Path, monkeypatch) -> None:
    import httpx

    server = _Server()
    real = transfer._probe_total
    calls = {"n": 0}

    def flaky(url, proxy):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("[Errno 11001] getaddrinfo failed")
        return real(url, proxy)

    monkeypatch.setattr(transfer, "ATTEMPTS", 2)
    monkeypatch.setattr(transfer, "_probe_total", flaky)
    monkeypatch.setattr(transfer.time, "sleep", lambda _seconds: None)
    try:
        transfer.download(
            server.url(), tmp_path / "model.ninfer",
            connections=1, segment_size=1_000_000,
        )
        assert (tmp_path / "model.ninfer").read_bytes() == PAYLOAD
        assert calls["n"] == 2
    finally:
        server.close()


def test_probe_does_not_retry_a_missing_file(tmp_path: Path, monkeypatch) -> None:
    server = _Server()
    real = transfer._probe_total
    calls = {"n": 0}

    def counting(url, proxy):
        calls["n"] += 1
        return real(url, proxy)

    monkeypatch.setattr(transfer, "ATTEMPTS", 4)
    monkeypatch.setattr(transfer, "_probe_total", counting)
    try:
        with pytest.raises(transfer.TransferError, match="404"):
            transfer.download(server.url("/missing/model.ninfer"), tmp_path / "model.ninfer")
        assert calls["n"] == 1
    finally:
        server.close()
