"""Resumable multi-connection downloader for the launcher.

A download is split into fixed-size segments stored as ``<dest>.part-<i>``
next to the destination.  Each segment is fetched with its own HTTP Range
request, so several connections work at once and every segment file's size is
exactly the number of bytes already on disk.  A pause therefore keeps all
progress, and a resume continues each segment from its own size instead of
starting over.  ``<dest>.part.json`` remembers the total size and segmentation
so a changed remote file never mixes stale bytes into the new one.  A single
``<dest>.part`` left by the previous single-stream downloader is split into
segments the first time it is resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import httpx

PROXY_KEYS = ("all_proxy", "ALL_PROXY", "https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY")
ATTEMPTS = 4
CONNECTIONS = 8
SEGMENT_SIZE = 32 * 1024 * 1024
CHUNK = 1024 * 1024
_CONTENT_RANGE = re.compile(r"bytes(?:\s+(\d+)-(\d+)| \*)/(\d+|\*)")


class TransferError(RuntimeError):
    """Raised when a download cannot continue."""


class HttpStatusError(TransferError):
    """A non-success HTTP status from the download server."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


def _write_progress(path: Path | None, done: int, total: int) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps({"done": done, "total": total}), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        pass


def _parse_range(header: str) -> tuple[int, int] | None:
    """Parse ``bytes a-b/N`` or ``bytes */N`` into (start, total)."""
    match = _CONTENT_RANGE.search(header or "")
    if match is None:
        return None
    start = int(match.group(1)) if match.group(1) is not None else 0
    total = int(match.group(3)) if match.group(3) != "*" else -1
    return start, total


def _segment_path(dest: Path, index: int) -> Path:
    return dest.with_name(f"{dest.name}.part-{index}")


def _segment_paths(dest: Path) -> list[Path]:
    return sorted(dest.parent.glob(dest.name + ".part-*"))


def _plan_path(dest: Path) -> Path:
    return dest.with_name(dest.name + ".part.json")


def _probe_total(url: str, proxy: str) -> int:
    timeout = httpx.Timeout(90.0, connect=20.0)
    with httpx.Client(follow_redirects=True, timeout=timeout, proxy=proxy or None) as client:
        with client.stream("GET", url, headers={"Range": "bytes=0-0"}) as response:
            status = response.status_code
            headers = response.headers
            reason = response.reason_phrase
    if status == 206:
        parsed = _parse_range(headers.get("Content-Range", ""))
        if parsed is None or parsed[1] <= 0:
            raise TransferError("服务器没有返回有效的文件大小")
        return parsed[1]
    if status == 200:
        return int(headers.get("Content-Length", "0"))
    raise HttpStatusError(f"服务器返回 {status} {reason}".rstrip(), status)


def _probe_retryable(exc: BaseException) -> bool:
    if isinstance(exc, HttpStatusError):
        # 429 and 5xx are transient; 404 and friends mean the repo or file is wrong.
        return exc.status == 429 or exc.status >= 500
    return isinstance(exc, (httpx.TransportError, OSError))


def _retry_probe(url: str, proxy: str) -> int:
    """Probe with the same retry budget as a segment; DNS and 429/5xx glitches are common."""
    for attempt in range(max(1, ATTEMPTS)):
        try:
            return _probe_total(url, proxy)
        except (httpx.HTTPError, OSError, TransferError) as exc:
            if attempt == ATTEMPTS - 1 or not _probe_retryable(exc):
                raise
            time.sleep(2.0 * (attempt + 1))
    raise TransferError("无法确定远程文件大小")


def _adopt_legacy_part(dest: Path, total: int, segment_size: int) -> None:
    """Split a single ``.part`` file from the previous downloader into segments."""
    legacy = dest.with_name(dest.name + ".part")
    if not legacy.is_file() or _segment_path(dest, 0).exists():
        return
    size = legacy.stat().st_size
    if size <= 0 or size > total:
        legacy.unlink(missing_ok=True)
        return
    with open(legacy, "rb") as source:
        index = 0
        while True:
            block = source.read(segment_size)
            if not block:
                break
            _segment_path(dest, index).write_bytes(block)
            index += 1
    legacy.unlink(missing_ok=True)


def _plan_segments(
    dest: Path, total: int, segment_size: int
) -> list[tuple[Path, int, int]]:
    plan = _plan_path(dest)
    recorded: dict[str, int] = {}
    if plan.is_file():
        try:
            recorded = json.loads(plan.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recorded = {}
    if recorded.get("total") != total or recorded.get("segment_size") != segment_size:
        # 远程文件变了（或从没记录过分段方式）：旧分段不能混进新文件。
        if plan.is_file():
            for stale in _segment_paths(dest):
                stale.unlink(missing_ok=True)
        plan.write_text(
            json.dumps({"total": total, "segment_size": segment_size}),
            encoding="utf-8",
        )
    count = max(1, (total + segment_size - 1) // segment_size)
    return [
        (_segment_path(dest, index), index * segment_size, min(segment_size, total - index * segment_size))
        for index in range(count)
    ]


def _fetch_segment(
    client: httpx.Client,
    url: str,
    path: Path,
    start: int,
    length: int,
    total: int,
    sizes: dict[Path, int],
    lock: threading.Lock,
) -> None:
    offset = path.stat().st_size if path.exists() else 0
    if offset > length:
        path.unlink(missing_ok=True)
        offset = 0
    if offset >= length:
        with lock:
            sizes[path] = length
        return
    with client.stream(
        "GET", url, headers={"Range": f"bytes={start + offset}-{start + length - 1}"}
    ) as response:
        if response.status_code == 416:
            if offset >= length:
                return
            raise TransferError(f"服务器拒绝了续传范围（{start + offset}-{start + length - 1}）")
        if response.status_code == 200:
            if not (offset == 0 and start == 0 and length == total):
                raise TransferError("服务器不支持 Range 请求，无法分段下载")
        elif response.status_code >= 400:
            raise TransferError(f"服务器返回 {response.status_code} {response.reason_phrase}")
        mode = "r+b" if path.exists() else "wb"
        with open(path, mode) as handle:
            handle.seek(offset)
            handle.truncate(offset)
            written = offset
            for block in response.iter_bytes(CHUNK):
                handle.write(block)
                written += len(block)
                with lock:
                    sizes[path] = written
            if written != length:
                raise TransferError(f"传输提前结束（{written} / {length} 字节）")
        with lock:
            sizes[path] = length


def _worker(
    index_queue: "queue.Queue[int]",
    segments: list[tuple[Path, int, int]],
    url: str,
    proxy: str,
    total: int,
    sizes: dict[Path, int],
    lock: threading.Lock,
    stop_event: threading.Event,
    errors: list[BaseException],
) -> None:
    timeout = httpx.Timeout(90.0, connect=20.0)
    with httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "ninfer-launcher/1"},
        proxy=proxy or None,
    ) as client:
        while not stop_event.is_set():
            try:
                index = index_queue.get_nowait()
            except queue.Empty:
                return
            path, start, length = segments[index]
            for attempt in range(ATTEMPTS):
                try:
                    _fetch_segment(client, url, path, start, length, total, sizes, lock)
                    break
                except (httpx.HTTPError, OSError, TransferError) as exc:
                    if stop_event.is_set():
                        return
                    if attempt == ATTEMPTS - 1:
                        errors.append(exc)
                        stop_event.set()
                        return
                    time.sleep(2.0 * (attempt + 1))


def _assemble(dest: Path, segments: list[tuple[Path, int, int]], total: int) -> None:
    temporary = dest.with_name(dest.name + ".assembling")
    try:
        with open(temporary, "wb") as sink:
            for path, _start, length in segments:
                try:
                    size = path.stat().st_size
                except OSError as exc:
                    raise TransferError(f"缺少分段文件：{path}") from exc
                if size != length:
                    raise TransferError(f"分段文件不完整：{path.name}（{size} / {length} 字节）")
                with open(path, "rb") as source:
                    shutil.copyfileobj(source, sink, CHUNK)
        if temporary.stat().st_size != total:
            raise TransferError(f"拼接后的文件大小不符（{temporary.stat().st_size} / {total} 字节）")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, dest)
    for path, _, _ in segments:
        path.unlink(missing_ok=True)
    _plan_path(dest).unlink(missing_ok=True)


def download(
    url: str,
    dest: Path | str,
    progress_path: Path | str | None = None,
    proxy: str = "",
    connections: int = CONNECTIONS,
    segment_size: int = SEGMENT_SIZE,
) -> None:
    dest = Path(dest)
    progress = Path(progress_path) if progress_path is not None else None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.with_name(dest.name + ".assembling").unlink(missing_ok=True)
    total = _retry_probe(url, proxy)
    if total <= 0:
        raise TransferError("无法确定远程文件大小")
    if dest.is_file() and dest.stat().st_size == total:
        _write_progress(progress, total, total)
        return
    _adopt_legacy_part(dest, total, segment_size)
    segments = _plan_segments(dest, total, segment_size)

    lock = threading.Lock()
    sizes = {
        path: (path.stat().st_size if path.exists() else 0) for path, _start, _length in segments
    }
    stop_event = threading.Event()
    errors: list[BaseException] = []
    index_queue: "queue.Queue[int]" = queue.Queue()
    for index in range(len(segments)):
        index_queue.put(index)

    def monitor() -> None:
        while not stop_event.is_set():
            with lock:
                done = sum(sizes.values())
            _write_progress(progress, done, total)
            stop_event.wait(0.2)
        with lock:
            done = sum(sizes.values())
        _write_progress(progress, done, total)

    monitor_thread = threading.Thread(target=monitor, name="transfer-progress", daemon=True)
    monitor_thread.start()
    workers = [
        threading.Thread(
            target=_worker,
            args=(index_queue, segments, url, proxy, total, sizes, lock, stop_event, errors),
            name=f"transfer-{index}",
            daemon=True,
        )
        for index in range(max(1, min(connections, len(segments))))
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    stop_event.set()
    monitor_thread.join()

    if errors:
        raise TransferError(f"下载失败：{errors[0]}")
    _assemble(dest, segments, total)
    _write_progress(progress, total, total)


def _default_proxy() -> str:
    for key in PROXY_KEYS:
        value = os.environ.get(key)
        if value:
            return value
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable launcher downloader")
    parser.add_argument("--url", required=True)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--progress", default=None)
    parser.add_argument("--proxy", default=_default_proxy())
    parser.add_argument("--connections", type=int, default=CONNECTIONS)
    parser.add_argument("--segment-mib", type=int, default=SEGMENT_SIZE // CHUNK)
    args = parser.parse_args(argv)
    try:
        download(
            args.url,
            args.dest,
            args.progress,
            args.proxy,
            connections=max(1, args.connections),
            segment_size=max(CHUNK, args.segment_mib * CHUNK),
        )
    except TransferError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())