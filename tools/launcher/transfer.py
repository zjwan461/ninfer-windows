"""一次传输，跑在独立进程里：``huggingface_hub`` + ``hf_xet``，进度写进 JSON 文件。

单独起进程是「暂停」能立刻生效的前提：管理器直接结束进程，已经下好的块留在目标目录的缓存里，
下一次调用自然接着传。放在本进程线程里做不到——Xet 的进度回调跑在它自己的后台线程上，
从回调里抛异常只会打死上报线程，传输照旧往下跑。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

PROXY_KEYS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")


def _write_progress(path: Path, done: int, total: int | None) -> None:
    payload = json.dumps({"done": int(done), "total": int(total) if total else None})
    try:
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass  # 进度只是观测量，写不进去不该中断下载


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Fetch one artifact for the NInfer launcher.")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--filename", required=True)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--progress", required=True)
    parser.add_argument("--proxy", default="")
    #: 续传时已有的字节数：hf_xet 重新从 0 上报进度，不带上这个偏移量会让界面看起来停在原地。
    parser.add_argument("--initial", type=int, default=0)
    options = parser.parse_args(argv)

    if options.proxy:
        for key in PROXY_KEYS:
            os.environ[key] = options.proxy
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    from huggingface_hub import hf_hub_download
    from tqdm.auto import tqdm

    progress_path = Path(options.progress)
    offset = options.initial
    last_write = {"at": 0.0}

    class FileProgress(tqdm):  # type: ignore[misc, valid-type]
        def __init__(self, *bar_args, **bar_kwargs):
            bar_kwargs["disable"] = True  # 进度由进度文件表达，不要在控制台刷屏
            super().__init__(*bar_args, **bar_kwargs)
            self._total = int(self.total) if self.total else None
            resumed = int(getattr(self, "initial", 0) or 0)
            self._done = max(resumed, offset)
            _write_progress(progress_path, self._done, self._total)

        def update(self, n=1):
            self._done += int(n)
            # 续传时后端会把已下载的字节再上报一次；进度不能超过文件大小，否则界面会显示 >100%。
            if self._total:
                self._done = min(self._done, self._total)
            now = time.monotonic()
            if now - last_write["at"] >= 0.2:
                last_write["at"] = now
                _write_progress(progress_path, self._done, self._total)
            return True

    path = hf_hub_download(
        options.repo,
        options.filename,
        revision="main",
        local_dir=options.dest,
        endpoint=options.endpoint,
        tqdm_class=FileProgress,
    )
    size = Path(path).stat().st_size
    _write_progress(progress_path, size, size)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))