#!/usr/bin/env python3
"""Ask for facts planted at several depths of one long prompt.

A single request whose prompt is far larger than the device pool: the compaction keeps a sink and the
recent tail and pages the middle out to the host, so a fact planted deep in the middle comes back only
if the recall index picked the right blocks. The script reports, per depth, whether the answer
contains the code.

Usage::

    python tools/bench/run_kvmem_needles.py --url http://127.0.0.1:8080 \
        --tokens 40000 --needles 4

Exit code 0 means every planted code came back, 1 means at least one did not, 2 means the request
failed.
"""

from __future__ import annotations

import argparse
import json
import random
import string
import sys
import time
import urllib.error
import urllib.request

WORDS = (
    "archive ledger inventory shelf cabinet register column entry bundle parcel crate dock "
    "wharf yard gauge meter tally index catalog drawer folder binder sleeve pallet manifest"
).split()


def code(rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(4)) + "-" + str(
        rng.randint(100000, 999999)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="Qwen3_5ForCausalLM")
    parser.add_argument("--tokens", type=int, default=40000)
    parser.add_argument("--needles", type=int, default=4)
    parser.add_argument("--max-new", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    planted: list[tuple[float, str]] = []
    segments = args.needles
    per_segment = max(16, args.tokens // segments)
    parts: list[str] = []
    for index in range(segments):
        depth = index / max(1, segments - 1)
        if index > 0:
            secret = code(rng)
            planted.append((depth, secret))
            parts.append(f"\nRecord: the seal number on crate {index} is {secret}.\n")
        parts.append(" ".join(rng.choice(WORDS) for _ in range(per_segment)))
    parts.append("\n\nGive the seal number for every crate you saw, one per line, crate index and number.")
    prompt = "".join(parts)

    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_new,
        "temperature": 0,
    }
    request = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as error:
        print(f"HTTP {error.code} {error.read().decode(errors='replace')[:200]}")
        return 2
    except Exception as error:  # noqa: BLE001 - the driver reports, it does not recover
        print(f"request failed: {error}")
        return 2
    elapsed = time.monotonic() - started
    answer = payload["choices"][0]["message"]["content"] or ""
    usage = payload.get("usage", {})
    print(f"prompt {usage.get('prompt_tokens', 0)} tokens, total {elapsed:.1f} s")
    print("answer:")
    print(answer.strip()[:400])
    missing = 0
    for depth, secret in planted:
        hit = secret in answer
        print(f"depth {depth * 100:5.1f}%  {secret}  {'ok' if hit else 'MISSING'}")
        missing += 0 if hit else 1
    print(f"{len(planted) - missing}/{len(planted)} recalled")
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
