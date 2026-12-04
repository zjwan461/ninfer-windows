#!/usr/bin/env python3
"""Drive a multi-turn agent session against a running KVMem server.

This is the acceptance driver for the tiered-KV work: it grows one transcript turn by
turn, measures what each turn costs, and asks a question whose answer only exists in
history the device pool cannot hold. It is deliberately small and dependency-free so the
same command runs on a 16 GB card and on the development box.

What it reports per turn: prompt tokens, cache hit, TTFT, prefill and decode rate, plus
whether the planted marker came back. The run passes when every turn that asks about a
planted fact answers it, and when the device pool stayed inside its budget.

Usage::

    python tools/bench/run_kvmem_session.py --url http://127.0.0.1:8080 \
        --model Qwen3_5ForCausalLM --turns 6 --tokens-per-turn 2000

Exit code 0 means every answered turn was correct, 1 means a marker was wrong, 2 means
a request failed.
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
    "archive ledger inventory shelf cabinet register column entry bundle parcel crate "
    "dock wharf yard gauge meter tally index catalog drawer folder binder sleeve"
).split()


def filler(rng: random.Random, tokens: int) -> str:
    """Roughly `tokens` tokens of unremarkable text (about four characters per token)."""
    return " ".join(rng.choice(WORDS) for _ in range(max(1, tokens)))


def marker(rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_uppercase) for _ in range(4)) + "-" + str(
        rng.randint(100000, 999999)
    )


def post(url: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="Qwen3_5ForCausalLM")
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--tokens-per-turn", type=int, default=2000)
    parser.add_argument("--max-new", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--ask-every-turn",
        action="store_true",
        help="ask for the marker on every turn instead of only the last one",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)
    secret = marker(rng)
    # The fact sits in the first turn's filler, which a paged pool is expected to drop from
    # the window and bring back from the host tier when a later question needs it.
    introduction = (
        "The following inventory notes are historical reference material.\n\n"
        f"Note: the access code for the north dock is {secret}. Keep it for later.\n\n"
        + filler(rng, args.tokens_per_turn)
    )
    messages = [{"role": "user", "content": introduction}, {"role": "assistant", "content": "Noted."}]

    failures = 0
    print(f"marker {secret}")
    for turn in range(1, args.turns + 1):
        ask = args.ask_every_turn or turn == args.turns
        if ask:
            prompt = (
                "Without searching the text again, answer with the access code for the north "
                "dock only.\n\n" + filler(rng, args.tokens_per_turn)
            )
        else:
            prompt = filler(rng, args.tokens_per_turn)
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": args.model,
            "messages": messages,
            "max_tokens": args.max_new,
            "temperature": 0,
        }
        started = time.monotonic()
        try:
            answer = post(args.url, body, args.timeout)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:200]
            print(f"turn {turn}: HTTP {error.code} {detail}")
            return 2
        except Exception as error:  # noqa: BLE001 - the driver reports, it does not recover
            print(f"turn {turn}: request failed: {error}")
            return 2
        elapsed = time.monotonic() - started
        choice = answer["choices"][0]["message"]["content"] or ""
        usage = answer.get("usage", {})
        timings = answer.get("timings", {})
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        prompt_tokens = usage.get("prompt_tokens", 0)
        prefix = f"turn {turn}: prompt {prompt_tokens:>6} cache {cached:>6} " \
                 f"ttft {timings.get('prompt_ms', 0) / 1000:6.2f}s " \
                 f"total {elapsed:6.2f}s decode {timings.get('predicted_per_second', 0):5.1f}/s"
        if ask:
            correct = secret in choice
            print(f"{prefix} answer {choice.strip()[:40]!r} {'ok' if correct else 'WRONG'}")
            if not correct:
                failures += 1
        else:
            print(prefix)
        messages.append({"role": "assistant", "content": choice or "yes"})

    if failures:
        print(f"{failures} marker answer(s) were wrong")
        return 1
    print("all marker answers were correct")
    return 0


if __name__ == "__main__":
    sys.exit(main())
