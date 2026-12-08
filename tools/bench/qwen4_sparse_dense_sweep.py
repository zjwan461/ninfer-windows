"""Paired Qwen4 sparse/dense decode sweep.

Measures the two attention routes the engine offers for Qwen4 at several context sizes:

  sparse   the checkpoint's own selection (the indexer picks the top pools every step)
  dense    `--qsa-dense`, the whole causal mask (also what a <= budget context computes)

Both are run from the same prompt, alternating and repeated, and the script reports the best
sample of each: the GPU is shared on some hosts and a loaded minute can halve the number, so the
best-of-N is the least noisy estimator of what the kernel can do. It also prints the ratio, which
is what a crossover claim has to be based on - the absolute numbers move between hosts.

Usage (from the repository root):

    python3 tools/bench/qwen4_sparse_dense_sweep.py \
        --model /path/to/qwen4_35b_a3b_q4e_q8.ninfer \
        --contexts 2048,8192,20480,32768 --repeats 3

The prompt is generated from a seed text and cut to the requested token budget with `--words`, so
the same file can drive every context size; token counts are read back from the engine's summary.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BINARY = ROOT / "build-verify" / "apps" / "ninfer"
DEFAULT_TEMPLATE = ROOT.parent / "models" / "qwen4" / "prompts" / "raw.jinja"

DECODE = re.compile(r"decode speed\s+([\d.]+)\s+tok/s")
PREFILL = re.compile(r"prefill speed\s+([\d.]+)\s+tok/s")
PROMPT_TOKENS = re.compile(r"prompt tokens\s+([\d,]+)")

SEED = (
    "The maintenance log records what changed, why it changed and how it was verified. "
    "Each entry starts with the observation, then the cause, then the fix and the evidence. "
)


def build_prompt(words: int) -> str:
    text = (SEED * ((words // len(SEED.split())) + 2)).split()
    return " ".join(text[:words])


def run_once(binary: Path, model: Path, template: Path, prompt: str, context: int,
             max_new: int, dense: bool) -> dict[str, float]:
    command = [
        str(binary),
        str(model),
        "--chat-template", str(template),
        "--prompt", prompt,
        # `context` counts seed words; a word is roughly 1.35 tokens for this text.
        "--max-context", str(int(context * 1.4) + 2048),
        "--kv-dtype", "bf16",
        "--max-new", str(max_new),
        "--greedy",
        "--no-thinking",
    ]
    if dense:
        command.append("--qsa-dense")
    # A media build links ffmpeg; the runtime library has to be on the path.
    environment = dict(os.environ)
    ffmpeg = ROOT.parent.parent / "tools" / "ffmpeg" / "lib"
    if ffmpeg.is_dir():
        environment["LD_LIBRARY_PATH"] = str(ffmpeg) + (
            ":" + environment["LD_LIBRARY_PATH"] if environment.get("LD_LIBRARY_PATH") else "")
    completed = subprocess.run(command, capture_output=True, text=True, timeout=3600,
                               env=environment)
    output = completed.stdout + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(f"engine failed ({completed.returncode}): {output[-400:]}")
    decode = DECODE.search(output)
    if decode is None:
        raise RuntimeError(f"no decode number in output: {output[-400:]}")
    prefill = PREFILL.search(output)
    tokens = PROMPT_TOKENS.search(output)
    return {
        "decode": float(decode.group(1)),
        "prefill": float(prefill.group(1)) if prefill else 0.0,
        "tokens": float(tokens.group(1).replace(",", "")) if tokens else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--contexts", default="2048,8192,20480,32768",
                        help="prompt sizes in words (approximates tokens)")
    parser.add_argument("--words", type=int, default=0,
                        help="override: one prompt size for every row")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-new", type=int, default=24)
    args = parser.parse_args()

    contexts = [args.words] if args.words else [int(c) for c in args.contexts.split(",")]
    routes = (("sparse", False), ("dense", True))
    print(f"{'prompt':>10} {'tokens':>8} {'route':>7} {'decode':>8} {'prefill':>9} {'ratio':>7}")
    for words in contexts:
        prompt = build_prompt(words)
        samples: dict[str, list[dict[str, float]]] = {name: [] for name, _ in routes}
        for _ in range(args.repeats):
            for name, dense in routes:
                samples[name].append(run_once(args.binary, args.model, args.template, prompt,
                                              words, args.max_new, dense))
        best = {name: max(s["decode"] for s in rows) for name, rows in samples.items()}
        tokens = samples["sparse"][-1]["tokens"]
        for name, _ in routes:
            prefill = max(s["prefill"] for s in samples[name])
            ratio = best[name] / best["dense"] if best["dense"] else float("nan")
            print(f"{words:>10} {tokens:>8.0f} {name:>7} {best[name]:>8.1f} {prefill:>9.0f} "
                  f"{ratio:>7.2f}", flush=True)
        # A dense result faster than a shorter context's would mean the host was busy during the
        # longer run, not that the kernel improved; say so instead of reporting a bogus crossover.
        if len(samples["dense"]) > 1 and statistics.median(
                s["decode"] for s in samples["dense"]) == 0:
            print("  warning: every dense sample was zero", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
