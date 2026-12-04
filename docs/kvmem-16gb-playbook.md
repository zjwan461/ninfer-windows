# Running a 256 K workspace on a 16 GB card

This is the operator's page for the tiered KV work: how to run a model whose weights fit but whose
context does not, on a card like a 5060 Ti, and how to tell whether it is working. Design notes and
measurements live in `docs/maintainer/kvmem-16gb-256k.md`.

The short version: you give the engine a **device pool smaller than the context**, plus a **working
set** it compacts to, and the rest of the history lives in host memory. Nothing else changes: the
client still sends the whole transcript every turn and reads a normal OpenAI response.

## 1. What you need

- An artifact whose weights fit on the card with room to spare. On a 16 GB card that means roughly
  11–12 GB of weights and ~3 GB left for KV.
- A build with this branch. `ninfer-serve --help` shows `--kv-capacity`.
- Host RAM: the history lives there. Budget about `2 × working set × turns you keep` of KV bytes;
  for this model a token is 64 KiB, so a 16 K-token working set is 1 GiB per copy.

## 2. Pick three numbers

| Number | Meaning | Rule of thumb |
|---|---|---|
| `--max-context` | the timeline the engine accepts | what you want, e.g. `262144` |
| `--kv-capacity` | the **device** pool in tokens | ≥ (catalogued views + 1) × working set; each kept turn reserves its view, so 4-5 working sets in practice (3 GiB ≈ 49,152 tokens at 64 KiB/token) |
| `--kvmem` working set | `NINFER_KV_RECALL_BUDGET`, tokens kept raw | what the questions need, 8 K–32 K |
| `--max-shared-prefixes` | closed turns that can be reused | ≥ the number of turns you want fast |

The pool has to hold the working set of the turn being served *plus* the previous turn's view *plus*
the view a compaction publishes. A pool that is only 1.5× the working set deadlocks
(`isolated-feasible request is blocked in an idle Engine`) at the first long prompt.

### How much pool a token costs

The pool is measured in tokens, but the VRAM it takes depends on `--kv-dtype`. Measured on the same
49,152-token pool:

| `--kv-dtype` | bytes per token | 3 GiB pool holds |
|---|---:|---:|
| `bf16` (default) | 64.0 KiB | 49 K tokens |
| `int8` | 33.0 KiB | 95 K tokens (a full 256 K needs about 8.1 GiB) |
| `rk4v4` | 17.0 KiB | 185 K tokens |

So a 16 GB card with `rk4v4` KV fits roughly 180 K tokens of raw context in a 3 GiB pool, and only
needs the host tier past that. The tiering behaviour is identical for every dtype — the same ten-turn
and two-session runs pass on `bf16`, `int8` and `rk4v4`.

## 3. Start it

```bash
# 3 GiB device pool under a 256 K timeline, 16 K working set, 8 reusable turns.
NINFER_KV_RECALL=1 \
NINFER_KV_RECALL_APPLY=1 \
NINFER_KV_RECALL_BUDGET=16384 \
./ninfer-serve model.ninfer \
    --port 8080 \
    --max-context 262144 \
    --kv-capacity 49152 \
    --max-shared-prefixes 8 \
    --no-cuda-graph
```

Check the startup line — it tells you what you actually got:

```
engine capacity kv_capacity_mode=explicit kv_capacity_tokens=49152 kv_page_groups=768 ...
engine state_pools text_kv_bytes=3221225472 ...
engine context_cache enabled=true ... shared_prefixes=8
```

`text_kv_bytes` must be your intended pool, not the timeline. `shared_prefixes` must be at least the
number of turns you expect to keep fast.

A follow-up turn costs its suffix, not the pool: about 6 s per 4,000 new tokens at 600-700 tok/s,
whether the pool is 3 GiB or 6 GiB. Spend the pool on the cold-prompt ceiling and reuse headroom, and
the working set on quality.

### How far a session can grow

Measured: `--kv-capacity 262144 --kv-dtype rk4v4` (a **4.56 GiB pool**) carried a session to a
**259,861-token prompt** in 61 turns — a full 256 K workspace — with 98.4 % reuse and ~11 s per
follow-up turn, while about 240 K tokens of KV sat in host memory. A 180,000-token pool reaches
176,009 tokens the same way. The
ceiling is the prompt size against the pool, so pick the pool for the timeline you want:

| Timeline you want | Pool at `bf16` | Pool at `int8` | Pool at `rk4v4` |
|---|---:|---:|---:|
| 64 K | 4.0 GiB | 2.1 GiB | 1.1 GiB |
| 128 K | 8.0 GiB | 4.1 GiB | 2.2 GiB |
| 256 K | 16.0 GiB | 8.3 GiB | **4.4 GiB** |

## 4. Prove it works

```bash
python tools/bench/run_kvmem_session.py --url http://127.0.0.1:8080 \
    --turns 10 --tokens-per-turn 4000 --max-new 16
```

The driver plants a marker in the first turn and asks for it at the end, so a pass means the tiered
path *retrieved* history it had paged out. With `--ask-every-turn` the same run is a continuous
retrieval check: 58 turns up to a 248,699-token prompt answered the marker correctly on every turn. A healthy run on a 3 GiB pool looks like this (measured on
an H20-3e, same code path as your card):

```
turn 1: prompt   8418 cache      0 ttft 12.12s
turn 5: prompt  25174 cache  20972 ttft  6.79s
turn 8: prompt  37729 cache  33534 ttft  7.26s
turn 10: prompt 46115 cache  33534 ttft 20.88s  answer 'KEMU-150631' ok
```

Reuse tracks the previous turn until the shared-prefix catalog fills; after that every turn
re-prefills its suffix and TTFT climbs. That is a sizing signal, not a failure: raise
`--max-shared-prefixes`, or accept the re-prefill.

The same settings were measured on three models: Qwen3.8-27B GSQ-RCO, Ternary-Bonsai-2.5-27B PTQ1 and
Ternary-Bonsai-2-27B PTQ1 (all ~100-120 tok/s decode on an H20 except the GSQ one at ~47).
Nothing in the tuning is model-specific.

**The 16 GB configuration to try first:** `Ternary-Bonsai-2.5-27B-PTQ1` (5.54 GiB of weights) with
`--kv-capacity 262144 --kv-dtype rk4v4` (a 4.56 GiB pool) — about 10.1 GiB total — ran 60 turns to a
257,101-token prompt and answered a fact from turn one on **every** turn, at ~10 s and ~47 tok/s per
turn.

## 5. What the knobs do when it goes wrong

| Symptom | Cause | Fix |
|---|---|---|
| `HTTP 400 context_length_exceeded` | prompt + output reserve more pages than the pool | raise `--kv-capacity`, or lower `--max-context` to the pool |
| `request needs more device KV than the pool can give at this moment` | pool too small for working set + previous view + new view | raise `--kv-capacity`, or lower the working set; the request is refused and the server keeps serving |
| `KV coverage exceeds active entitlement` | a compacted view with no growth room | raise `--kv-capacity` (the growth window is taken at swap time) |
| TTFT climbs every turn, cache flat | shared-prefix catalog full | `--max-shared-prefixes` ≥ turns kept |
| `kv recall: boundary ... refused` | the selection would produce a view the frontier cannot describe | harmless: that turn serves uncompacted |
| Host memory keeps growing | extents for kept turns | lower `--max-shared-prefixes` or the working set |

`NINFER_KV_RECALL_PAGES`-style knobs and the K/publish tracers (`NINFER_KV_TRACE_K`,
`NINFER_KV_TRACE_PUBLISH`) exist for diagnosis; they are not needed to run.

## 6. What to send me from the 5060 Ti

1. The three startup lines above.
2. The full output of the session driver.
3. `nvidia-smi` peak memory during the run.
4. If something fails, the last 50 lines of the server log — the recall messages name the page and
   the condition.

## 7. Known limits

- **No mid-prefill compaction.** A cold prompt larger than about 90 % of the pool is refused;
  multi-turn sessions work because a turn only prefills its suffix. Measured: a 45,891-token prompt is
  served on a 49,152-token pool.
- **One lane per process** for now: concurrency with paging is not exercised beyond the catalog.
- **Quality is unmeasured on real content.** The acceptance driver proves retrieval of a planted
  fact; needle sweeps and verbatim quoting are still to be run.
