# Qwen4: concurrent requests produce a different continuation than the same requests run serially

Status: **open, reproduced, not yet explained.** Written 2026-12-10 for a cold start.
Branch `analysis/qwen4-35b-a3b`, first observed at commit `cf33305`.

---

## 1. What happens

Three different requests are sent to `ninfer-serve` and each is compared against the same request
run alone. Greedy sampling, so the continuation is an argmax path and should be a pure function of
the prompt.

| lane (slot) | serial vs concurrent |
|---|---|
| 0 | **identical** |
| 1 | differs at character 74 of 160 - `"...capital of Japan?"` vs `"...capital of Japan."` |
| 2 | differs at character 13 of 165 - different wording, and ends shorter (76 vs 165 chars) |

Serial **replay** of the same request twice is byte-identical, so the single-request path is
deterministic. Only the batched path differs.

## 2. Why this is not the indexer route, and not the recent capture work

The same three requests were run against **`--qsa-dense`**, which never touches the indexer, never
runs a pool selection, and never enters `sparse_attention`:

| route | lane 0 | lane 1 | lane 2 |
|---|---|---|---|
| sparse (default, captured) | identical | differs at 74 | differs at 13 |
| dense (`--qsa-dense`) | identical | differs at 74 | differs at 13 |

The divergence is **character-for-character identical on both routes** - same first differing
offset, same lengths, same text. A defect in the indexer, the pool selection, the split-K partials
or the graph capture cannot produce that, because none of those execute on the dense route. The two
routes only share the batch machinery, so that is where it lives.

This matters because the last few commits (`f0a57bf`, `cf33305`) made the indexer route
capture-eligible and changed how it obtains scratch memory. Those changes are **not** the cause:
the dense route predates them and shows the same behaviour.

One real bug *was* found and fixed during that work and is worth knowing about, because it produced
the same symptom: the per-step pool count was uploaded through a single process-wide pinned buffer,
so two lanes writing it and then each copying it would upload whichever write landed last. That is
now per sequence (`cf33305`). The divergence described here survived that fix.

## 3. Exact reproduction

Server, three lanes, greedy, 48 output tokens:

```bash
export LD_LIBRARY_PATH=/workspaces/tools/ffmpeg/lib
./build-verify/apps/ninfer-serve /tmp/qwen4-models/qwen4_35b_a3b_q4e_q8.ninfer \
  --max-context 8192 --port 8099 --host 127.0.0.1 --kv-dtype bf16 \
  --max-concurrency 3 --greedy --default-max-tokens 48
```

The three prompts used (`/tmp/req_{a,b,c}.json`, all `model: "qwen4-35b-a3b"`, `max_tokens: 40`):

```
a: "List three prime numbers, comma separated."
b: "What is the capital of Japan?"
c: "Name two colors, comma separated."
```

Serial reference, then the same three fired concurrently:

```bash
R(){ curl -s -m 900 http://127.0.0.1:8099/v1/chat/completions \
      -H 'Content-Type: application/json' -d @$1 > $2; }
for f in a b c; do R /tmp/req_$f.json /tmp/serial_$f.json; done
for f in a b c; do R /tmp/req_$f.json /tmp/conc_$f.json & done; wait
```

Compare `choices[0].message.reasoning_content` + `.content` (this model answers in the reasoning
channel, `content` is empty).

**With `--max-concurrency 2` the same thing happens**: sending only `b` and `c` together gives
`b` identical in length but different text, and `c` 161 vs 165 characters. So it is not specific to
three lanes.

## 4. What is already ruled out

| Ruled out | Evidence |
|---|---|
| Indexer / pool selection / sparse attention | `--qsa-dense` diverges identically (§2) |
| The capture work in `f0a57bf` / `cf33305` | dense route predates it and diverges identically |
| Data race / nondeterministic memory | serial replay is stable; the concurrent outputs are reproducible |
| Greedy sampling randomness | `--greedy` forces temperature 0 and the server was started with `--greedy` |
| Lane 0 being special | lane 0 is identical in the 3-lane run, but with 2 lanes **both** differ |
| The per-step pinned upload buffer | fixed in `cf33305`; divergence unchanged |

## 5. What the divergence looks like

Lane 1 (`b`) is a single punctuation flip at a plausible argmax margin - the kind of change a small
logit difference produces. Lane 2 (`c`) is a different sentence, which means the difference there is
larger at some earlier token, or a whole branch was taken differently.

So the batched path produces *slightly different logits*, not garbage. The likely shape is a
reduction whose order or grouping changes with the batch, or a per-lane state that the batched path
advances differently, rather than anything structurally broken.

## 6. Where I would look next

Ordered by how much I would expect each to explain, with the check that would confirm or kill it:

1. **GDN / linear-attention state under a batch.** Qwen4 has a GDN layer at 3 of every 4 layers
   (`attention.recurrent_layers`), and its state is a recurrence: a batched update that groups the
   lanes differently from the single-lane path perturbs every later token. *Check:* dump the GDN
   state after each step for one lane alone and the same lane batched, and compare.
2. **Batch attention threading.** `causal_softmax_attention` takes `[width, batch]` and a per-lane
   `valid_columns`; if the block layout or the softmax reduction differs between `batch == 1` and
   `batch > 1`, the logits move slightly. *Check:* run batch 1 vs batch 2 with the same seed and
   compare `logits` for lane 0 directly (they should be identical; the reproduction says they are
   not, since lane 1 differs).
3. **PLE n-gram planes.** PLE is host-resident and per-lane; a batched gather that advances the
   per-lane planes differently would change the embedding. *Check:* `--no-prefix-reuse` and a run
   with the PLE layers disabled, if a switch exists.
4. **The `valid_columns` / envelope values under a batch.** `maximum_frontier + 1` is computed from
   the widest lane and applied to all lanes as the causal envelope; a lane whose frontier is smaller
   is supposed to be masked, and if that mask is off by anything, that lane sees a slightly different
   window. *Check:* print `envelope` and `valid_columns` per lane in a 2-lane run against the 1-lane
   values.

**The decisive experiment has been run.** Sending the *same* prompt twice concurrently, so that both
lanes carry identical input:

```
serial  (batch 1): "The user is asking a simple factual question: what is the capital of Japan? ..."
lane A  (batch 2): "The user is asking a simple factual question: what is the capital of Japan. ..."
lane B  (batch 2): "The user is asking a simple factual question: what is the capital of Japan. ..."

lane A == lane B          SAME     <- no lane crosses into another
lane A == serial          DIFFER
lane B == serial          DIFFER
```

So this is **not** a lane-index leak and **not** cross-lane contamination: two lanes with identical
input agree with each other exactly, and both disagree with the same request run alone. The batched
computation is deterministic, but it is a *different* computation from the single-request one.

That rules out everything in §4 plus lane mixing, and leaves one family of causes: a reduction or a
per-lane state update whose order or grouping depends on the batch size. The `?` vs `.` flip at
character 74 is the signature of a small logit difference crossing an argmax tie, which is what a
changed floating-point reduction order produces.

This is the known "batch invariance" class of problem: a request's greedy answer must not depend on
what else shares the batch, and most serving stacks do not preserve it because their reductions are
grouped by the actual batch shape. Fixing it means making the batched reduction order match the
single-request one - a fixed split or a fixed summation order per row - not merely masking lanes.

**Where that lands in this engine, concretely.** The paths that group by batch and reduce:

* `causal_softmax_attention` - its per-row max and sum, if the block layout changes with `batch > 1`;
* the GDN recurrence - its state update, per lane but possibly vectorised across lanes;
* the PLE n-gram gather - per lane, but batched into one launch;
* the LM head / sampling reduction - `argmax` over rows that may be split differently.

A cheap way to localise: run the same prompt twice concurrently with `--kv-dtype bf16` but with the
shortest possible output (`--default-max-tokens 2`). The first token that differs tells you which
stage diverged, and if the **first** token already differs then it is the prefill, not the decode
recurrence.

## 7. Notes for whoever picks this up

- The engine's own claim is that greedy output does not depend on what else is in the batch. That is
  the contract being violated here, and it matters for serving: a user's answer would depend on
  traffic.
- Measurement noise on this box is large, but this particular comparison is not a timing
  measurement - it is exact string equality, so the evidence is solid.
- The serving path defaults to `--max-concurrency` sized from the device state slots; the runs above
  forced 2 and 3 explicitly.