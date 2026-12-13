# Qwen4: concurrent requests produce a different continuation than the same requests run serially

Status: **open, reproduced on two hosts, two root causes identified, one fixed.** Written
2026-12-10 for a cold start; updated 2026-12-10 with the Windows/sm_89 reproduction and the stage
attribution. Branch `analysis/qwen4-35b-a3b`, first observed at commit `cf33305`.

## Latest finding (2026-12-12, newest first)

The sections before "Resume here" are the most recent; the chronological record follows after it. Read them in
this order:

1. **this section** - the best design for the MoE fix, which trades nothing;
2. `Decision needed` - the trade the current fix makes;
3. `Resume here` - the state of the investigation and the measurements that can be trusted.

### Option 3 is out as stated, and a variant of it is the best remaining choice

`sparse_moe_decode` is single-token by design, not by an accident of the plan name:

```cpp
struct SparseMoeDecodeWorkspace {
    Tensor ids;           // alloc(DType::I32, {8}, 16) - the top-8 experts of ONE token
    Tensor alpha;         // {8}
    Tensor scratch;       // "D1 uses the first 257 values as scores. D3 then reuses the same lifetime for
                          //  [9,512] natural FP32 SwiGLU results consumed by D4."
};
```

There is no token dimension anywhere in that workspace, so the batched path cannot use that kernel. Option 3 as
written is dead.

The variant that remains is better than the other two: **keep `sparse_moe_decode` for a single token and replay
it per column for a short batch.** Then

* a solo request keeps the dedicated kernel - no decode cost, which is the path that matters most;
* a batch of two runs the same per-token arithmetic twice rather than the `small_t` kernel once, so the two
  agree **by construction** rather than by tuning;
* the cost is one extra launch per extra lane, paid only when requests are concurrent.

That needs the decode launcher to accept a one-column slice of `x` and of the destination. If those slices are
strided rather than contiguous, the kernel has to be told the stride; that is the whole question, and it is a
small one to answer by reading the kernel's indexing.

### So the decision is now between two concrete designs

| design | solo decode | concurrent decode | invariance |
|---|---|---|---|
| `kSparseMoeSmallTMin = 1` (current) | `small_t` - **unmeasured cost** | `small_t` | holds |
| `decode` per column for a short batch | `decode` - unchanged | N launches | holds by construction |

The second is preferred unless the per-column replay turns out to be much slower under concurrency than
`small_t` is; both are measurable with the same `pure_decode` bench.

### That loop is only correct for one column - the routing change fails

The three-step change was implemented as described (a `decode_round` hint set from `Phase::Verify`, and the
wrapper sending decode rounds into the per-column loop with `kSparseMoeSmallTMin` back at 2). The decode speed
came back - **102.4, 102.6 tok/s** against 98.3 with the one-token patch and 102.9-103.1 before any fix - and the
**invariance broke**:

```
TOKENS=16   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
TOKENS=17   same
```

With that routing, a solo decode takes the decode kernel on a one-column tensor and a batch takes it on
`slice(1, token, 1)` of a two-column tensor. The two disagree, and both lanes of the batch agree with each other -
which is exactly what a **strided view** produces: the kernel indexes `x[group * kGroupK + lane]` assuming the
column is contiguous, and a slice of a `[hidden, 2]` tensor is not. So the existing loop is only correct when
`tokens == 1`, which is why short batches have always gone to `small_t`.

**The per-column replay therefore needs a gather**, not a routing change: copy each column into a contiguous
scratch, run the decode kernel on that, and scatter the destination column back. That is real work, and the
"three lines" claim in the previous section was wrong - the change was reverted and the tree rebuilt with
`kSparseMoeSmallTMin = 1`, which is the configuration that holds invariance at a measured 4.7%.

### What that leaves as the honest options

| option | state |
|---|---|
| `kSparseMoeSmallTMin = 1` (current, pushed) | invariance holds, single-request decode 4.7% slower |
| per-column replay with a gather | recovers the speed, needs gather/scatter code, unmeasured |
| leave it divergent | restores 4.7%, keeps the defect |

The middle option is a contained piece of work with a clear shape (two small copies per lane per layer) and the
harness to verify it in one run; it is the right next task, and it is no longer a one-liner.

### The per-column replay already exists - it needs a phase flag, not new code

`sparse_moe`'s decode branch already replays per column:

```cpp
const detail::SparseMoeDecodePlan plan = detail::resolve_sparse_moe_decode_plan(...);
for (std::int32_t token = 0; token < tokens; ++token) {
    const Tensor x_column     = x.slice(1, token, 1);
    Tensor destination_column = destination.slice(1, token, 1);
    detail::sparse_moe_decode_launch(x_column, weights, destination_column, plan, views, stream);
}
```

So the design recorded above as "unimplemented" is in fact a matter of **routing short batches into this
already-written loop** instead of into `small_t`. Disabling `small_t` entirely (`kSparseMoeSmallTMin = 47`)
proves the loop handles a batch, and breaks something else:

```
engine ready | qwen4-35b-a3b
error: text/layers/0 prefill columns=26: arena allocation must be nonzero
```

The MoE op cannot tell a **prefill of a 26-token prompt** from a **decode of a 26-lane batch** - both call it with
`tokens == 26` - so a threshold on the token count cannot express "batches replay per column, prefills keep
`small_t`". The constant was restored to 1 and the tree rebuilt and re-verified: 98.3 tok/s, invariance holds.

### The change that would recover the 4.7%, in three steps

1. add `bool decode_round` to `ops::SparseMoeHints`;
2. set it in `mlp_tail` from the phase it already receives (`ph`), which is the only place that knows;
3. in the wrapper choose: `decode_round && tokens <= some_max` → the per-column decode loop; otherwise the
   existing prefill/small-t/decode selection.

That keeps prefill on `small_t` (where its throughput was tuned), gives every decode round - one lane or many -
the same per-token kernel, and costs one extra launch per lane only under concurrency. It is a contained change
with a measurable payoff, and it is the last item on this objective that changes what users get.

### A second Engine in-process is not an option either

The obvious way to get the missing observable without touching the Engine API is to score both continuations
with a second `ninfer::Engine` inside the same process. That does not work: the harness loads one copy of the
35B-model weights, and constructing another loads a second copy, which runs out of memory before printing
anything. The run produced no output at all, which is how the failure announced itself.

So the logprob has to come from the engine that is already running - a field on the generated delta, or a debug
hook that returns the last round's top-k logits - and not from a side engine. The probe was reverted.

That closes the cheap routes to the second cause. What remains for it is the API addition described above, which
is a small piece of work with a clear shape:

* the sampler already computes the distribution to pick a token from;
* recording the chosen token's logprob (and optionally the top-k) alongside each emitted id is a few lines;
* then the harness compares solo and batched step by step, which localises the second cause immediately.

### The second cause is deterministic, and the instrument it needs does not exist yet

At seventeen tokens, on the fixed build:

```
solo-twice@17   solo 1 == solo 2: yes
pair@17 run 1   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
pair@17 run 2   same
pair@17 run 3   same
```

So it is not a race: the engine is deterministic at that length, the pair is deterministic, and the two differ
from each other. A deterministic difference that leaves sixteen tokens identical and moves the seventeenth means
the *numbers* differ from early on and only then cross an argmax - which is the same shape as the first cause,
one size smaller.

Finding it needs a numeric observable per step, and the Engine does not expose one: `score_tokens` returns
log p(tokens[i] | tokens[0..i)) for a prefix **scored alone**, so it can describe a solo run's distribution but
not a batched round's. Comparing the two requires the generated distribution of a batched round.

**That is a small API gap, not an investigation blocker**: a logprob (or top-k logit) field on the streamed
delta would let a harness compare, step by step, the distribution a solo round and a batched round produce for
the same prefix. Every remaining question in this note reduces to that comparison, and the same field would be
useful to users who want to see model confidence.

### Concrete next steps, in priority order

1. **Measure the per-column replay design** and, if it holds, take it: it recovers the 4.7% and keeps the
   invariance. It is the only outstanding item that changes what users get.
2. **Add a logprob field to the delta** (or a debug hook returning the top-k logits of the last round), then
   compare solo against batched step by step to localise the second cause.
3. Leave the seventeen-token difference documented until 2 exists: it is real, deterministic, and currently
   unobservable with the instruments in the tree.

### The cost is measured: 4.7% of single-request decode

Same binary, same prompt, 8192 context, 64 greedy tokens, two runs each, only `kSparseMoeSmallTMin` changed:

```
kSparseMoeSmallTMin = 2 (old)   102.9, 103.1 tok/s
kSparseMoeSmallTMin = 1 (fix)    98.4,  98.3 tok/s
```

**A single request decoding alone is 4.7% slower with the fix**, and with it
`lane a == lane b: yes | solo == lane a: yes | solo == lane b: yes` holds. The constant was restored to 1
afterwards and both targets rebuilt clean.

That is the whole trade in one number, and it is small enough to be a judgement call rather than a barrier:

* **4.7% of decode** buys bitwise-identical output between a solo request and the same request served beside
  another, for every request, always;
* the per-column replay design described above would cost nothing on this path, at the price of one extra
  launch per lane under concurrency - and it is still unimplemented;
* leaving the constant at 2 restores the 4.7% and restores the divergence.

So the recommendation is to keep the fix (invariance is the property that was asked for, and 4.7% is
affordable) and treat the per-column replay as the follow-up that recovers it - not as a prerequisite.

### First measurement of the cost: 98.3 tok/s with the fix

Single-request decode with `kSparseMoeSmallTMin = 1` (the fix), same prompt, 8192 context, 64 greedy tokens:

```
decode summary     decode speed    98.3 tok/s
decode summary     decode speed    98.3 tok/s
```

Stable across two runs, so this is usable as the "after" number. **The "before" number has not been taken** -
flipping the constant back to 2 needs its own build, and the attempt was made inside a shell chain whose
`grep -c` returned non-zero on a clean build and short-circuited the measurement. The constants were toggled and
restored correctly (the tree is at 1 and rebuilds clean), only the timing did not run.

The exact sequence for the next session:

```bash
F=src/ops/sparse_moe/small_t/sparse_moe_small_t.h
sed -i 's/kSparseMoeSmallTMin = 1;/kSparseMoeSmallTMin = 2;/' $F
cmake --build build-verify -j 48 --target ninfer        # ~10 min
LD_LIBRARY_PATH=/workspaces/tools/ffmpeg/lib ./build-verify/apps/ninfer \
  /tmp/qwen4-models/qwen4_35b_a3b_q4e_q8.ninfer --prompt "The capital of France is" \
  --max-context 8192 --kv-dtype bf16 --max-new 64 --greedy    # twice
# restore to 1 and rebuild both targets
```

A shell chain is the wrong way to sequence this: each step must be able to fail without skipping the rest.

## Decision needed: the MoE fix trades single-request decode speed for invariance

`kSparseMoeSmallTMin` changed from 2 to 1 so that a one-token decode runs the same MoE kernel as a short batch.
That fixed the first cause of the divergence, and it also moved the **most common path in the engine** - a
single request decoding alone - from the dedicated `sparse_moe_decode` kernel to `sparse_moe_small_t`.

That is a real trade and it has not been measured. Before this fix lands anywhere that matters, two runs of

```
python3 tools/bench/run_ninfer_bench_matrix.py ... --case pure_decode
```

(which reports `tg` token-generation throughput) are needed: one with `kSparseMoeSmallTMin = 2` and one with
`1`. If the single-request cost is material, the options are:

1. **keep the fix** and accept the decode cost - invariance for every request, always;
2. **keep the old kernel for one token** and accept that a solo request and the same request beside another
   differ, which is where this note started;
3. **make the batch path use the decode kernel** if it can take two tokens - the only option that costs
   nothing, and unexplored: `sparse_moe_decode` is one grep away from being asked.

Option 3 should be tried first. It was not tried because the MoE was found at the very end of a session, and
because the plan's name (`decode`) suggested it is single-token by design - which is the same kind of
assumption that cost sixteen candidates earlier, so it deserves a check rather than a guess.

Everything else in this note stands: the nine other fixes are unconditional wins, and the second cause (a
residual difference appearing after seventeen steps) is unrelated to this trade.

### The margin probe had the same strided-slice bug

`NINFER_PROBE_MARGIN` indexes its host copy as `host_logits[index * batch_size + lane]`, but `logits` is
`ordinary.logits.slice(1, 0, batch_size)` - a **view of a wider tensor**, whose row pitch is the parent's, not
`batch_size`. For a single-lane run that reads the wrong element for almost every vocabulary entry, which is why
the first comparison showed the argmax differing wholesale at p=25 while the tokens had agreed for sixteen steps:
the probe was comparing garbage.

Fixed to use the slice's own pitch (`logits.nb[1] / sizeof(std::uint16_t)`), which equals `batch_size` when the
slice is contiguous, so the change is a no-op where the old code happened to be right.

This is the fourth instrument fault of the investigation, and it is the same species as the other three: an
observable that silently measured something other than what it claimed. The pattern is now unmistakable - **every
one of them was found by disbelieving a result that contradicted a measurement already trusted**, never by
inspecting the probe first.

The re-run after the fix produced no lane-1 margin lines at all, so the solo/pair split had nothing to compare. That
needs a run where both lanes are present in the same round with the cache disabled - the next attempt, and a
one-command question once the harness prints which rounds carry both lanes.

### The margin instrument already exists, and the first comparison was confounded

`NINFER_PROBE_MARGIN` (added earlier for exactly this) prints, per round and per lane, the argmax token, its
margin over the runner-up, and the runner-up. It works:

```
MARGIN p=24 lane=0 arg=760 margin=3.500000 second=47122
MARGIN p=25 lane=0 arg=6511 margin=4.750000 second=1156
```

At seventeen tokens, splitting the log into the solo leg and the pair leg and comparing lane 0 by position gives
14 of 14 common positions differing - and the argmax tokens differ **wholesale** (6511 against 124540 at p=25),
which cannot be reconciled with the sixteen tokens that agree at sixteen output length. So the comparison is
confounded rather than informative: the pair's lane 0 is almost certainly resuming from the continuation the solo
leg published moments earlier, which shifts its absolute position and therefore the row it is compared against.

**That is a known trap in this note** - `allow_prefix_reuse = false` does not stop a request resuming its own
published continuation - so the margin comparison has to be run with **`NINFER_BATCH_INVARIANCE_NO_CACHE=1`** to
mean anything. That run is the next step and it is one command.

### Why this matters more than the previous attempts

The margin is the observable the whole investigation has lacked: it sees the difference **before** it changes a
token, which is the only way to tell "a small numeric difference" from "a different computation". With the cache
disabled and both legs on the same absolute positions, a per-position margin comparison answers in one run whether
the second cause exists from the first round or appears later.

### The boundary is not structural - it follows the trajectory

The window argument predicted that a one-token-longer prompt would move the disagreement one step earlier (window
57 at 33 output tokens instead of 34). It does not behave that way:

```
prompt 23 tokens   33 output tokens (window 56)   lanes agree
                   34 output tokens (window 57)   lanes disagree
prompt 24 tokens   32 output tokens (window 56)   lanes DISAGREE
                   33 output tokens (window 57)   lanes disagree
```

So the disagreement is not tied to the window size, the tile boundary or the step count. It moved **earlier** when
the prompt changed, which is what a small numeric difference does when a different trajectory happens to reach an
argmax tie sooner.

That also means the experiment was not a controlled comparison - adding a token changes the prompt's content, not
just the geometry - and the same is true of the whole 16/17 and 33/34 framing. **There is no threshold event to
find; there is a small difference present from early in the run whose visible effect depends on the trajectory.**

Which is exactly why the missing observable matters: the difference is below the token level, so only a per-step
numeric comparison of the two distributions can localise it. Every boundary hunt in this note - 13, 16, 17, 33,
34 - has been an attempt to infer a sub-token difference from where an argmax happened to flip.

### Next

Stop looking for thresholds. The one measurement that would find it is the logprob (or top-k logit) on the
generated delta, comparing a solo round and a batched round step by step. Until that exists, the honest state is:
one root cause found and fixed (the MoE dispatch), a second sub-token difference present from early in a batched
run, and no instrument in the tree that can see it.

### The lanes' inputs are consistent, so it is not binding

`NINFER_PROBE_INPUTS=1` at 34 tokens captures 67 rounds, and in **every one of them** `lane0.position -
lane1.position == 1` - sixty-seven for sixty-seven, from the first two-lane round to the last. The envelope is
identical for both lanes by construction. So neither lane is being handed the other's position, envelope or (by
the same probe) KV row, and the disagreement between lanes is not an input binding bug of the kind the nine
fixed defects were.

That removes the cheap explanation and leaves two, both about state rather than inputs:

1. **one lane's persisted state gets corrupted** at some round and the other's does not, so from then on they
   compute from different histories - the state probe (`NINFER_PROBE_STATE`) would show it, but its hashes are not
   comparable across slots as it stands;
2. **a tile boundary**: thirty-three output tokens from a 23-token prompt is a window of 56 keys and thirty-four
   is 57. `56 = 7 x 8` and `57` is the first window needing an eighth tile of eight. The SmallT kernels are
   templated on `TokenTile` and the profile is chosen from the query width, so a window crossing a whole-tile
   boundary is exactly where a masking or tail-handling difference could appear - and it would appear for both
   lanes at the same round, which is what the data shows.

The second is testable without new instrumentation: run the same comparison at a prompt length that shifts the
boundary (e.g. a 24-token prompt with 33 and 34 output tokens) and see whether the divergence follows the window
size or the step count. If it follows the window, the tile boundary is the answer.

### The boundary is exact: 33 tokens the lanes agree, 34 they do not

```
TOKENS=32   lane a == lane b: yes
TOKENS=33   lane a == lane b: yes   <- last agreeing length
TOKENS=34   lane a == lane b: NO    <- first disagreeing length
TOKENS=36, 38, 40   lane a == lane b: NO
```

Thirty-three output tokens from a 23-token prompt is absolute position 56, and thirty-four is 57. Nothing in the
code has a boundary at 56 or 57 that this investigation has found - no page (64), no PLE ring (32), no split
tile that was checked. So the number itself is not yet explained, and it should not be guessed at.

What matters is that this is a **different kind of failure** from everything before it. Until now the two lanes
always agreed with each other and disagreed with the solo run - a property of the batch. From thirty-four tokens
the two lanes **disagree with each other**, which cannot be explained by "a kernel's arithmetic follows the column
count", because both lanes share the same columns. Something is being shared, ordered, or consumed between lanes
in a way that makes one lane's result depend on the other's progress.

### The experiment this enables, which needs no solo run

Two lanes in one round are already an A/B pair: same code, same batch, same shapes, different data. So the next
measurement is not solo-versus-batched but **lane-a-versus-lane-b inside round 34**:

* print both lanes' `positions`, `valid`, envelope and KV rows for that round (the `NINFER_PROBE_INPUTS` probe
  already prints all four);
* if the inputs are consistent with each lane's own history, the difference is in a shared buffer or in the order
  the two lanes' kernels are issued;
* if one lane's inputs are the other's, it is an indexing or slot binding bug, which the nine already-fixed
  defects were all instances of.

That is a single run with a probe that exists, and it is where the next session should start.

## The fix does not reach the original symptom: forty tokens still diverges

The report that started this was run at `--default-max-tokens 40`. On the fixed build:

```
TOKENS=24   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
TOKENS=32   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
TOKENS=40   lane a == lane b: NO  | solo == lane a: NO | solo == lane b: NO
```

So the MoE fix buys invariance up to sixteen tokens and **does not fix the case the objective is about**. That has
to be the headline rather than the verification matrix: the matrix is real, but it describes a shorter
continuation than the one that was reported.

At forty tokens something new also appears: **the two lanes no longer agree with each other** (`lane a == lane b:
NO`), which they did at every length up to thirty-two. Two requests in the same batch producing different text
from each other is a different and more actionable signal than "differs from solo" - it says something in the
round is ordered or shared between lanes, not merely that a kernel's arithmetic depends on the column count.

### What to do next

1. Bisect 33..39 to find exactly where the lanes stop agreeing with each other; that boundary is a new phenomenon
   and likely a different cause from the seventeen-token one.
2. The per-step numeric observable (logprobs on the delta) that the second cause needs would also serve this: two
   lanes disagreeing is a comparison of two distributions in the same round.
3. Do not describe the objective as met: it is met for short continuations and unmet for the reported one.

## Verification matrix for the fix (2026-12-12)

Every row run against the build with `kSparseMoeSmallTMin = 1`:

| configuration | result |
|---|---|
| `TOKENS=4` | lane a == lane b: yes, solo == both: yes |
| `TOKENS=8` | yes, yes |
| `TOKENS=12` | yes, yes |
| `TOKENS=16` | yes, yes |
| `TOKENS=16 THIRD=1` (three requests) | yes, yes |
| `TOKENS=16 DISTINCT=1` (two prompts) | lane a != lane b (correct - different prompts), **each matches its own solo** |
| `TOKENS=16 NO_CACHE=1` | yes, yes |
| `TOKENS=16 DENSE=1` | yes, yes |
| `TOKENS=16 NO_GRAPH=1` | yes, yes |

That is the claim the objective asked for, holding across request counts, cache settings, attention routes and
graph capture: **a request's greedy continuation no longer depends on what else shares its batch**, for
continuations of sixteen tokens or fewer.

Two things it does not cover, both recorded above with their measurements:

* from seventeen tokens a second, deterministic difference remains (sixteen tokens identical, the seventeenth
  not) - locating it needs a per-step numeric observable the Engine does not expose yet;
* the fix costs 4.7% of single-request decode (98.3 against 102.9-103.1 tok/s), and recovering that needs
  per-column replay with a gather, since the existing decode loop is only correct for one column.

## Resume here (2026-12-12) - read this first

### Where this stands after a full day

**Status: open, and now characterised.** Sixteen candidate causes have been excluded by measurement, nine
real defects have been found and fixed along the way, and the conclusion is that this is a design property
rather than a missing line:

> A batch of one and a batch of two do not compute identical arithmetic. For the lane that moves, every input
> to the attention block - position, KV block-table row, envelope, the residual entering the block - has been
> compared against its solo run and is **identical**, while the output differs.

### What to do next, in order

1. **Do not resume the line-level search.** Sixteen exclusions with identical inputs is the evidence for that,
   and the reasoning behind each one is in this note with the measurement that produced it.
2. **If invariance is required, treat it as a project**, not a fix: hold the decode kernels' shapes and
   reduction orders fixed across batch sizes (Strata does this by construction with fixed-width masked tiles
   and a compile-time selection width) and add the column-by-column oracle test that does not exist today.
   That test would have caught all nine defects found here.
3. **Document the property** where users will meet it: a greedy continuation can differ between a solo
   request and the same request served beside another. Reproducibility under concurrency, not correctness of
   any single response.

### The measurements you can trust

* `tests/models/qwen4_moe/test_engine_batch_invariance.cpp` - in-process, seconds per run, no HTTP, no
  cancellation. Knobs: `NINFER_BATCH_INVARIANCE_ARTIFACT` (required), `_TOKENS`, `_DENSE`, `_DISTINCT`,
  `_SAME_LENGTH`, `_DELAY_MS`, `_THIRD`, `_NO_REUSE`, `_NO_CACHE`, `_NO_GRAPH`, `_SOLO_TWICE`.
* `_SOLO_TWICE=1` is the determinism control: two single-request runs agree, so the batch difference is real.
* The serving path **cannot** carry diagnostics - turning the probe switches on cancels every request - so
  all engine-level conclusions come from the in-process harness.

### The probes, and the three faults they had

`NINFER_PROBE_LAYER` prints one hash per column per block, `_STATE` the per-lane state slot, `_INPUTS` the
per-lane position/valid/envelope. Each of these bit this investigation once:

1. a harness comparing three **empty** responses and reporting SAME;
2. columns counted from `ne[1]` (width) instead of `ne[1] * ne[2]` (width x batch), so a batch of two hashed
   as one column and produced a false bisection;
3. **copies made without synchronising `ctx_.stream`**, so a hash described a buffer at an arbitrary moment;
   this one silently invalidated a dozen rounds of per-block attribution.

Check the instrument before trusting it: print the counts and positions it used and confirm they are the ones
expected.

### The nine defects fixed (all pushed)

PLE staging slice constant 0; batch PLE never unstaged; `copy_tail` into the forked-from image; `Ordinary`
settle without copying; fork sites never copying payload; the process-wide pinned step buffer; the sparse
attention KV block table indexed by column zero; the attention envelope's minimum taken from the batch
maximum; the batched KV append writing every lane through lane 0's pages at `positions[0] + token`.

Every one is the same assumption - *all columns of a round belong to one sequence* - which is false for a
batch of requests and is why they were invisible to tests that only ever batch one sequence.

---

## Resume here (2026-12-11)

### The harness produced false "SAME" results (fixed 2026-12-11)

Two earlier runs reported that the pair agreed on all three comparisons. They did not: the server had
cancelled every request, and a cancelled response is a well-formed JSON with an empty continuation, so
three empty strings compare equal.

```
{"choices":[{"finish_reason":"stop",...,"message":{"content":"",...}}], "timings":{"predicted_n":0}}
INFO req#1 done | cancelled | prompt 29 | output 0 | cache 0 (0.0%) | TTFT 680 us
```

The harness is now `tools/bench/qwen4-identical-pair.sh`, and it **refuses to compare** unless all three
continuations are non-empty, printing `INVALID (empty response: a/b/c)` instead. Any earlier result in
this note that was not length-checked should be re-read with that in mind - the ones quoted with
`len 160/160/160` are sound.

With the guard in place, three runs at `--default-max-tokens 40`:

```
v1: len 160/160/160 | lane1==lane2 DIFFER | serial==lane1 SAME | serial==lane2 DIFFER
v2: len 160/160/160 | lane1==lane2 DIFFER | serial==lane1 SAME | serial==lane2 DIFFER
v3: len 160/160/160 | lane1==lane2 DIFFER | serial==lane1 SAME | serial==lane2 DIFFER
```

Stable, and lane 1 is the one that matches serial here - three for three, against the 2:1 alternation
seen with a different token cap, which is worth keeping in mind before attributing anything to a lane
index.

### The reproduction is stable, the lane that diverges is not (measured 3x)

The same pair run three times back to back:

```
r1: lane1==lane2 DIFFER | serial==lane1 DIFFER | serial==lane2 SAME
r2: lane1==lane2 DIFFER | serial==lane1 SAME   | serial==lane2 DIFFER
r3: lane1==lane2 DIFFER | serial==lane1 DIFFER | serial==lane2 SAME
```

Every run reproduces the defect - the two lanes never agree - but **the lane that matches the serial
result alternates**, 2 runs to 1. So exactly one lane always agrees with a solo request and the other
never does, and which lane that is depends on scheduling.

That is the strongest confirmation of the §21m reading yet: whichever lane takes the **private
continuation** reproduces the solo run exactly, and whichever takes the **shared prefix catalogue**
does not. It also means every earlier statement of the form "lane B is the wrong one" was an artefact of
a single run - the correct statement is "the shared-prefix lane is the wrong one, whichever it is".

Practical consequence for the next measurement: **attribute by resume path, not by lane index**, and run
the pair several times before concluding anything.

### Reframed: the two lanes are at the same positions and differ from block 0 (measured 2026-12-11)

With the probe carrying each column's position, the alignment finally works, and what it shows is not
what the token sweep suggested:

```
pos=23 col=0: first_diff_layer=0  n_diff=39
pos=23 col=1: first_diff_layer=0  n_diff=39
pos=24 col=0: first_diff_layer=0  n_diff=39
pos=25..34  : first_diff_layer=1  n_diff=34..39
```

Three things fall out.

1. **The pair's very first decode round is already a batch of two** - there is a `pos=23 col=1`, so both
   lanes share position 23 - and it differs from the solo run's first round **after the first block**.
   Nothing about "the round where the second request joins" is special; the second request was there
   from the start.
2. The token sweep was misleading: tokens agree for twelve steps only because the difference is tiny,
   and it crosses an argmax at thirteen. The *numeric* divergence is present at essentially every
   position and every layer, including ones whose tokens still match.
3. **CUDA Graphs are cleared**: `use_cuda_graph = false` gives the same
   `lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO`, so a different captured profile is
   not what separates batch one from batch two.

So the defect is the textbook batch-invariance problem after all - **a batch of two computes slightly
different arithmetic from a batch of one, from the first block onwards** - and the earlier hunt for a
structural discontinuity at a particular round was chasing the symptom.

### ROOT CAUSE FOUND AND FIXED: the MoE dispatches on the token count

`src/ops/sparse_moe/small_t/sparse_moe_small_t.h`:

```cpp
inline constexpr std::int32_t kSparseMoeSmallTMin = 2;
inline constexpr std::int32_t kSparseMoeSmallTMax = 46;
inline bool sparse_moe_uses_small_t(int tokens) { return tokens >= 2 && tokens <= 46; }
```

So a decode of **one** token ran `sparse_moe_decode` and a decode of **two** ran `sparse_moe_small_t` - two
different kernels for the same per-token mathematics, in **every block's MLP**. A token's expert outputs were
accumulated in a different order depending on how many other tokens shared its round.

Setting the minimum to 1 - one line - makes solo and batched agree:

```
TOKENS=13            lane a == lane b: yes | solo == lane a: yes | solo == lane b: yes
TOKENS=16            lane a == lane b: yes | solo == lane a: yes | solo == lane b: yes
TOKENS=16 THIRD=1    lane a == lane b: yes | solo == lane a: yes | solo == lane b: yes
TOKENS=16 NO_CACHE=1 lane a == lane b: yes | solo == lane a: yes | solo == lane b: yes
TOKENS=16 DENSE=1    lane a == lane b: yes | solo == lane a: yes | solo == lane b: yes
TOKENS=16 DISTINCT=1 lane a == lane b: NO  | solo == lane a: yes | solo == lane b: yes   (expected: prompts differ)
```

The `DISTINCT` row is correct behaviour, not a failure: two different prompts produce different text, and each
lane reproduces **its own** solo run exactly.

This is the answer the whole investigation was looking for, and it is the same class as the other nine defects:
a choice keyed on the batch that changes the arithmetic rather than just the schedule. It was invisible for the
same reason - nothing tests `tokens == 1` against `tokens == 2` for this op.

### MultiBatch is not it either

A single lane was forced through the `MultiBatch` instantiation - the last thing in a decode round that is
chosen purely by the batch size, and a different compilation rather than a different index:

```
TOKENS=17   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
TOKENS=32   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

Unchanged, reverted. Nineteenth candidate.

### Where the second cause is not

Everything in a decode round that is chosen by the number of requests has now been equalised or excluded:

| choice | how it was excluded |
|---|---|
| MoE kernel (`small_t` vs `decode`) | **fixed - this was the first cause** |
| attention `Masked` instantiation | omitted `valid` on the batched side |
| attention `MultiBatch` instantiation | forced on a single lane |
| sparse vs dense attention route | `--qsa-dense` on both sides |
| Q5 GDN projection schedule | routed a single token through `split4` |
| split count, tile window, row index | measured or fixed |
| context cache, fork, frontiers, state slots | disabled or compared |

So the second difference is not a compile-time or branch-time choice keyed on the batch. What is left is a
kernel whose **runtime** behaviour depends on the number of columns - the one thing that cannot be equalised by
a switch, and the reason the honest question is now whether bitwise invariance is attainable at all in this
engine without fixing every decode kernel's shape.

### Recommendation, unchanged and now better supported

The first cause is fixed and worth having: five configurations that diverged now agree. The second is a
residual difference that only shows after seventeen steps, and the evidence says it lives in runtime
column-count-dependent behaviour spread across the decode path rather than in one dispatch.

If invariance is required, the project is: **fix the decode kernels' shapes** (pad to a fixed column count,
mask the tail) and add the column-by-column oracle test. That is what Strata does by construction, and it is
the only path that does not consist of chasing one `kSomethingMin` at a time.

### A schedule trace, and what it shows

`NINFER_TRACE_SCHEDULE=1` now prints the choice at the two dispatches that take a token count - the MoE and
the GDN input projection - and for a run of seventeen tokens it prints:

```
720  [sched] moe tokens=1  small_t=1     (the solo run)
600  [sched] moe tokens=2  small_t=1     (the pair)
120  [sched] moe tokens=23 small_t=1     (both prefills)
```

**The MoE now takes `small_t` for one token as well**, which confirms the fix is doing what it was meant to and
that no MoE dispatch differs between the runs. The GDN projection's traced overload never fired, so this
artifact reaches a different entry point there and that part of the trace is still missing.

### The one instantiation difference left: `MultiBatch`

With the MoE equalised and the GDN projection unmeasured, the remaining difference in a decode round is the
attention kernel's **`MultiBatch` template parameter**: `causal_attention_small_t_launch_for` selects
`<MultiBatch=false>` when `invocation.batch_size == 1` and `<MultiBatch=true>` otherwise. That is not an
indexing detail like `Masked` (which was tested by omitting `valid` and changed nothing) - it is a different
compilation of the same algorithm, chosen purely by how many requests share the round.

That is the same shape as `kSparseMoeSmallTMin`: a compile-time choice keyed on the batch. It cannot be
neutralised by a flag, because supporting `batch_size == 1` through the `MultiBatch` instantiation means
launching with a batch of one in the multibatch path - one column occupied, which the kernel already handles
for a partial tile.

### Next

Extend the GDN projection trace to the combined overload this artifact actually uses, and add the attention's
`MultiBatch` choice to the trace. Then either make a single-lane decode take the `MultiBatch` instantiation, or
show that both instantiations produce identical results for a one-column tile - the latter is cheaper and, if
it fails, localises the second cause exactly.

### The Q5 GDN projection's single-token branch is not it either

Its shape matched the MoE exactly - `x.ne[1] == 1` ran a dedicated GEMV while `<= 6` ran `split4_exact` - so a
single token was routed through `split4<1>` (extending the guard from `[2,6]` to `[1,6]`). Built, and:

```
TOKENS=17   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
TOKENS=32   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

Unchanged, and reverted - a single-token Q5 GDN projection now behaves like a two-token one and the divergence
does not care, which means either this model's GDN input projection is not Q5 (the artifact is q4/q8; only the
Q5 branch was extended) or the difference is not there.

### What the MoE result does and does not say

The MoE fix is solid: five configurations that diverged before now agree, and one that should differ
(`DISTINCT`) still does in the right way. So **the first cause is genuinely closed**. What remains begins at
the seventeenth step, is unaffected by the cache, by routing, by the Q5 GDN branch, and by every structural
candidate tried - which is the same shape of evidence that preceded the MoE find, and the same method should
find it: enumerate the dispatches, and check which ones this artifact's qtypes actually reach.

The next thing to do is not a fix but a **trace**: print the schedule chosen for every op in one decode round
(`tokens`, qtype, chosen kernel) for a solo round and a batched round, and diff the two lists. The MoE one
would have appeared immediately; whatever differs now will too.

### The method that worked: enumerate the dispatches that read the token count

`kSparseMoeSmallTMin` was found by grepping for thresholds, not by looking at a kernel, so the same sweep is
the right way to find the second cause. Every place in `src/ops` that branches on a single token:

```
attn_input_proj/bf16/bf16_attn_input_plan.cpp:8        if (x.ne[1] == 1)
attn_input_proj/fp8/fp8_attn_input_plan.cpp:29         if (x.ne[1] == 1)
attn_input_proj/q4_q5/q4_q5_attn_input_small_t.cu:262  if (x.ne[1] == 1)
gdn_input_proj/fp8/fp8_gdn_conv_fused.cu:120           if (x.ne[1] == 1)
gdn_input_proj/fp8/fp8_gdn_input_plan.cpp:41           if (x.ne[1] == 1)
gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_plan.cpp:39    if (tokens == 1) DecodeFusedA16
gdn_input_proj/q4_q5/q4_q5_gdn_input_independent.cu:263 if (x.ne[1] == 1)
linear/bf16/shapes/n14336_k5120.cu:29                  if (tokens == 1) gemv
linear/bf16/shapes/n5120_k6144.cu:33                   if (tokens == 1) gemv
linear/fp8/shapes/n14336_k5120.cu:21                   if (tokens == 1) gemv
```

The GDN input projection is the most promising of these: it runs in **three of the four layers**, it fuses the
convolution and the projection, and a one-token decode selects a decode-specific schedule
(`DecodeFusedA16` in the nvfp4 plan, a separate branch in the fp8 plan). That is the same shape of choice that
produced the MoE defect, and it would explain why a smaller residual difference survives the MoE fix and only
flips an argmax by the seventeenth step.

The linear shapes' `tokens == 1 → gemv` are the same pattern, but the GDN output projection was replayed
per column earlier with no effect, so those are less likely on their own.

### Next, in order

1. For the GDN input projection, compare the schedule for `tokens == 1` against `tokens == 2` and make the
   single-token case take the multi-token one (or vice versa) - the same one-line class of change that fixed
   the MoE.
2. Re-run the harness at `TOKENS=17`, then 32, then 64.
3. If a third threshold remains, repeat this sweep for `tokens <= 4`, `<= 8`, `<= 16` and `batch_size > 1`
   branches, which is the complete set of ways a round can change its own arithmetic.

### Correction: the second threshold is at seventeen tokens, and it is not the cache

```
TOKENS=16            solo == lane a == lane b            (fixed)
TOKENS=17            solo == lane a: NO, solo == lane b: NO
TOKENS=18, 20, 22    same as 17
TOKENS=18 NO_CACHE=1 same as 17
```

So the MoE fix is real and it closes the first cause, and a **second** difference remains from the seventeenth
step onward. It is not the context cache (unchanged with it disabled), and it is not a slow accumulation over
many steps either, since sixteen steps are bit-identical and seventeen are not.

Seventeen output tokens from a 23-token prompt is absolute position 39, and the PLE convolution history ring is

```cpp
// execution/ple_stage.h:38
inline constexpr std::int32_t kPleHistoryColumns = 32;
```

so by then the ring has wrapped once (position 32 is the ninth output token) and is into its second pass. That
makes the PLE history the leading candidate for this second cause: a per-sequence ring whose write slot is
`position % 32`, staged per lane into the batch, is exactly the shape that can differ when lanes sit at
different positions - and `PLE staging slice constant 0` was one of the nine defects fixed earlier, which says
this path has form.

### Next

Take the PLE history apart the same way the MoE was taken apart: find what is keyed on the **position** rather
than on the lane (the ring write slot, the staging slice, the convolution window) and compare one lane's
history contents against its solo run at the same frontier. The `[state]` probe already reports per-lane state
slots; the PLE history needs its own.

### Still open: a second threshold at thirty-two tokens

```
TOKENS=32            lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

Everything up to sixteen is invariant now, so something else switches on by then. The likely candidates are
another token-counted dispatch above the `kSparseMoeSmallTMax = 46` boundary (not reached at 32), the
small-T attention route changing over, or the speculative path once a round proposes more than one token.
Next: bisect the output length between sixteen and thirty-two to find where it starts, then look for the
dispatch that changes there.

### What this cost, and what to keep

Sixteen candidates excluded and nine defects fixed before the cause was found, because the instruments were
wrong twice before they were right and because every hypothesis was tested against the *residual* rather than
against the op that could actually differ per token. The lesson worth keeping: **enumerate the dispatches that
read the batch size**, not the kernels that look suspicious. `kSparseMoeSmallTMin` was one grep away the whole
time.

### Re-reading that data: the MLP is the first stage that differs

The previous section called those probes contradictory. They are not - `hyper_apply` mixes the sublayer into
the residual stream with weights, so a tiny difference in the MLP output can round away and leave the residual
identical. Read as a sequence of stages in one layer rather than as one buffer read twice:

```
at position 24, per layer:   sub (attention output)      mlpin (MLP output)
  layer 0                    match                        match
  layer 1                    match                        DIFFER
  layer 3                    differ                       differ
```

So at position 24 the **attention output matches at layers 0 and 1**, and the **first stage whose output
differs is the MLP at layer 1**, whose input is the identical residual. Every one of the sixteen exclusions
before this was about attention, projection, routing, cache or state; the MLP - the 256-expert top-8 MoE - had
never been isolated until now.

That fits what a grouped-expert kernel does: the work is a set of (token, expert) pairs, eight per token, so a
round of one token and a round of two present **16 pairs instead of 8**. Any tiling, capacity or accumulation
that follows the pair count changes the order in which a token's expert outputs are summed - the same
mathematics, different rounding, exactly the signature measured. It also explains why layer 0 matched and layer
1 did not: nothing needs to differ structurally, only the rounding budget.

### Next, precisely

Read `mlp_tail` and the MoE dispatch for anything keyed on the number of **tokens** or **pairs** rather than
per token:

* the expert-grouping and the tile/capacity assignment in the grouped GEMM;
* the order in which the top-8 expert outputs are accumulated for one token;
* any capacity factor computed from `tokens * top_k`.

The op-level test that settles it: route **one** token and then **two identical** tokens and compare the first
token's output bitwise. That is the same test shape the note keeps asking for, now aimed at the one op that has
not had it.

### The MLP was probed too, and the probe cannot settle it

`mlp_tail` writes into the same `sublayer` buffer the attention mixer used, so a probe on `sublayer` after the
MLP and a probe on it after the mixer read the same memory at different moments. The result is visibly
contradictory - `mlpin` differing at layer 1 while the block's output at layer 1 matches - which means the
buffer had already been recycled between the two reads, not that the model is inconsistent.

So the MLP cannot be judged this way. The reliable records remain `inp` (the residual entering a block) and
`mlp` (the residual leaving it): at position 24, blocks 0-2 match on both sides and block 3 matches on entry
while it differs on exit. That is the same conclusion as before, now with the MLP checked as far as this
instrument allows.

If the MLP needs to be excluded properly, it needs its own buffer: copy `sublayer` into probe-owned memory
immediately after `mlp_tail` and hash that, before anything else can reuse the allocation.

### The Masked instantiation is not it either - and where that leaves the objective

The launch picks the kernel from `Masked = invocation.valid_columns != nullptr`, and the batched path passed
a valid tensor while the solo path did not, so the two instantiated different kernels. Omitting it on the
batched side too - semantically equivalent for a one-column decode, where every lane has exactly one valid
token - **changed nothing**:

```
lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

Reverted, because dropping the mask is not safe for the verify rounds that share this call site. That is the
sixteenth candidate.

### Honest state of the objective

Nine real defects have been found and fixed in this investigation, every one of them the same assumption -
*all columns of a round belong to one sequence* - and the divergence has survived all of them. Sixteen
candidates have been excluded by measurement:

| area | verdict |
|---|---|
| prefix cache, resume, fork, frontiers | excluded (works with the cache disabled) |
| sparse vs dense routing | excluded (dense on both sides) |
| column count, split count, tile window, row index | excluded, and the row index fixed anyway |
| projections, GDN, attention kernel, MoE | excluded (op oracles, per-column replays) |
| envelope, positions, KV row for the moving lane | **compared and identical** |
| `Masked` vs unmasked instantiation | excluded |

The last row matters most: for the lane that actually moves, the inputs to the attention block are
**identical** to its solo run's, and the output differs. Sixteen exclusions later, with the arithmetic
decomposition of the block exhausted, the reasonable conclusion is not that one more line is hiding.

**A batch-invariant engine is a design property, not a bug fix.** It requires every kernel that touches a
variable number of columns to compute each column identically regardless of its neighbours - fixed shapes,
masked tails, reductions whose order does not depend on occupancy. Strata achieves this by construction
(fixed-width masked tiles, one block per query and KV head, a selection width fixed at compile time); this
engine deliberately tunes shape and occupancy per batch, which is faster and *not* invariant.

### Recommendation

1. **Document the property honestly**: for this engine, a greedy continuation can differ between a solo
   request and the same request served beside another. That affects reproducibility of greedy output under
   concurrency, not correctness of any single response.
2. **Do not chase further line-level causes**: sixteen exclusions with measured inputs identical is strong
   evidence there is no single wrong line left.
3. **If invariance is required**, it is a project: pick the kernels that matter for decode (attention, the
   projections, the GDN recurrence), hold their shapes and reduction orders fixed across batch sizes, and add
   the column-by-column oracle test that does not exist today. That is where the value now is - the tests
   would have caught all nine defects found here.

The nine fixes are landed and worth having on their own; they remove wrong reads and writes that any batched
caller could hit.

### The window reads past a lane's own columns - fixed, and still not the cause

The SmallT kernels are templated on `MultiBatch`, and with it the `positions` pointer is advanced to the
lane's own columns (`positions += column_base` with `column_base += batch * full_width`). Each lane then owns
`full_width` columns - one for a decode. The window derivation nevertheless read

```cpp
const std::int32_t first_pos = positions[0];
const std::int32_t last_pos  = positions[TokenTile - 1];   // TokenTile is the tile, not the lane
const int window = last_pos + 1;
```

so a lane with one column read `positions[TokenTile - 1]` - an entry belonging to the next lane or past the
end of the buffer. Bounding it by the lane's own last column (`positions[full_width - 1]`) is a strict
improvement; four files were changed accordingly.

**The divergence is unchanged**, and the change was reverted rather than kept without evidence, for a reason
worth recording: if the instantiation in use has `TokenTile == full_width`, the old expression was reading
the same element and the fix is a no-op; if it does not, the old code was reading out of bounds and the fix
should have moved something. It moved nothing, which suggests the narrow profile in use has the two equal -
and means this line, whatever its provenance, is not where the difference comes from.

That is the fifteenth candidate. What remains is the `Masked` template parameter, which the launch also
switches on (`invocation.valid_columns != nullptr`) - and the batched path passes a valid tensor while the
solo path does not, so the two runs instantiate **different kernels** for that reason as well. That is the
next thing to read, and unlike the others it changes which code runs, not how it is indexed.

### The append fix is in: two real bugs there, and neither is this one

Both assumptions in `kv_cache/append/kernel.cuh` are fixed:

```cpp
// before
const int position = positions[0] + token;             // contiguous positions
const std::int32_t* block_table = metadata.block_table();   // lane 0's table
// after
const int position = positions[token];
const std::int32_t* block_table = metadata.block_table(token);
```

with `row_stride` on `PagedKVBatchMetadata` (0 for one sequence, 1 when every column is its own lane) and the
three launch sites deriving it as `(table_rows.ne[0] > 1 && table_rows.ne[0] == positions.ne[0]) ? 1 : 0`.

The divergence is unchanged: `lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO`. Both fixes are
kept - a batched append that writes into another lane's pages and computes positions as `positions[0] + token`
is wrong regardless of what the outputs look like.

That is the ninth and tenth confirmed defect of this investigation, and the thirteenth and fourteenth
candidate to be shown not to be the cause of the divergence.

### The pattern that is now undeniable

Nine defects fixed, fourteen candidates excluded, and the divergence has survived every one. Each fix removed
a real wrongness and each was found by reading for the **same assumption**: *"all columns of a round belong
to one sequence"*. That assumption is falsified in the append, in the sparse attention row index, in the
sparse in-round classification, and in the envelope.

The divergence itself has resisted all of them, and the input comparison says why it must: for the lane that
moves, `positions`, the block-table row and the envelope **all match the solo run**. So what is left is
inside the attention computation for a two-column tile, with every decomposition hypothesis excluded.

### Next session, in order

1. Read `causal_attention_small_t_launch_for` end to end for `involvement.tokens == 2` against `== 1`,
   looking for anything keyed on the **tile** rather than the column - not the split count (excluded), not the
   window (excluded), but the mask construction and the `m`/`l` denominators.
2. If that reads clean, write the op-level test: one column against two identical columns, compared bitwise,
   for this op - the test that would have caught the append bug and the row-index bug as well.
3. Only then consider whether the objective is reachable: with nine real defects behind it, the honest
   question is whether "batch of one and batch of two agree bitwise" is a property this engine was built to
   have at all.

### A second confirmed write bug: the batched KV append uses lane 0's block table

Chasing what writes to the cache rather than what reads it turned up this, in the shared metadata:

```cpp
// src/ops/kernel/paged_kv_address.cuh:36
__device__ __forceinline__ const std::int32_t* block_table() const {
    return tables + static_cast<std::int64_t>(table_rows[0]) * table_stride;
}
```

`src/ops/kv_cache/append/kernel.cuh:92` uses exactly that (`metadata.block_table()`), and
`launch.cu:225` populates `table_rows` with the **whole per-lane array**. So in a batched round **every lane
appends its new K/V through lane 0's block table** - lane 1 writes its tokens into lane 0's pages, at lane
1's positions.

This is a write, not a read, which is why none of the input comparisons could see it: `positions`, the KV
row the attention *reads*, and the envelope are all correct for the lane that moves, while the data those
positions point at has been overwritten by the other lane.

It also explains why the effect only appears once the lanes sit at **different** positions: with two
identical prompts at the same position the two lanes write the same K/V to the same place, so the corruption
is invisible; the moment their frontiers differ, each lane writes into the other's future.

### The fix

`block_table()` must take the column, and the append kernels pass the token they are writing
(`blockIdx.x`), with `table_rows[t / round_width]` as in the sparse fix. That is one signature change in
`paged_kv_address.cuh` and five call sites in `kv_cache/append/*.cuh`, plus the read side in the prompt
kernels which are single-sequence and can keep row 0 (or pass a stride of 0).

Unlike the previous attempts, this one is worth doing even if it does not close the divergence: a batched
append that writes into another lane's pages is wrong regardless of what the outputs look like, and the
reason it has not been caught is the same blind spot as before - no test batches two sequences with
different KV.

### The envelope minimum is fixed; it is a real bug and not this one

`decode.cpp` built the envelope as `{maximum_frontier + 1, maximum_frontier + 1}`, using the batch's
largest frontier for both the minimum and the maximum visible key count. It now takes the **lowest**
frontier in the round for the minimum:

```
before:  lane 0 pos=24 envelope 25/25 | lane 1 pos=23 envelope 25/25   (lane 1 told it must see 25 keys, has 24)
after:   lane 0 pos=24 envelope 24/25 | lane 1 pos=23 envelope 24/25
```

The fix is kept: for a single lane the two bounds coincide so nothing changes, and for a batch the lane
that is behind is no longer told to see more keys than it has.

**The divergence is unchanged.** Note that this also means lane 0's own envelope changed from `{25,25}` to
`{24,25}` and its continuation still differs from the solo run, so whatever separates the two is insensitive
to the envelope as well. That is now twelve candidates down.

### The one input that has not been compared

`positions`, the KV table row and the envelope have all been compared now and either match or have been
fixed without effect. What has not been compared is **the hidden state entering the block** - the tensor the
attention is applied to - for the same position in a solo and a batched round. The probes that could do that
exist and are trustworthy now; they simply have not been pointed at this pair yet, because earlier attempts
compared block *outputs* and were misled by recycled workspace buffers before the stream-sync fix.

That is the next measurement, and it decides the shape of the answer: if the hidden state differs, the
attention is faithfully computing on different data and the search returns to the block before it; if it
matches, the attention kernel itself is the last place left.

### The inputs are identical for the lane that moves

`NINFER_PROBE_INPUTS=1` prints what each round hands the attention blocks:

```
solo    lanes=1 pos=24  envelope_min=25 envelope_max=25
batch   lanes=2 pos=24  envelope_min=25 envelope_max=25      <- lane 0, same as solo
batch   lanes=2 pos=23  envelope_min=25 envelope_max=25      <- lane 1, should be 24
```

Two conclusions, one of them unexpected.

**Lane 0's inputs are identical to the solo run's** - same position, same envelope, same lane count of 1 in
its own terms. So for the lane that moves, nothing in the input differs, and the difference really is
produced inside the computation. That reopens the arithmetic reading that the previous section had begun to
doubt, and it does so with the probe that is now trustworthy.

**And the envelope is wrong for every lane except the last one.** `decode.cpp:379` builds
`envelope{maximum_frontier + 1, maximum_frontier + 1}` - the same value for the minimum and the maximum
visible key count, taken from the batch's largest frontier. For a single lane that is correct because the
two coincide; for a batch it tells lane 1, at frontier 23, that it must see exactly 25 keys when it has 24.
`min_visible_keys` should be the **minimum** over the lanes and `max_visible_keys` the maximum.

That second bug does not explain why lane 0 moves, but it is a real one and the fix is local: build the
envelope from the min and max frontier over `lanes` rather than from `maximum_frontier` twice.

### Where this leaves the search

Inputs for the moving lane are identical, so the difference is inside the attention computation for a
two-column tile - and every decomposition hypothesis tried so far (row index, window bound, split count) has
been shown not to be it. The next measurement should look at the tile itself: what the kernel does with a
`TokenTile` of which only two columns are populated, comparing the per-column partial softmax denominators
for one column against two.

### Unifying the split count does not remove the divergence

The one-line experiment - run the wave rule for every batch size so a single lane and a pair choose the
same split count - builds and runs, and the answer is unchanged:

```
lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

So the split count is a real batch-invariance hazard **and not the cause of this defect**. The change was
reverted rather than kept: it gives up the single-lane occupancy tuning, which is the common path, in
exchange for nothing measurable.

That is the eleventh candidate to fall, and the pattern across them is now clear enough to state:

> every candidate so far has been a place where the **shape or the schedule** of a kernel depends on the
> batch, and none of them has been the cause.

Which suggests the difference is not in how the work is decomposed at all. The remaining possibility that
has never been excluded is that a batched round and a solo round **do not compute the same thing** - that
some input to the block differs, and the arithmetic faithfully reflects it. That was the hypothesis space
before the per-block probes were discredited, and the probes are now trustworthy (stream synchronised,
reproducible across runs), so it can be revisited with a method that works.

### Next: compare inputs, not outputs

Hash, for the same position, the **inputs** a batched round gives the first attention block against the solo
round's, column by column: `positions`, the KV block-table row, the `valid` count, the envelope, and the
hidden state entering the block. If any of them differs, the arithmetic is not at fault and the search
returns to the orchestration with a concrete input to blame.

### The split count is a function of the batch size by design - the mechanism

`causal_attention_split_capacity` (`small_t.cu:223`) returns the split count for the small-T attention
route, and it **changes with the batch**:

```cpp
const int capacity = causal_small_t_launch_capacity<CausalD256H24Kv4>(envelope, tokens, cache_storage);
if (batch_size > 1) {
    ... wave rounding: target_ctas = kOneWave or kTwoWaves; grid_limit = div_up(target_ctas, 4 * batch);
    const int page_limit = div_up(envelope.max_visible_keys, 3968);
    return std::min(capacity, std::max({4, grid_limit, page_limit}));
}
return capacity;
```

For a single lane the answer is `capacity`; for a batch it is at least 4. **A split count is the number of
partial softmax reductions that are later combined**, so the two paths add the same keys in a different
number of groups, in a different order - the same mathematics with different rounding.

That is precisely the signature measured across this whole investigation: a tiny, deterministic difference
that appears only when two requests share a round, is independent of every routing and caching decision, and
flips an argmax only after a dozen tokens have accumulated the discrepancy.

It also explains why the run of `ninfer_softmax_attention_test` passes: it exercises batch 1 and batch n
**each against their own oracle within tolerance**, never one against the other bitwise.

### Why the obvious experiment fails, and what the real fix has to be

Forcing the split count to be batch-independent by returning `capacity` in both cases makes the batched
kernel **hang**: `capacity` can be 1 or 2, while the batch path's workspace and the kernel's group stepping
assume the `max({4, ...})` floor. The change was reverted.

So invariance here needs the split count to be a function of the **request's own geometry** rather than the
batch, and the batch path's floor of 4 has to move with it: either a single-lane round also uses the wave
rule (the change attempted last, `if (batch_size > 1)` → always, which keeps the floor and equalises the
two), or the small-T route chooses splits from `(envelope, tokens, storage)` alone and the workspace and
group stepping are made to accept any count.

The first is one line and is where the next session should start: replace the condition with an
unconditional block, check that a single-lane decode still meets its latency target, then verify with
`NINFER_BATCH_INVARIANCE_*`. If `solo == lane a == lane b == lane c` after that, the mechanism is confirmed.

### Control: the engine is deterministic on its own

The measurement this investigation never took, and should have taken first:

```
NINFER_BATCH_INVARIANCE_SOLO_TWICE=1
run 1  solo 1 == solo 2: yes
run 2  solo 1 == solo 2: yes
```

Two single-request runs of the same prompt in the same process produce identical continuations. So the
batch difference is not one of two nondeterministic runs differing - it is a real, reproducible consequence
of serving two requests together, which is what every earlier measurement assumed without checking.

The knob is in the harness now (`NINFER_BATCH_INVARIANCE_SOLO_TWICE=1`) and returns nonzero if the two solo
runs differ, so the assumption is checkable rather than assumed.

### Where the batched attention actually goes

`attn_mix` dispatches on the lane count:

```cpp
if (active_sparse_selection_ != nullptr && active_sequence_batch_ == 1 && !kAttendDenseProbe) {
    ops::sparse_attention(...);            // one lane only
} else {
    ops::causal_softmax_attention(...);    // a batch, and also one lane with no selection
}
```

so a batched decode runs `causal_softmax_attention`, whose SmallT kernels index the KV table per lane
correctly (`table_rows[batch]`, not `table_rows[0]`). That clears the row-index hypothesis for the path that
actually runs, and means the `row_stride` fix committed earlier, while correct, is not on this path.

A second candidate on that path - `small_t_fp8.cuh:147` deriving the KV window as
`positions[TokenTile - 1] + 1`, which for `positions = [24, 23]` truncates the earlier lane to the later
lane's frontier - was changed to bound the window by the extremes over all columns. **The divergence was
unchanged, and the change was reverted** (a run of the attention oracle afterwards showed the file's tests
just take ten minutes; they pass).

### What is left

On `causal_softmax_attention`'s SmallT route, for one column against two, these have been excluded by
measurement or by reading: the KV row index, the window bound, the envelope (a lane at the maximum frontier
gets the same envelope either way), sparse routing, the projections, and the op's own oracle. What has not
been examined is how the kernel handles a **token tile that is only partly populated** - `TokenTile` is a
compile-time tile and a decode carries one or two columns - and the split/reduction shape that follows from
it. That is where the next session should look, and the op-level test that would settle it is one column
against two written directly against this op, with the harness's determinism control alongside it.

### The row-index fix landed and changed nothing

The fix is in: `row_stride` added to all eight kernels that read `table_rows[0]` across the three sparse
headers, threaded through every launch site, derived once per launcher as
`(table_rows.ne[0] > 1 && table_rows.ne[0] == tokens) ? 1 : 0`. It compiles, and all three attention oracles
still pass:

```
ninfer_sparse_attention_test        OK sparse_attention
ninfer_sparse_attention_wide_test   OK sparse_attention_wide
ninfer_softmax_attention_test       softmax_attention: PASS
```

**And the divergence is exactly where it was:**

```
lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

Two readings, and they must be separated before anything else is concluded:

1. the batched decode does **not** reach these kernels, so the fix is correct but irrelevant to this defect;
2. it does reach them, and the constant row was not the cause.

The first is more likely, and it is cheap to check: the kernels only take the per-column path when
`table_rows.ne[0] == tokens`, and if the batched decode goes through a different op entirely - the cached
causal path, or `causal_softmax_attention` directly - then nothing in this session's fix executes for it.

### What the fix is worth keeping for

It is a correctness fix by inspection regardless: a per-column tensor was indexed with a constant, which is
right only when every column belongs to one sequence. Keeping it costs a `row_stride` argument and removes a
latent wrong-KV read for any future caller that batches requests through these kernels. The tests pass
either way, which is exactly the blind spot recorded above - no test has lanes with different KV rows, so
none of them can see whether the constant is right or wrong.

### Attempted the first half of the fix and backed out - the obstacle is worth recording

The plan was to add `row_width` to the decode kernels and derive it in the launcher as
`tokens / table_rows.ne[0]`, which needs no change at any call site. It does not go in cleanly, for two
reasons that are worth knowing before the next attempt:

* `sparse_attention_quant.cuh` holds **several** kernels, and three of them read `table_rows[0]`. A
  parameter added to the decode kernel is not in scope in the others, so a mechanical replacement of
  `table_rows[0]` breaks them;
* `src/ops/launcher/sparse_attention.cu` is not one function. `row_width` derived in one launcher is out of
  scope in the others, so each launcher needs its own derivation from the tensors it already has.

Both are ordinary, but they turn a "one integer" change into a change that has to be made with the compiler
and the tests in hand, file by file. The attempt was reverted rather than half-landed: the working tree is
back at `c0766e1` with a clean build.

That is the second time this session that a cross-file change was started with too little budget and
reverted - the first was `state_store.h`. The rule that keeps costing rounds is the same one: **a change
that spans files belongs at the start of a session, not at the end of one**.

### Where the next session starts

`c0766e1` names the ten sites and the formula. The work is: add `row_width` to each kernel that reads
`table_rows[0]` (all of them, in all three headers), derive it locally in each launcher, then extend the
attention test so its lanes hold **different** KV rows - without that last part the fix cannot be shown to
do anything, and the existing test passes either way.

### Confirmed: the batched decode runs these kernels, and the site list is complete

The dense cached path (`softmax_attention/dense/causal_cache/`) contains only `prompt*` kernels - it serves
prefill and verify. **Decode attention is the sparse kernel**, which is why `--qsa-dense` changed nothing: it
widens the selection to every cell but runs the same kernel, and that kernel takes its block table from
`table_rows[0]`.

Exact sites, all of which read the first lane's row for every lane:

```
src/ops/kernel/sparse_attention.cuh          29, 65, 183, 422
src/ops/kernel/sparse_attention_quant.cuh    79, 231, 444
src/ops/kernel/sparse_attention_rot64.cuh    65
src/ops/kernel/paged_kv_address.cuh          38   (shared helper: block_table())
src/ops/kernel/paged_kv_address.cuh          35   (valid_columns[0], same mistake)
```

The last two matter because `paged_kv_address.cuh` is the helper the prompt kernels use, so the same
assumption is baked into the shared abstraction - and its `valid_columns[0]` gives every lane lane 0's valid
count, which is harmless for a decode (all one) and wrong for anything else.

`sparse_attention_launch` already receives `tokens` and is called with the round's column count; the lane is
`t / round_width` with `round_width = tokens / batch`, so the parameter is one integer threaded through the
three sparse launchers. The `paged_kv_address` helper instead needs a lane argument on `block_table()` and
`valid_tokens()`, with its 16 call sites passing the lane they already have.

### Order of work for the next session

1. `sparse_attention*.cuh`: add `round_width`, index `table_rows[t / round_width]`, use `positions[t]` for
   the causal bound and the column's own index for the in-round offset - 8 sites.
2. Extend `ninfer_softmax_attention_test` (and the sparse test) with a case whose lanes hold **different**
   KV rows, so the constant-row shortcut fails the oracle. Without this the fix cannot be shown to work.
3. Verify with `NINFER_BATCH_INVARIANCE_*`: expect `solo == lane a == lane b == lane c`.
4. Then the end-to-end pair script, and only then the `paged_kv_address` sweep.

### The exact fix: one index formula covers both cases

The kernels cannot simply use `table_rows[t]`, because `t` is a **column** and `table_rows` has one entry
per **lane**: the launchers pass `tokens` = total columns and, separately, the head width as `width`
(`sparse_attention_launch`, and `kv_cache_append_bf16_kernel`). The mapping is

```
lane = t / round_width
```

where `round_width` is how many columns one lane contributes: **1 for a decode round**, and **`tokens` for
a verify or prefill round of a single sequence**. So

```cpp
const std::int32_t* block_table =
    tables + static_cast<std::int64_t>(table_rows[t / round_width]) * table_stride;
```

is correct for both: with `round_width == 1` it is `table_rows[t]`, which is what a batched decode needs,
and with `round_width == tokens` it is `table_rows[0]`, which is what a single-sequence verify round needs
and what the code does today. The same expression fixes `positions[0]` uses for the causal bound, and the
in-round offset becomes the column's own index rather than `index - positions[0]`.

`round_width` is known at every call site (it is the `width` of the round, i.e. `tokens / batch`, and the
callers of `sparse_attention_launch` already carry both), so this is a parameter added to three kernels and
their launchers - mechanical, but it touches every site and must be done with the tests in hand rather than
at the end of a session.

### Why the existing tests could not catch it

`ninfer_softmax_attention_test` gives each lane its own KV row but populates those rows with **identical**
content, so using row 0 for every lane is invisible: the answer is the same either way. The test that would
catch it needs lanes whose rows hold **different** KV and an oracle that compares column by column - and
that is the test this fix has to land with.

Note also that `sparse_attention` tests pass for the same reason: they exercise one sequence.

### The sparse attention kernels index the KV table by column 0 for every column

With the cache off, the residual first differs entering **block 4**, i.e. block 3's output is wrong - the
first full-attention block again. Chasing what a full-attention block does with a *position* rather than a
shape led to the sparse attention kernels, and they carry the same hazard at five sites:

```cpp
const std::int32_t first_position = positions[0];
const std::int32_t* block_table =
    tables + static_cast<std::int64_t>(table_rows[0]) * table_stride;
```

(`src/ops/kernel/sparse_attention.cuh` lines 63, 181, 420 and the equivalents in
`sparse_attention_quant.cuh:77,229` and `sparse_attention_rot64.cuh:65`.)

**`table_rows` is a per-column tensor** - one KV block-table row per lane - and the kernels read
`table_rows[0]` for **every** column. For a verify round of one request that is correct, because every
column of the round belongs to the same sequence and shares one row. For a batch of two requests it is
wrong: the second lane reads the **first lane's** KV.

This is the same assumption as the in-chunk classification fixed and reverted earlier in this note
(`index >= positions[0] && index < positions[0] + tokens`), and it now explains the whole shape of the
result:

* both lanes of a batch agree with each other in the identical-prompt case, because they do read the same
  rows when the rows happen to be the same content;
* the divergence is tiny and only flips an argmax after a dozen tokens, because the two lanes' KV is
  similar early on;
* `--qsa-dense` changes nothing, because dense selection still runs these kernels - it selects every cell
  rather than a sparse subset, but the row lookup is the same code;
* the op-level attention test passes, because it supplies each lane its own row and the kernel then
  ignores all but the first - with identical content in the test, that is invisible.

`positions[0]` is wrong for the same reason and at the same sites: each column must use its own position
for the causal bound and the in-round classification.

### The fix

Index both by the column: `table_rows[t]` and `positions[t]`, at every one of the five sites, and use the
column's own index for the in-round offset (`t`, not `index - positions[0]`). The decode-path site
(line 29, `width == 1`) needs the batch column, not the token column, since there `T` is the lane index.

That is a small, mechanical change across two files, and it is the first candidate in this investigation
that is wrong **by inspection** rather than by inference from a measurement - a per-column tensor indexed
with a constant.

### The context cache is not involved at all - measured with it disabled

The engine can run with `context_cache.enabled = false` and an explicit root-only capacity, so nothing can
be published or resumed. In that configuration:

```
cache off:  lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
cache on:   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

Identical. **With no cache, no continuation, no resume and no prefix matching anywhere in the process, a
batch of two still computes a different continuation from a batch of one**, deterministically, for the same
prompt and the same greedy settings.

That settles the question this section opened and, once again, the whole cache line with it: the
discriminator in the previous section was not "a matching continuation exists" but the simpler and now
unavoidable statement

> **a batch of N >= 2 computes different arithmetic from a batch of 1.**

which is where this investigation started, and every structural explanation - cache, fork, frontier,
routing, state transition, resume - is now excluded by direct measurement rather than by argument.

Note what the harness needed to get here: with the cache off the engine rejects a `kv_capacity` that is not
root-only, and then rejects one below `max_context`. `NINFER_BATCH_INVARIANCE_NO_CACHE=1` now also zeroes
`device_state_slots` and keeps the explicit capacity, so the experiment is one environment variable.

### What is left, precisely

A deterministic, cache-independent difference between one column and two. The measurements that constrain
it:

* it appears in the residual stream and is tiny (twelve tokens agree before an argmax moves);
* both lanes of a batch agree with each other, so it is a function of the batch, not a race;
* it survives dense attention on both sides, so it is not the sparse routing;
* it survives a per-column replay of the GDN output projection, so it is not that projection's kernel
  selection;
* `ninfer_softmax_attention_test` reproduces a batch of two column by column against its oracle, so it is
  not the attention kernel.

That leaves the ops between the residual observations that have **not** been checked column-by-column at
the unit level: the Hyper-Connection `hyper_input`/`hyper_apply` pair, the MoE grouping, and the GDN
convolution. The cheapest next step is the one the last two sections kept deferring: an op-level test that
runs each of those with one column and with two **identical** columns and compares column by column - the
same form as the attention test that already exists.

### Three identical requests all agree with each other and all differ from solo

```
lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO | solo == lane c: NO
lane a == lane b == lane c
```

All three lanes produce the same continuation and none of them reproduces the solo run. So the result is
deterministic and depends only on how many requests share the batch - and the previous section's
"the later lane is fine" reading needs correcting: in that run the later lane was compared against **its
own** solo of a **different** prompt, so it was measuring a different thing.

Putting the two measurements side by side gives the actual discriminator:

| prompts | lane that matches its own solo |
|---|---|
| identical | **none** - all lanes differ |
| distinct | the later lane matches, the earlier one does not |

The difference between those rows is not the batch size (both are batches) and not the position (the
lengths were equal in the second): it is whether a **matching continuation already exists in the cache**.
With identical prompts every request can match the continuation the solo run published moments earlier;
with distinct prompts only the first one can.

So the hypothesis that survives all of today's measurements is the one §21b started with, now with the
right detail:

> **A request that resumes from a cached continuation does not compute what a fresh prefill of the same
> tokens computes** - and `allow_prefix_reuse = false` does **not** prevent it from doing so, which is why
> every no-reuse experiment in this note looked like it failed.

That last clause is a defect in itself and a testable one: with the flag off, a request must not resume
from the catalog at all. The state probe already shows it does (lane 0 reading `5810fa48` with
`NINFER_BATCH_INVARIANCE_NO_REUSE=1`).

### Next

Two measurements, in this order:

1. Confirm the discriminator: run the distinct-prompt pair twice in a row in one process (so the second
   pair has continuations to match) and see whether the later lane stops matching its own solo.
2. If confirmed, the fix is where the resume decision is made, not in any kernel: a request must not
   resume from a continuation whose state is not what a fresh prefill would produce, and honouring the
   flag is the first step.

### The asymmetry is the whole clue: only a lane that ran alone first diverges

Two different prompts, made **the same token length** so both lanes sit at the same position in every round:

```
DISTINCT=1                  lane a == lane b: NO | solo == lane a: NO | solo == lane b: yes
DISTINCT=1 SAME_LENGTH=1    lane a == lane b: NO | solo == lane a: NO | solo == lane b: yes
```

Equal length changes nothing, so position is not the variable - and the signature is the same as every other
run in this note: **the later lane reproduces its own solo output exactly, and the earlier lane does not.**

That rules out "being in a batch of two changes the arithmetic", because **lane b is in a batch of two for
its entire life and matches its solo run**. What distinguishes the two lanes is history:

* **lane b**: every round it ever ran was a batch of two, and it matches solo;
* **lane a**: it ran alone for its first rounds, and from the round where lane b joined, its results diverge.

So the trigger is not the batch and not the position but the **transition**: a lane whose convolution and
recurrence state was produced by a single-lane round, then continued by a batched round, diverges - and the
state hash chain says exactly that, `f3d8edff` in (matching solo) and `5810fa48` out where solo wrote
`4517207d`.

### The code that has to be responsible

The per-lane staging before a batched round: each lane's convolution state is copied into its slice of the
round's state image from `active_linear_state_source_slots_`, and the destination slot is where the round
writes back. A lane whose source slot was written by a **single-lane** round is staged from a different
place than one whose slot was written by a batched round - and if the staging or the write-back assumes the
source was always produced by the same shape of round, that lane reads or writes the wrong image.

That is also why `NINFER_PROBE_FORK=1` made the whole thing pass: the probes change the staging path's
timing and allocations.

### Next

Print, for the first batched round, the **source and destination slot numbers and the staging offsets** for
both lanes, and compare the bytes staged for lane a with the state its solo run held at the same frontier.
The state probe already reports the slots; what it does not report is the staging offset and the byte range.

### The attention op itself is not it either

Two checks, both cheaper than building a new measurement:

* `ninfer_softmax_attention_test` passes in full, including the cached multi-lane path whose oracle compares
  every column of a batch of two (`packed_softmax_attention: PASS`, `context_softmax_attention: PASS`,
  `softmax_attention: PASS`);
* the Q8 linear selectors for the shapes a full-attention block runs at `t == 2` (`n = 8192, k = 256` and
  `n = 256, k = 8192`, from the dispatch trace) have **no** single-column special case - unlike the GDN
  output projection's `n = 2048, k = 4096`, which does.

So the attention kernel reproduces a batch of two against its oracle, and the projections in an attention
block do not branch on the column count.

### The gap that is left

Block 3 differs from an identical input, the attention op is correct, and the projections do not branch on
the column count. What a full-attention block does that a GDN block does not, and that has not been checked
at the op level, is:

* `attn_input_proj` - the fused q/k/v projection (a paired dispatch, not `ops::linear`);
* the RoPE application, which is the one place in the block that consumes a **position** rather than a
  shape;
* the KV row mapping per lane (`text_kv_table_rows`), which is per-column and could hand a lane another
  lane's rows.

Of those three, the RoPE one is worth looking at first: it is the only op in the block whose behaviour
depends on the position, and the whole investigation keeps finding that the divergence needs two lanes at
**different** positions.

### Next

Op-level, one column against two, bitwise, in this order: `attn_input_proj`, then the RoPE application, then
the attention with two lanes whose KV table rows point at the same and at different rows. Each is a small
test with the existing fixtures and needs no engine.

### Fixed: the probe now waits for the stream, and the result is reproducible

The probes copy on the **default** stream while the model runs on `ctx_.stream`, which is created
non-blocking. The copy could therefore execute before the kernels that produce the tensor had finished, and
the hash described whatever the buffer held at an arbitrary moment. That, not buffer recycling, is why two
runs of the same binary disagreed.

With `cudaStreamSynchronize(ctx_.stream)` before each copy, two consecutive runs give **identical**
results:

```
run 1  inp L0:= L1:= L2:= L3:= L4:X | norm L0:= L1:= L2:= L3:X | mixin same | sub same
run 2  inp L0:= L1:= L2:= L3:= L4:X | norm L0:= L1:= L2:= L3:X | mixin same | sub same
```

### The first reproducible attribution: block 3, with an identical input

```
inp   pos24  L0:= L1:= L2:= L3:= L4:X
norm  pos24  L0:= L1:= L2:= L3:X L4:X
```

The residual **entering block 3 matches**, and the residual **entering block 4 does not** - so block 3
produced a different output from an identical input. Block 3 is a **full-attention** block; blocks 0-2 are
GDN and agree throughout.

**Dense routing gives exactly the same picture:**

```
dense inp L0:= L1:= L2:= L3:= L4:X L5:X
dense norm L0:= L1:= L2:= L3:X L4:X L5:X
```

So with both sides dense - no routing difference left anywhere - block 3 still diverges. Routing is
therefore not the cause, twice over.

### What this leaves, now on solid ground

Blocks 0-2 agree; the first block whose **output** differs is block 3, given an identical input. That
block's own internals (`norm`, `mixin`, `sub`) also differ at L3 while agreeing at L0-L2. The two candidate
explanations for a full-attention block behaving differently at `T == 2` with dense attention on both sides
are:

1. the attention kernel itself computes differently for a batch of two columns;
2. `scratch.normed` at a full-attention layer is not the tensor the probe thinks it is, because the
   workspace plan can allocate differently for a full-attention block than for a GDN block - in which case
   only `inp` is meaningful at L3 and the attention kernel is the sole suspect anyway.

Both point at the same next measurement, which is also the cheapest thing left: an **op-level** test of the
attention kernel with one column against two, compared bitwise. No engine, no probes, no streams - just the
kernel and two tensors.

### The per-block probes are not a valid comparison, and this invalidates the attributions

`hyper_apply` was probed on its input and output at position 24, and the result contradicts the previous
run of the *same* binary on the *same* comparison:

```
this run:      inp   pos24 L0:= L1:= L2:= L3:= L4:=
previous run:  inp   pos24 L0:= L1:= L2:= L3:X ...
```

and within this run the probes disagree with each other in a way the model cannot produce - `hpre`
differs at layer 0 while `hpost` at layer 0 matches, and `hpost` differs at layer 3 while `inp` at layer 3
matches.

The explanation is that `current`, `next`, `sublayer` and the rest are **workspace buffers recycled between
blocks**, and their recycling depends on the allocation layout, which depends on how large the batch is.
Hashing one at a point in the block is therefore not a comparison of the model's state at that point - it
is a comparison of whatever memory happened to be handed out, plus whatever the previous block left there.

That means **every per-block attribution in this note is unproven**: layer 0, layer 3, "blocks 0-2 agree",
"GDN is where it starts", `sub` as the block's answer. Each of them came from reading one of these
buffers. What survives is only what was measured end to end - the tokens - and the facts about routing and
control flow that were read from the code.

### The method that would be valid

Copy the tensor into memory owned by the probe before hashing it:

```cpp
static std::vector<std::uint8_t> snapshot;      // grown once, never reused by the arena
snapshot.resize(plane * columns);
cudaMemcpyAsync(snapshot.data(), t.data, /* whole tensor */, cudaMemcpyDeviceToDevice, stream);
cudaStreamSynchronize(stream);
// hash snapshot
```

A dedicated `cudaMalloc` per probe is the safest form, and it must be outside `work_`. Then a hash is a
hash of the value, not of a memory address's history, and the per-block comparison becomes meaningful for
the first time.

Until that exists, do not attribute the divergence to a block on the strength of a workspace hash -
including to `hyper_apply`, which this round was about to name and did not.

### Two experiments that failed, and what they leave standing

**Dense attention on both sides does not remove the divergence.**

```
sparse   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
dense    lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

So the sparse/dense routing difference is real and would prevent invariance on its own, but it is **not
what is producing this divergence** - with both sides dense there is nothing left to route differently and
the outputs still differ.

**Replaying the GDN output projection one column at a time does not remove it either.** The Q8 dispatch
was made to run `t = 2..4` of shape `n = 2048, k = 4096` as `t` separate single-column launches:

```
before and after:  lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

The change was reverted. That is the third arithmetic hypothesis to fall - GGUF vector product, split-K
selection in `linear_add`, and now the Q8 ksplit kernel - and it is worth stating the pattern: **every
one of them was an arithmetic difference, and none of them survived.**

### What is left, and the only trustworthy observable

`inp` - the residual entering a block - is the only probe that reads a tensor the model actually carries
forward. The others (`sub`, `gn`, `gq`, `go`) read workspace buffers that are reused between blocks, which
is why they matched at a layer whose input had already diverged, and why `sub` disagreed at layer 0 while
block 1's input matched.

On that observable the first difference is the residual **entering block 3**, i.e. produced by block 2,
which is a GDN block whose own probes matched. Between block 2's matched `gn` and block 3's differing
`inp` there are two ops: the output projection (now replayed per column with no effect) and
`hyper_apply`, the block-exit Hyper-Connection mixer.

**`hyper_apply` is therefore the next and last suspect in this chain**, and it is the one op in the block
that has never been probed directly.

### The first genuine divergence is the input to block 3, and `sub` is a misleading observable

Every probe at position 24, in the first shared round, `=` matching and `X` differing:

```
inp    L0:= L1:= L2:= L3:X L4:X ...
norm   L0:= L1:= L2:=      L4:X ...
mixin  L0:= L1:= L2:=      L4:X ...
gq     L0:= L1:X L2:X ...
go     L0:= L1:X L2:= ...
gn     L0:= L1:X L2:= ...
sub    L0:X  L1:= L2:X ...
```

Blocks 0, 1 and 2 agree - their inputs, their normalised residual, their projections, their recurrence and
their gated output all match. **The first thing that differs on the data path is `inp` at block 3.**

`sub` at layer 0 disagrees, but it cannot be trusted: block 1's input matches, and a difference in block
0's output could not leave block 1's *input* unchanged while changing its own output. So `sub` is not
what carries the value forward - the mixer writes the residual through a different route - and every
earlier reading that used `sub` as "the block's answer" was reading a buffer that does not hold it. That
retires the GDN conclusions of the last several sections.

**Block 3 is a full-attention layer** (this model interleaves three GDN layers to one attention layer), and
that is exactly where the routing difference found above lives: a single-lane round runs the indexer's
selection, a batched round runs dense causal attention. Blocks 0-2 are GDN, hold no attention, and agree -
which is precisely what the routing explanation predicts.

So the two halves now fit:

* the **only** structural difference between a solo and a batched round is that a batched round cannot use
  the sparse selection;
* the first difference appears at the **first attention block** and nowhere before it.

### What the fix has to be

Give a batched round a per-lane selection. `OrdinaryBatchContext` carries one `IndexerSequence*` and one
`round_start`; the batched path needs one per lane (or a selection tensor with a row per lane, which the
sparse gather already indexes). Until then the objective is unreachable by construction.

### Next

Confirm block 3 is full attention from the artifact config, then measure the selection itself: print the
cells a batched round attends to against those the solo round attends to at the same position. If the
batched round is dense and the solo round is sparse, the counts alone settle it.

### By design, a batched round cannot use the sparse selection at all

Following the comment led to the guard that decides whether the sparse selection runs
(`execution/text.cpp:1836`):

```cpp
if (full && config_.qsa.has_value() && indexer_sequence_ != nullptr &&
    indexer_sequence_->sparse_allowed) {
    ... indexer_prefill(...) ... active_sparse_selection_ = &selection;
```

and `indexer_sequence_` is only set when the round carries a single sequence (it comes from
`OrdinaryBatchContext::indexer`, which is null with several lanes). So:

* **one lane: sparse attention** through the indexer's top-k selection;
* **two or more lanes: no selection**, and `active_sparse_selection_` stays null, so the attention runs
  the dense causal path over the envelope.

Those two are not the same function. Sparse drops every cell below the indexer's top-k; dense keeps them
all. A request served alone and the same request served beside another therefore run **different
attention** by construction, and their outputs must differ - no arithmetic subtlety required.

This is a designed fallback rather than a bug in itself, but it has a consequence that matters for the
objective: **greedy batch invariance cannot hold while it exists**, whatever else is fixed. It also
explains why the divergence is insensitive to shapes, positions, caching and the sparse kernel's own
behaviour - it is a routing decision, taken per round, before any kernel runs.

Open question it does not settle: the first differing block measured is layer 0, which is a GDN layer, not
a full-attention one. So either the earlier per-block probing is still misattributing (it has before), or
there is a second cause in the GDN path and this is one of two. The probe now has every fix it needs to
answer that: re-run the per-column, per-position comparison and check whether the first differing block is
now a full-attention layer.

### Next

Two things, in this order:

1. Re-measure the first differing block with the corrected probe. If it is a full-attention layer, this
   routing difference is the whole story and the fix is to give a batched round a per-lane selection.
2. If it is still layer 0 (GDN), find the second cause in the GDN path.

### That asymmetry is cleared: the field is `round_start`, unused with several lanes

Reading the struct settles it in one step (`program/context.h:68`):

```cpp
// QSA indexer state of the single sequence this round serves (null with several lanes: the
// sparse gather reads one KV row). `round_start` is that sequence's frontier.
execution::IndexerSequence* indexer = nullptr;
std::int32_t round_start            = 0;
```

`round_start` is the indexer's frontier, not a workspace size, and the two are set from the same
condition on purpose: with several lanes the indexer is null and its frontier is meaningless. Zero there
is correct, and no workspace is sized from it. Withdrawn before it cost a round - which is what reading
the declaration first would have done every time today.

The comment carries something worth following up, though: **with several lanes "the sparse gather reads
one KV row"**. A batched round has no per-lane indexer state, so its attention cannot select cells the way
the single-lane round does. If the batched selection differs from the solo selection, the attention output
differs - and the GDN block's input is the previous block's output, so a first-block difference would show
up one block later exactly as measured.

### Next

Print, for the round where the two lanes first share a batch, whether the sparse gather ran per lane or
used that single-row fallback, and compare the cells it selected with the solo round's selection at the
same position. `NINFER_TRACE_INDEXER` already exists in this file for the rewind path.

### A concrete asymmetry: a batched round is planned with frontier zero

Reading where a round is assembled (`decode.cpp:462`):

```cpp
lanes.size() == 1 ? &active_sequence(lanes.front()).indexer : nullptr,
lanes.size() == 1 ? static_cast<std::int32_t>(maximum_frontier) : 0};
```

The same struct that receives the indexer state receives `maximum_frontier` for a single-lane round and
**`0` for a batched round**. Whatever that field sizes - and the name suggests the frontier a workspace or
an allocation is planned against - a batched round asking for a frontier of zero is asking for the
smallest possible buffers while doing the largest amount of work.

If it sizes workspace, this is the aliasing hazard this note has suspected twice: buffers handed out for
one lane overlapping another's, which corrupts state **silently**, depends on the lane count, is
insensitive to positions and shapes, and changes the moment a probe adds an allocation - which is exactly
the set of properties measured today.

### Next

Identify that field and what it is used to size, then print the arena's peak against its capacity for a
batched round. If the batched round plans against frontier zero and the arena is smaller than the work
requires, the overflow is the defect and the fix is to pass the same frontier a single-lane round does.

### Correcting the correction: the lanes are never at the same position

The full event stream for the batched section, with `pre`/`post` alternating:

```
30  pre  lane=0  312da442      batched round 1 - lane 0 alone, T=1
31  post lane=0  f3d8edff
32  pre  lane=0  f3d8edff      batched round 2 - lane 0 alone, wins the race, T=1
33  pre  lane=1  312da442      lane 1 joins the same round, at position 23 while lane 0 is at 24
34  post lane=0  5810fa48      solo's round at the same position writes 4517207d
35  post lane=1  68cf5b1e
```

That fixes two things this note got wrong in the last two sections.

**`5810fa48` is what the round wrote, not something a later round overwrote.** The very next `pre` (36)
reads `5810fa48`, so the write itself went wrong - candidate 1 of the two, not a race between lanes.

**The two lanes never share a position, and the earlier withdrawal of the unequal-position hypothesis was
mistaken.** Rounds 30 and 31 are lane 0 running *alone* - that is why they match solo, and it is not
evidence that `T == 2` is harmless. From round 2 onward lane 0 is at 24 and lane 1 at 23, and that round
produces a different state for lane 0 than its solo counterpart. So the earlier statement stands after
all:

> a round that carries two lanes **at different positions** computes a different state for the lane that
> was already running, from an identical starting state.

The state hash chain is the clean evidence for it: `f3d8edff` in, `5810fa48` out in the batch, and
`4517207d` out in solo.

### Next

That is a state computation that depends on the *other* lane's position, which is exactly the shape of a
kernel that derives its window or its index from `positions[0]` for the whole round - the hazard already
found once in `sparse_attention_chunk_kernel` during this investigation. The GDN block's convolution and
recurrence both take `positions`; the next step is to print, for that one round, the position each kernel
is given for lane 0 and for lane 1.

### The defect is a state write in the round where the second lane joins

Sequencing the `[state]` reads with their slot makes it unambiguous. Numbering the reads in order:

```
 0..14   lane=0 slot=0  312da442 -> f3d8edff -> 4517207d -> fb0e4b1d -> ...   (the solo run)
15      lane=0 slot=1  312da442      <- the pair's first round, fresh, correct
16      lane=0 slot=1  f3d8edff      <- pair round two, correct
17      lane=1 slot=2  312da442      <- the second lane joins here
18      lane=0 slot=1  5810fa48      <- should be 4517207d
```

Lane 0's own chain says its third read must be `4517207d`. It is `5810fa48`. And the round that wrote
that state is read 16 - **the round in which lane 1 first appears**.

So this is not arithmetic, not shape, not position, and not the resume path: **the round that first
carries two lanes writes a wrong state for the lane that was already running.** That is a state-write
defect, and it explains everything downstream:

* the divergence appears one round after two lanes first share a round, which is why the token sweep put
  it at thirteen and never at one;
* layer 0's GDN block differs with an identical input, because the state it starts from is wrong;
* `NINFER_PROBE_FORK=1` makes it disappear, because the probes change what that round does;
* the resumed-continuation reading of the earlier sections was a red herring - `5810fa48` is not a
  resumed state at all, it is a state this round wrote incorrectly.

`5810fa48` matches nothing: not the fresh state, not any state of lane 0's chain, not lane 1's chain
(`312da442 -> 68cf5b1e`). A state that belongs to no sequence is what a write to the wrong slot, or a
write that races another lane's, produces.

### Next: read the write side of that round

The probe prints `wslot=` and it was `1` for lane 0 throughout, so the destination slot is not obviously
wrong - which leaves two candidates worth checking in this order:

1. **the write happens before the round's second lane has finished**, so the state captures a partially
   updated tensor;
2. **the two lanes' state writes overlap**, because the destination slot is per lane but the region
   written is keyed by something shared (the same class of bug as the six already fixed here: the PLE
   staging slice, the batch PLE unstage, `copy_tail` into a forked image, `Ordinary` settle without copy,
   the fork sites never copying payload, and the process-wide pinned step buffer).

Hashing the slot's contents immediately after the round - before the next round reads it - separates the
two: if the bytes written by that round are already wrong, it is the write; if they are right and the next
read sees something else, it is a race or an overwrite.

### Reuse is not the flag's business, and the defect is timing-dependent

Two runs settle two questions.

**`allow_prefix_reuse = false` does not stop lane 0 from resuming.** With
`NINFER_BATCH_INVARIANCE_NO_REUSE=1` the batched section still opens with

```
[state] pre lane=1 read=312da442e1e62ee8     <- fresh prefill, same as solo
[state] pre lane=0 read=5810fa4857133d1c     <- resumed
```

so the flag governs matching *another request's prefix*, not resuming the request's **own** published
continuation. That is why "no-reuse does not help" was measured all those rounds ago: it was never
touching this path.

And `5810fa48` is **not on the honest run's chain** - solo goes `312da442 -> f3d8edff -> 4517207d ->
fb0e4b1d`, and `5810fa48` appears nowhere in it. The state a lane resumes from is not the state any
honest run held at any frontier.

**With `NINFER_PROBE_FORK=1` the whole test passes**: `lane a == lane b: yes | solo == lane a: yes |
solo == lane b: yes`, where the same binary without the switch reports `lane a == lane b: NO |
solo == lane a: NO | solo == lane b: yes`. The fork probes add work in the middle of the transaction and
the divergence disappears - the same "turning the probes on changes the result" behaviour that made the
serving path useless, now reproduced in-process.

So the defect is not a fixed arithmetic difference at all: **it depends on the timing of the second
request against the first request's publication**, i.e. on whether lane 0 ends up resuming from a
continuation that was published moments earlier in the same batch.

### Next

Reproduce the passing case deliberately instead of by probe side-effect: submit the second request with a
delay of a few token times (the knob exists, it just needs 20-40 ms rather than 150 ms) and check whether
the divergence disappears **and** whether lane 0's first `read` becomes `312da442`. If both, the trigger
is exactly "resumed from a continuation published in the same batch", which is a much narrower thing to
fix than a batch-invariance problem, and it is consistent with every measurement in this note.

### The two lanes do not start from the same state, and the resumed one is the one that moves

`NINFER_PROBE_STATE=1` prints the state a round reads before it runs, and the first three lines of the
run say more than the rest of this investigation:

```
solo  lane=0 rslot=0 read=312da442e1e62ee8
pair  lane=1 rslot=2 read=312da442e1e62ee8     <- same starting state as solo
pair  lane=0 rslot=1 read=5810fa4857133d1c     <- a different starting state
```

The hash is slot-independent evidence of content: lane 1 reads exactly what the solo run read, in a
different slot, so that lane begins from a **fresh prefill of the same prompt**. Lane 0 does not - it
begins from `5810fa48`, which is not the fresh-prefill state.

That is the prefix cache: lane 0 resumes from the continuation the solo run published. And it is the
lane that moves in every measurement this investigation has taken - `solo == lane a: NO | solo == lane b:
yes`, repeatedly, under identical prompts and under distinct ones.

So §21b was right about the mechanism and wrong about the detail: it is not "two lanes resume at
different frontiers", it is that **a state resumed from the cache is not equivalent to a state built by a
fresh prefill of the same tokens**, and everything else in this note has been a search for the arithmetic
consequence of that.

### Why `--no-prefix-reuse` appeared not to help

That has to be re-measured now, because it should have made lane 0 start fresh as well. Two readings:
either the flag does not stop a request from resuming its *own* continuation (only from matching another
request's prefix), or the harness's `NINFER_BATCH_INVARIANCE_NO_REUSE` does not reach the same switch.
The state probe answers it directly: run with reuse off and check whether lane 0's first `read` becomes
`312da442` like lane 1's.

That is the next measurement, and it is one run.

### The stagger experiment is inconclusive, and it also rules out unequal positions

The harness now has `NINFER_BATCH_INVARIANCE_DELAY_MS`, which waits between the two submits:

```
delay=0     tokens=4   all three match
delay=0     tokens=8   all three match
delay=150   tokens=4   all three match
delay=150   tokens=8   all three match
```

Neither half of that says what it looks like. At 150 ms the first request has already produced ten or so
tokens, so the two requests **never overlap** and matching is trivial; the knob is too coarse to be
useful and needs a delay of a few token times, not 150 ms.

The `delay=0` rows matter more: the two lanes start from the **same** position there, and the pair still
diverges once the output is long enough (13 tokens, measured many times). So **unequal positions are not
required either** - the previous section's conclusion is also withdrawn.

### Where that leaves it

Two hypotheses died this round, both killed by data already in the note rather than by new runs:

| hypothesis | killed by |
|---|---|
| the column count changes a column's arithmetic | position 23 ran at `t == 2` and matched |
| lanes at different positions trigger it | `delay=0` starts both at the same position and it still diverges |

What survives is only the observation itself: **the first batched round matches, and a later one does
not**, with layer 0's GDN block named as the first place they differ. What changes between those rounds
is the *state* the block starts from - the convolution and recurrence state, advanced by the batched
round that preceded it - and not the shape of the round or the positions in it.

That points at the state path rather than the arithmetic: the conv/recurrent slots and the per-lane
staging around them, which is also where six of the defects fixed during this investigation lived.

### Next measurement

Hash the **conv and recurrent state slots** for each lane before and after the first two batched rounds,
at layer 0. If the state entering round two differs between solo and batch while round one matched, the
state write is the thing that moved - and that is a different code path from everything ruled out so far.

### The column count cannot be the trigger, and the earlier data said so

Before writing the column-by-column test, one fact already in this note rules it out: **position 23 does
not differ anywhere.** Both lanes were in that round - there is a `pos=23 col=1` in the probe output - so
that round already ran at `t == 2` against the solo run's `t == 1`, and it came out bit-identical.

If the column count changed any column's arithmetic, round one would have differed. It did not. So every
hypothesis of the form "the kernel does something different for T = 2" is contradicted by data collected
several rounds ago, and the whole line of work since then - the split-K selection, the Q8 ksplit capacity
argument, the column-by-column test I was about to write - is aimed at the wrong variable.

**The trigger is lanes at different positions in one round**, not the number of lanes:

* round at position 23: both lanes at 23, `t == 2`, identical to solo;
* round at position 24: one lane at 24 and one at 23, `t == 2`, and the layer-0 GDN block differs from
  solo with an identical input.

That is a much sharper statement, and it points at the ops that read a **position** rather than a shape:
the convolution's window, the delta-rule gate, the indexer's selection, anything with `positions[t]` in
it. The GDN block is where the probe puts it, and the GDN kernels take `positions` for exactly this.

### Next measurement

Compare the same lane between solo and batch at the round where it is **not** the only position: print
`positions` for the round and hash layer 0's GDN intermediates for the lane at position 24, then re-run
with the two requests artificially staggered so that both lanes sit at the **same** position - the
divergence should disappear if unequal positions are the trigger, and that is a one-knob experiment on
the harness (`NINFER_BATCH_INVARIANCE_STAGGER`), not an engine change.

### Reading the ksplit kernel does not show a T-dependent reduction

`q8_ksplit_mma_kernel` uses the live column count in three places, and none of them changes a column's
arithmetic:

```cpp
const int live_columns    = TiledColumns ? min(ActiveCols, columns - column_offset) : ActiveCols;
const int stage_columns   = kRuntimeActive ? live_columns : kStageCols;
const int items_per_split = stage_columns * (kTileK / 8);      // loop bound for staging
...
if (col >= live_columns) return;                                // masks inactive tile columns
```

Those change *how many* columns are staged and which tile columns are masked off; the staged layout is
`b_shared[warp][col * kTileK + ...]`, addressed by `col`, so a live column lands in the same place
either way. Reading code has produced four wrong hypotheses in this investigation, so this is recorded
as a *negative reading*, not a conclusion: nothing here is obviously T-dependent, which means either the
difference is deeper in the epilogue or the guess about where it happens is wrong again.

### The measurement that ends this

Do not read further. Run the op directly:

> call `ops::linear` with `t = 2` on two **identical** columns, and compare each column bitwise against a
> separate call with `t = 1` on the same data, for `n = 2048, k = 4096, Q8_G32_FP16`.

If the two columns match their single-column runs, this kernel is exonerated and the difference is
somewhere in the engine's orchestration after all. If they do not, the exact column and the exact bit
pattern localise it inside the kernel, and there is nothing left to guess about.

That is a small test with an existing weight from the artifact, and it is the same column-by-column form
this note has now asked for on three different ops.

### The path is ops::linear, Q8_G32_FP16, and one kernel instance takes both column counts

Withdrawing the above also required finding what the batched path really runs. A print inside
`ops::linear` (not a shape match - that was the mistake) for `t == 2` names it:

```
[lin] t=2 n=2048 k=4096 qtype=3
```

`qtype=3` is `Q8_G32_FP16` (`src/core/qtype.h:15`), and `n=2048 k=4096` is the GDN output projection.
Its selector (`src/ops/linear/q8/shapes/n2048_k4096.cu:37`) is:

```cpp
if (tokens <= 4) return launch_q8_ksplit<Geometry, 4, C4>;
if (tokens <= 8) return launch_q8_ksplit<Geometry, 8, C8>;
```

The launcher's comment (`q8_ksplit_launch.cuh:11`) says the second template argument is a **capacity**:

> The launcher supplies the live T, so every T in the selected interval reuses this compiled instance.

So `tokens == 1` and `tokens == 2` run the **same** compiled kernel with a different runtime `T`, which
means the difference is not in kernel selection at all - it is inside `q8_ksplit_mma_kernel` as a
function of the live column count. That is a much smaller question than the last four hypotheses, and it
is the right one.

### Next

Read `q8_ksplit_mma_kernel` (`src/ops/linear/q8/q8_ksplit_mma.cuh`) looking for the places where the
runtime `T` can change a column's arithmetic rather than merely how many columns are stored:

* the k-split partial accumulation: is the number of partials, or the order they are combined in, a
  function of `T`?
* any `T`-dependent mask or early exit on the column index, which would let an inactive column truncate a
  row's work;
* the epilogue's row/column stride, if it writes with a `T`-derived pitch.

And the test that should exist regardless: `linear` at `t == 2` compared **column by column** with two
calls at `t == 1`, for `n = 2048, k = 4096, Q8_G32_FP16`. It is the same test shape this note has now
asked for three times on three different ops - and the reason a defect this small survived every prior
round of verification.

### Withdrawn: the split-K finding is real but not on this path

`select_q4_linear_add` does pick a split-K kernel at two columns, and that is a genuine
batch-invariance hazard. But it is **not what this model's GDN output projection runs**, and fixing it
changed nothing:

```
before and after the per-column change:  lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

A one-shot probe on `linear_add` for the shape `5120 x 6144` never fired at all, which says the batched
path does not reach that call. Reading `gdn_mix`'s tail again: it is

```cpp
if (output != nullptr) { ops::linear(normalized, p.output.weight, *output, ...); }
else                   { ops::linear_add(normalized, p.output.weight, x, ...); }
```

and the batched path passes `output`, so the tail is **`ops::linear`**, not `linear_add`. The split-K
selection I found belongs to a variant this path never calls. The change was reverted.

So the search is back inside `ops::linear` for this weight's qtype - the GGUF vector product was cleared
earlier (`acc[kRows][T]`, one accumulator per column, shared k-loop), so it is the *other* dispatch for
this qtype that has to be read, with the same question: does it select a different kernel, or a different
reduction shape, for one column than for two?

Lesson, again: a shape probe (`rows == 5120 && k == 6144`) is not evidence that the call ran. The probe
that answers "did this code run" is a print inside the branch, not a match on its arguments.

### ROOT CAUSE: the GDN output projection selects split-K at two columns (found 2026-12-11)

The stage after the recurrence is `gated_rmsnorm` then `linear_add` for the output projection, and the
probe puts the difference in the last of them:

```
gq  projection + convolution   first difference: layer 1, position 24
go  gated-delta-net recurrence first difference: layer 1, position 24
gn  gated_rmsnorm              first difference: layer 1, position 24
sub block output               first difference: layer 0, position 24
```

`gn` matches, `sub` differs, and between them there is one call: `ops::linear_add(normalized,
p.output.weight, x, ...)`. That op selects its kernel **by the column count**
(`src/ops/linear_add/q4/q4_linear_add.cu:72`):

```cpp
if (tokens == 1) return launch_q4_gemv<GemvR1W8, GemvResidualEpilogue>;   // one sequential reduction
if (tokens <= 4) return launch_ksplit<4>;                                 // split-K, four partial sums
if (tokens <= 8) return launch_ksplit<8>;
...
```

So a decode of one column runs a **GEMV with a single reduction**, and a decode of two columns runs a
**split-K kernel whose four partial sums are combined in a different order**. Same mathematics, different
rounding - and that is the whole defect.

It explains every property measured across this investigation:

| observation | why this is the cause |
|---|---|
| the difference is tiny and everywhere after layer 0 | one projection, rounding level |
| it appears in the first round carrying two columns | `tokens == 2` is the first to take the split-K branch |
| dense and sparse routes both show it | the route does not choose this kernel |
| `--no-prefix-reuse`, no cache, no fork involved | nothing about caching enters here |
| every op-level test passed | none compared `tokens == 1` against `tokens == 2` on this op |

The shape test confirms it is this op and no other: `select_q4_linear_add` accepts only
`rows == 5120 && k == 6144`, which is exactly the GDN output projection of this model.

### The two ways to fix it

1. **One kernel for one to four columns** - route `tokens == 1` through `launch_ksplit<4>` as well. The
   arithmetic then matches for every batch up to four, at the cost of the GEMV's speed on the
   single-request path, which is the common one.
2. **Keep the GEMV and make the two agree** - run the GEMV per column for `tokens <= 4`, so a batch of
   two performs two single-column reductions. Batch one is unchanged and fast; a batch of two pays two
   GEMV launches instead of one split-K.

Option 2 is the one that keeps both properties that matter - single-request speed and invariance - and
it is the cheaper experiment: it changes only which kernel the `tokens <= 4` branch picks.

### The regression test this should leave behind

`linear_add` with `tokens = 2` compared **column by column** against two calls with `tokens = 1`, for
`rows = 5120, k = 6144`. That test does not exist today, which is why the defect survived every previous
round of op-level verification; it would have caught it in one run.

### Inside the GDN block, only the post-recurrence stage is left

With the probe taking the column count explicitly (a GDN intermediate is `[width, T]` or
`[head_dim, heads, T]`, and a `T` of 1 defeats any heuristic), all three stages report:

```
gq  (fused projection + convolution)  first difference: layer 1, position 24
go  (gated-delta-net recurrence)      first difference: layer 1, position 24
sub (block output)                    first difference: layer 0, position 24
```

At **position 24, layer 0**, the projection matches, the recurrence matches, and the block's answer
differs. Everything the block computes up to and including the recurrence is bitwise identical; what
remains between `go` and the block's answer is the **output gate and the normalisation that follow the
recurrence**.

That is the whole search, narrowed to a handful of lines: the gated output path at the end of
`gdn_mix`. It is also the stage an op-level test would naturally skip, because it reads as scaling and
a norm rather than as "the GDN kernel".

### The probe rule that cost three attempts

A per-column hash is only meaningful if the probe knows which axis is the column. For these tensors it
is `ne[1]` for `[width, T]` and `ne[2]` for `[head_dim, heads, T]`, and a heuristic based on "the last
axis that is not 1" silently falls back to the head count when `T` is 1 - which made the recurrence
probe print nothing usable for three runs. Pass the column count in from the caller; do not infer it.

### Inside the GDN block: the projection matches, the block output does not

A probe inside `gdn_mix` on `qc` (the fused projection, which includes the convolution) and on the
block's answer:

```
gq  (projection output)  first difference: layer 1, position 24
sub (block output)       first difference: layer 0, position 24
```

At **position 24, layer 0** the projection matches and the block's output differs, so inside the block
the difference is produced *after* `qc` - that is, by the gated-delta-net recurrence or by the output
gate that follows it, and not by the projection or the convolution, which were the two suspects of the
previous section.

The probe for the recurrence's own output (`go`, placed on `o` after `gated_delta_net`) produced nothing
in that run: its insertion landed in the non-batched branch of `gdn_mix`, so the batched path never
reached it. That is the first thing to fix next time - place it immediately after the
`gated_delta_net(...)` call inside the `if (active_sequence_batch_ != 0)` branch - and it should name the
kernel outright, because only two remain.

### What is established, in one line each

- batches of one and two differ in the **arithmetic**, not in scheduling, caching or the route;
- the first difference is produced by **layer 0's GDN block**, from an identical input;
- inside it, the **projection and convolution match** and the block's output does not;
- so the culprit is the **recurrence or the output gate**, and the recurrence is the one that has to
  handle two lanes at different positions in one round.

### With a correct probe the GGUF linear is cleared and GDN is named instead

Two corrections, both from the probe fix, invalidate the previous two sections' conclusions.

**The GGUF linear is not it.** `launch_k<..., 2>` does not interleave the columns: the kernel keeps
`acc[kRows][T]`, one accumulator per (row, column), and the k-loop is shared, so column 0's products are
added in the same order whether `T` is 1 or 2. That branch of the previous section is closed.

**Nor is the Hyper-Connection projection.** Re-measured with the probe counting columns correctly:

```
inp    first difference: layer 2, position 24
norm   first difference: layer 4, position 24      (output of rmsnorm_grouped)
mixin  first difference: layer 4, position 24      (input to the mixer)
sub    first difference: layer 0, position 24      (output of the mixer)
```

At **position 24, layer 0**, the mixer's input (`mixin`) matches and the mixer's output (`sub`) differs.
Nothing happens between them but `gdn_mix`. So the first arithmetic difference in the model is produced
by **the GDN block of layer 0**, from an identical input - not by the projections, which was an artefact
of the two-lane hash.

The shape that fits: in that round the two lanes sit at **different positions** (the earlier lane at 24,
the later one at 23), and the GDN kernels see two columns of one round. Any of them that treats the
columns as consecutive tokens of one sequence - the way `sparse_attention_chunk_kernel` used to derive
its in-round cell from `positions[0]` - would compute the convolution and the recurrence from the wrong
neighbours for whichever lane is not first.

### Next

Hash the GDN intermediates for that round rather than its block output: the input projection's `qc/kc/vc`,
the convolution's state after `causal_conv1d_silu_split`, and the recurrence's state, per column, at
position 24 layer 0. The first of those that differs with its own input matching is the exact kernel.

### The mechanism: the GGUF linear is a template on the column count (found 2026-12-11)

`hyper_input` is five ops, and the second and fourth are `ops::linear` over the artifact's quantized
weights. Following the column count into that linear lands on this:

```cpp
// src/ops/linear/gguf/ggml_bridge_vec.cuh:1055
template <ggml_type type, bool Fused, bool Cooperative = false>
void launch_columns(const VecArgs& args, int columns, cudaStream_t stream) {
    switch (columns) {
    case 1: return launch_k<type, 1, Fused, Cooperative>(args, stream);
    case 2: return launch_k<type, 2, Fused, Cooperative>(args, stream);
    ...
```

with `kMaxVectorColumns = 8` (`ggml_bridge.h:61`), so a decode of one column and a decode of two
**both take the vector path** - and then take *different kernels*, because the kernel is templated on
the column count. `t == 1` runs `launch_k<…, 1>` and `t == 2` runs `launch_k<…, 2>`.

That is the mechanism behind every observation in this note:

* the difference is tiny, appears in every projection, and is present from the first round that carries
  two lanes - which is exactly what a differently-scheduled but mathematically equivalent kernel gives;
* it is route-independent (dense and sparse both go through these projections);
* it needs no cache, no fork and no shared state, which is why `--no-prefix-reuse` never helped;
* it is invisible to the op-level tests, which compare a kernel against an oracle or a single-shape
  reference, never `t == 1` against `t == 2` column by column.

### Next: decide whether the two specialisations are bitwise equal per column

Read `launch_k` (`ggml_bridge_vec.cuh`, above 1055) and answer one question: does the `kCols == 2`
kernel compute each column's dot product with the same k-loop and the same partial-sum tree as
`kCols == 1`, or does it interleave the columns?

* If the per-column accumulation is **identical**, the difference is elsewhere and this is a dead end -
  cheap to rule out by comparing one column of a two-column call against a one-column call at the op
  level, which is the unit test the suite is missing.
* If it **interleaves** (vectorised loads across columns, a shared reduction), that is the whole defect,
  and the fix is to make the column count not change the arithmetic: either compute columns
  independently with the `kCols == 1` reduction, or pad to a fixed width so both callers run the same
  kernel.

Either way the test that should exist is `launch_columns(..., 2)` compared **column by column** against
two `launch_columns(..., 1)` calls - the batch-invariance test the op suite never had, and the reason
this survived every previous round of op-level verification.

### The first divergence is produced by the Hyper-Connection input projection (measured 2026-12-11)

With the probe finally counting columns as `width * batch` and carrying each column's position, the
comparison is valid, and it names a point instead of a region:

```
inp    (residual entering block 0)    first difference: layer 4, position 24
mixin  (output of hyper_input)        first difference: layer 0, position 24
sub    (output of the mixer)          first difference: layer 0, position 24
```

Read against the order the probes run in - `inp`, then `hyper_input`, then `mixin`, then the mixer, then
`sub` - that says:

* **position 23 does not differ anywhere**: the first batched round is bit-identical to the solo run.
* at **position 24, layer 0**, `inp` matches and `mixin` differs. Nothing between them but
  `hyper_input`.

So the first arithmetic difference in the whole model is produced by the **Hyper-Connection input
projection**, from an identical input, in a round that carries two lanes. That is a projection - a GEMM
over `[hidden * streams, width * batch]` - so the natural explanation is the one this note has been
circling: the tile and reduction shape follows the column count, so a batch of two sums in a different
order from a batch of one.

This also explains why position 23 matched: it is the round where both lanes are alone (the second
request is still prefilling), and position 24 is the first round that actually carries two columns.

### Next

`hyper_input` is one call in `text.cpp` and its kernel is a shape-selected linear. Confirm by hashing
its input and output directly (they are `scratch.normed`/`scratch.mixed`) and then compare the tile
selection for one column against two: if the kernel picks a different tile width for `columns == 2`, the
fix is to make that selection independent of the column count - the same rule that makes a batched
reduction reproducible.

### Instrument state at the end of this session

The probes currently in the tree (`1d4fb04` and earlier) are the ones that work: per-column, with the
column's position, in the layer body (`[sub]` on the mixer output, `[mixin]` on its input) and per block
(`[layer]`). The position print for the block-entry probe (`[inp]`, the residual entering block 0) was
started in this session and reverted before it built: it needs its own `pos` vector inside the lambda,
which the edit put in the wrong lambda and left the file uncompilable. That is a five-line change and
the obvious first task for the next session, because `[inp]` is the probe that decides whether the
divergence starts in the embedding or in the block-entry normalisation.

Two instrument faults have now cost whole rounds, both of the same kind - an observable that silently
measured something other than what it claimed:

1. a harness that compared three *empty* responses and reported "SAME" (fixed: the harness now refuses
   to compare unless all three continuations are non-empty);
2. a column count taken from `ne[1]` (width) instead of `ne[1] * ne[2]` (width times batch), which
   hashed a batch of two as a single column and produced a convincing "differs from the first block"
   bisection that meant nothing.

Before the next measurement, check the instrument the same way the arithmetic is checked: print the
counts and positions it used, and confirm they are the ones expected.

### The probe counted columns in the wrong dimension (found and fixed 2026-12-11)

A decode tensor is `[hidden, width, batch]`: a lane's column lives in `ne[2]`, and the number of columns
is `width * batch`. The probe used `ne[1]`, which is `width`, so for a batch of two it hashed **both
lanes as one column** and divided the plane size by one. Every "a batch of two differs from a batch of
one" reading taken before this fix - including the whole "differs from the first block" bisection - was
comparing a two-lane hash against a one-lane hash.

Fixed, and the comparison is now genuinely per lane (`cols=2, c=0` against `cols=1, c=0`). It still
reports a difference at every layer from block 0's input onwards, which is now the interesting part:

```
inp   round1 lane0: differ at [0, 1, 2, 3, 4, 5]  (n=40/40)
mixin round1 lane0: differ at [0, 1, 2, 4, 5, 6]  (n=30/30)
sub   round1 lane0: differ at [0, 1, 2, 3, 4, 5]  (n=39/40)
```

`inp` is the residual **entering** block 0, which for the first decode round is the embedding of the
same token at the same position in both runs. Two readings are possible and they must be separated
before any conclusion: the embedding really is batch-dependent, or the two runs are not processing the
same token/position in their first round and the comparison is still not aligned.

The next measurement removes the ambiguity by construction: print the **token id and the position**
next to `inp`, so a difference can be attributed to the arithmetic rather than to the two runs looking
at different inputs.

### Bisected to the entry of the first block (measured 2026-12-11)

Two more probes inside the layer body, hashed per column, comparing a batch of one with a batch of two
at the same position:

```
[sub]   (mixer output)   layers differing [0, 1, 2, 3, 4]  matching []  (n=40)
[mixin] (mixer input)    layers differing [0, 1, 2, 4, 5]  matching []  (n=30)
```

The **input to layer 0's mixer already differs**. Block 0 of Qwen4 is a GDN block, so that clears GDN's
own kernels from being the origin: whatever moves the numbers happened before the first block's mixer
ran. In this architecture that leaves the embedding and the block-entry Hyper-Connection normalisation
(`hyper_input`), and nothing else.

That is as far as this round got; the next probe is one step earlier - hash `*current` immediately
before `hyper_input` at layer 0 - and if that already differs, the embedding is the origin and the
search is over the vocabulary projection rather than the transformer.

Note on method, since it cost several rounds: the earlier probes hashed a *fixed prefix of columns* and
then whole rounds, which for a batch packed several lanes into one hash and made every comparison
meaningless. What finally works is exactly what is now in the tree - **one hash per column, with the
column's position, compared at the same position between a batch of one and a batch of two**.

### What this implies for the search

The difference is in a reduction whose shape follows the batch. Qwen4's batched decode carries
`[hidden, width, batch]` through every block, so the suspects are the ops that reduce over the `batch`
axis or vectorise across it: the GDN input projection and its recurrence, the MoE grouping, and the
linear/GEMM tile selection. The op-level tests that "passed" fed lanes distinct data of equal shape -
which cannot see a reduction whose order changes with the batch dimension, because identical shapes
reduce identically whether the data differ or not.

The measurement that would settle it needs the same treatment as above but one level down: hash the
input to each of those ops and its output, per column, for a batch of one and a batch of two at the same
position. The first op whose output differs while its input matches is the one.

### Also cleared: my own PLE batch staging, and the hash probe is now per column

Two more A/B runs, each with only one switch changed:

```
batch PLE staging off   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
batch PLE staging on    lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

So the `advance_ple_history` + `unstage_ple_state` that now run for every lane of a batched round (they
used to run only for a single-lane round) are **not** the cause. That change stays as committed.

`NINFER_PROBE_LAYER` now emits one hash **per column** (`[layer] dec L=… cols=… c=… h=…`) instead of one
hash over a fixed prefix of columns. The fixed prefix was wrong for this: a batch of two packs two lanes
into exactly the columns being hashed, so the hash mixed them and could never be compared with a solo
run, which has one lane in one column.

It still needs two things before it can answer the question: the **position** of each column in the
line, and a way to line a batched round up with the solo round that reaches the same position. Without
that the two runs produce hashes that cannot be matched, which is exactly what the first collection
showed.

### The dense route diverges identically, and two different prompts isolate the earlier lane

Two more runs of the harness, one knob at a time:

```
sparse, identical prompts   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
dense,  identical prompts   lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
dense,  distinct  prompts   lane a == lane b: NO  | solo == lane a: NO | solo == lane b: yes
```

Three things follow.

1. **The sparse route is not involved.** `--qsa-dense`, which never touches the indexer, the pool
   selection or `sparse_attention`, reproduces the defect exactly. Everything cleared at the op level
   for the sparse route is cleared for the dense one too, and the defect lives in the part the two
   routes share.
2. **It is not "two identical requests".** With two *different* prompts, the second lane reproduces its
   own solo run exactly and the **first** lane is the one that moves. So the trigger is sharing a round,
   not sharing a prefix - which also finally explains the identical-prompt case: both lanes are in the
   batch, so both move, and they move the same way, which is why they agree with each other.
3. **Which lane moves is the one that was already running.** The lane that arrives later is unaffected;
   the lane whose round gets a second member is the one whose arithmetic changes.

### What that leaves

The defect is in the orchestration both routes share, and it is triggered by a round serving more than
one lane. The strongest remaining candidate of that shape is **workspace aliasing**: `work_` is one bump
arena, a batched round allocates per-lane buffers from it, and a block handed to one lane can land
inside a buffer another lane still reads. The sparse path already carried a `while (clashes(...))` retry
loop for exactly this reason (removed when the split-K partials moved to a Program-owned buffer), so the
hazard is known to exist in this codebase.

The check is to print the arena offset and size of every buffer a batched round allocates, per lane,
and look for a range that is live for one lane and handed out again for the other.

### The lanes really are at different positions, and one latent bug was found there

`NINFER_PROBE_POS=1` prints what a batched round is built from:

```
[pos] row=0 lane=0 pos=27 envelope=28
[pos] row=1 lane=1 pos=25 envelope=28
```

Confirmed: one round, two lanes, **different absolute positions**, one shared envelope. That is the
shape the defect needs and the shape no op-level test covered.

Chasing it found a latent bug: `sparse_attention_chunk_kernel` derived a column's in-round cell from
`positions[0]` (`index >= first_position && index < first_position + tokens`) and offset into `new_k`
by `index - first_position`. That is right for a verify round of one request, where the columns are
consecutive positions, and wrong for a batch at different positions - a lane below the first lane's
position had its own fresh cell classified as a cache cell. Changing it to `index == pos` with the
column offset `t` was correct and **changed nothing**: the cache has already been appended to by the
time attention runs, so both routes read the same K/V. It was reverted rather than kept, because a
change that cannot be shown to matter is a change that has not been justified - but it is worth
knowing the kernel depends on that append-before-attend ordering.

So the envelope and this ordering are both cleared of being the cause. What is left is the one thing
that differs for a lane in a batch and not in its solo run: the round computes for several lanes at
once, and something in that composition - not the positions, not the cache - moves its logits.

### It starts on the round where the second request joins (measured 2026-12-11)

Sweeping the requested output length in the in-process harness, everything up to twelve tokens agrees
and the first difference appears at **thirteen**:

```
tokens=1..12   lane a == lane b: yes | solo == lane a: yes | solo == lane b: yes
tokens=13      lane a == lane b: NO  | solo == lane a: NO  | solo == lane b: yes
tokens=14, 16  lane a == lane b: yes | solo == lane a: NO  | solo == lane b: NO
```

That shape is informative in itself. At thirteen the two lanes disagree **with each other**, and only
from fourteen do they agree again while both differ from solo. The natural reading is that thirteen is
the round in which the second request stops being alone and joins the first one's batch: before that
they are two separate single-request runs (hence identical), and at that round one lane is mid-flight
while the other is not.

So the defect needs a **batched round whose lanes have different absolute positions**, which is exactly
the case the round machinery has to handle through `CausalAttentionExecutionEnvelope` (built from
`maximum_frontier + 1`) and `valid_columns` (per lane). That is where to look next, and it explains why
every op-level test passed: they were fed lanes with distinct *data* but the same shape, not lanes at
different positions in one round.

### Next

Instrument the batched ordinary decode in-process (safe here, no request to cancel): print each lane's
`cache_positions`, its `valid_columns`, and the envelope the round was built with, for the round where
two lanes have different frontiers. Compare the logits of the late-joining lane against its own solo run
at the same step.

### The prefix cache is not the cause - the batch shape is (measured 2026-12-11)

Running the in-process harness with prefix reuse turned off reproduces the divergence **unchanged**:

```
with reuse:     solo ... 15346 51123 2029 8559 279   lanes ... 15346 2029 303 51356 321
without reuse:  solo ... 15346 51123 2029 8559 279   lanes ... 15346 2029 303 51356 321
```

Same tokens, same first difference at position 13. So the whole `§21b` chain - "two identical requests
compete for a shared prefix, resume at different frontiers, and that changes the answer" - **does not
hold in this harness**. It described something real on the serving path, but not the arithmetic defect.

What is left is smaller and much easier to attack:

> A batch of two computes different arithmetic from a batch of one, for the same request.

That also re-reads the earlier evidence: `--no-prefix-reuse` "fixing" it on the server was a change of
*scheduling* as much as of caching, and the lane alternation, the frontier differences and the fork
trace were all symptoms of which path a request happened to take, not of the arithmetic itself.

### The probes are usable again

Every diagnostic switch that made the serving path cancel its requests is harmless here, because there
is no request to cancel: `NINFER_PROBE_STATE`, `NINFER_PROBE_LAYER` and `NINFER_PROBE_FORK` can be set
around this harness and their output goes straight to the terminal. That is where the next measurements
belong - per-layer residual hashes for a batch of one against a batch of two, on the same prompt, with
nothing else in the way.

### A usable reproduction at last: the Engine, not the server (2026-12-11)

`tests/models/qwen4_moe/test_engine_batch_invariance.cpp` drives two identical greedy requests through
the Engine API, with no HTTP, no curl and no cancellation, and it reproduces the defect in one run:

```
solo   (16): 271 760 6511 314 6124 369 25358 13 1061 369 264 15346 51123 2029 8559 279
lane a (16): 271 760 6511 314 6124 369 25358 13 1061 369 264 15346  2029 303 51356 321
lane b (16): 271 760 6511 314 6124 369 25358 13 1061 369 264 15346  2029 303 51356 321

lane a == lane b: yes | solo == lane a: NO | solo == lane b: NO
```

    NINFER_BATCH_INVARIANCE_ARTIFACT=/path/model.ninfer \
    ./build/tests/ninfer_qwen4_batch_invariance_test

It prints and succeeds by default so the reproduction stays usable while the defect is open, and
asserts `solo == lane a == lane b` only when `NINFER_EXPECT_BATCH_INVARIANCE` is set.

Note the signature, which is sharper than anything the server produced: **both lanes agree with each
other and both differ from the solo run**, first at position 13 (`51123` against `2029`). So the batched
execution is deterministic and internally consistent - it is simply not the same arithmetic as a
single-request run. That is the batch-shape reading, and it is testable in seconds instead of minutes.

The server path remains unusable for measurement (previous section), and it also disagrees with this
harness about *which* output is the odd one out, which is itself worth remembering: conclusions drawn
from the server run should be re-derived here before they are trusted.

### The probe switch itself cancels every request (measured, 2026-12-11)

Measured back to back on the same build, changing nothing but the environment:

```
NINFER_PROBE_FORK=1   pk4: INVALID (empty response: 0/0/0)   pub=0 plan=0
unset                 ok4: len 160/160/160 | lane1==lane2 DIFFER | serial==lane1 SAME | serial==lane2 DIFFER
```

So it is not that the probes fail to fire: **turning them on cancels every request** (`cancelled |
output 0 | cache 0 | TTFT ~600 us`) before the probe sites that are supposed to print are reached. The
`[fork]` lines still appear (8 of them in the run), so the switch does reach `state_store`; `[pub]` and
`[plan]` never do.

That makes the serving path unusable as the place to instrument this defect. The `[ckpt]` probes that
called `hash_linear_slot` were removed and the `[pub]` probe was wrapped in `try/catch` first, which did
not change the behaviour, so the failure is not an exception from the hashing.

**Next attempt should not add diagnostics to the serving path at all.** Two options that avoid it: a
diagnostic build that writes the probe output to a memory ring drained at shutdown instead of `stderr`,
or the in-process `engineprobe` the owner already runs, where the probe can be a plain `fprintf` between
Engine calls with no request cancellation involved.

### A probe that does not fire, and what was checked

`NINFER_PROBE_FORK` no longer prints `[plan]` or `[pub]` lines in this build - `pub=0 plan=0` over a
full pair run, and also over a *single* request. Everything that would explain a missing print has been
checked and ruled out:

| checked | result |
|---|---|
| the code is still in the tree | `grep -c NINFER_PROBE_FORK prefill.cpp` = 3 |
| the format string is in the binary | `strings ninfer-serve` contains `[plan] lane=%u ... slot=%d` |
| the variable reaches the process | `/proc/<pid>/environ` shows `NINFER_PROBE_FORK=1` |
| it is not behind a condition | the print is unconditional inside `start_sequence` |
| it is not a buffering artefact | `fprintf(stderr, ...)` is unbuffered |

So the conclusion has to be that **`start_sequence` is not on the path this request takes**, even though
`commit.cpp:115` calls it during materialization. That is the next thing to establish, and it is cheaper
than any further work on the defect: put a bare print at `advance_prefill`'s entry (a site a served
request certainly reaches) and one at `start_sequence`'s entry, and see which appears. Until the probe's
reachability is understood, no measurement built on it can be trusted - the earlier `base=25 / base=23`
numbers came from a build where it did fire, and that is a real difference worth explaining.



Work on this stopped on 2026-12-11 by the owner's direction, to prioritize prefill performance. Read
this box first; the whole investigation is `§21b`-`§21o` below.

**Where it stands.** Two identical requests that overlap resume from **different positions** -
measured, not inferred:

```
[plan] lane=0 reuse=2 base=25 prompt=29 private=1 shared=0 shared_frontier=-1
[plan] lane=1 reuse=5 base=23 prompt=29 private=0 shared=1 shared_frontier=23
```

Lane A resumes at 25 through a *private continuation*, lane B at 23 through the *shared prefix
catalogue*. `serial` (base 0) agrees with lane A; lane B is the one that differs. So the suspect is the
**catalogue entry at frontier 23** - its KV/state does not appear equivalent to a faithful record of
the same prefix - and not the floating-point association, which was the previous reading and is
withdrawn: base 0 and base 25 agree, so association is not what moves the answer.

**Already excluded, each with a measurement in §21b-§21o:** the sparse/dense route, every op-level
kernel (attention, MoE, indexer, GDN projection and recurrence), state-slot capacity, the fork payload
copy (found missing, now fixed), illegal slot release and reuse, PLE staging and write-back (two bugs
found and fixed), the prefill tail hidden written into the shared read image (fixed), and
freeze-without-rebind (withdrawn - both placements do rebind).

**Six real defects found and fixed along the way**, all on this branch: the PLE staging slice being the
constant 0 for every sequence in prefill; PLE write-back only running for a single-lane round;
`copy_tail` writing into the image being forked from; the `Ordinary` branch settling a fork without
copying; the fork sites never copying their payload; and the per-step upload using a process-wide
pinned buffer.

**Next measurements, in order:**

1. At the shared publication in `capture.cpp`, print `shared.frontier`, the KV's
   `committed_frontier(sequence.kv->text)`, and `sequence.ledger.size()`.
2. If those disagree, the recorded frontier is not the frontier that was captured, and that is the bug.
3. If they agree, hash the shared prefix's state at publication and again at every fork naming it, and
   compare against a state captured at the same frontier on the private path.

**Three fix attempts were tried and reverted**, each with its reason recorded: quantizing the resume
position in `materialization.cpp` (HTTP 500 - reservations already made); quantizing it after the
selection block in `request_plan.cpp` (engine refused to start - capture groups already computed); and
disabling prefix reuse for greedy requests (made all three requests differ - unexplained, and the
`temperature` check it depended on was never verified). **Measure before editing.**

§1-§7 record the original observation on the H20 host. §8 onwards is the follow-up on the RTX 4080
SUPER (sm_89) tree, where the divergence was reproduced, attributed to concrete code, and partly
fixed.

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

Note what the dense route implies for the batched decode path itself: `attn_mix` only takes the
sparse selection when `active_sequence_batch_ == 1` (`execution/text.cpp`), so a decode round with
two or more lanes always runs `causal_softmax_attention`. That is why both routes agree on the
batched side.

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
  the contract being violated here. `tests/models/qwen3_5/test_engine_verify_batch_real.cpp` asserts
  exactly that ("concurrent decode diverged from solo decode") and **fails on this artifact** (§9).
- Measurement noise on this box is large, but this particular comparison is not a timing
  measurement - it is exact string equality, so the evidence is solid.
- The serving path defaults to `--max-concurrency` sized from the device state slots; the runs above
  forced 2 and 3 explicitly.

---

## 8. Reproduction on the RTX 4080 SUPER / sm_89 tree (2026-12-10)

Machine: RTX 4080 SUPER 32 GiB, CUDA 13.4, `build-4080s` (Release, `CMAKE_CUDA_ARCHITECTURES=89`),
artifact `out/qwen4_35b_a3b_q4e_q8.ninfer`. The Windows tree has no `/tmp` or `build-verify`; the
commands are the same with local paths:

```powershell
.\build-4080s\apps\ninfer-serve.exe out\qwen4_35b_a3b_q4e_q8.ninfer --max-context 8192 `
  --port 8099 --host 127.0.0.1 --kv-dtype bf16 --max-concurrency 3 --greedy `
  --default-max-tokens 48 --no-prefix-reuse --no-cuda-graph
```

Three findings changed the analysis:

1. **`--no-prefix-reuse` is required to see a stable reference.** With prefix reuse on, a repeated
   request reports `usage.prompt_tokens_details.cached_tokens = 25` and computes only the last 4
   prompt tokens, and its answer differs from the first (cold) run. That is a *separate* instance of
   the same class (the numbers depend on how the prompt was processed, not only on the prompt).
2. **The divergence is engine-wide, not Qwen4-specific.** Ten prompts, each run alone and as one
   lane of a two-lane batch, greedy, 48 tokens:

   | artifact | diverging prompt pairs |
   |---|---|
   | `qwen4_35b_a3b_q4e_q8` | 6/10 (before and after the §9 fix) |
   | `qwen3_8_27b_a8` | 5/10 before the §9 fix, 2/10 after |

3. **The repository's own invariance test fails on this artifact.**
   `ninfer_qwen3_5_verify_batch_real_test` with `NINFER_TEST_ARTIFACT=<qwen4 artifact>` prints
   `concurrent decode diverged from solo decode (draft 0)` and differs at the **second** generated
   token. The same test passes on `qwen3_8_27b_a8`, so a single fixed prompt is a weak instrument -
   the property needs a prompt sweep, not one marker prompt.

## 9. Root cause A (fixed): the GDN input convolution's schedule is keyed on batch size

Stage dumps of one decode step (`NINFER_DUMP_DECODE`, per-layer and per-stage checksums of the
hyper residual, the GDN controls, `q/k/v/z`, the recurrent output and the per-head recurrent state)
located the first divergence at **layer 0, first decode step, stage `gdn_qc`** - the GDN input
projection with convolution. `z` matched while `q/k/v` did not, i.e. the projection matrix product
agreed and the depthwise convolution did not.

The reason is a plan decision, not a numerical accident:

```cpp
// src/ops/gdn_input_proj/q8/q8_gdn_input_plan.cpp
Q8GdnInputConvPlan q8_gdn_input_conv_resolve_plan(problem, batch_size) {
    if (batch_size > 1) { return {Materialized}; }        // batched decode
    if (problem.cols == 1) { return {DecodeFused}; }      // decode alone
    ...
}
```

`DecodeFused` convolves the projection's **FP32 accumulator** inside the epilogue; `Materialized`
projects into a **BF16 plane** and convolves that. The same sequence therefore convolves a different
value depending on whether it decodes alone or shares the round, and the published history `p`
carries the difference into every later step. `q4_q5`, `nvfp4` and `fp8` planners contain the same
`batch_size > 1 -> Materialized` switch.

Fix (`src/ops/gdn_input_proj/gdn_conv.cuh`): the shared epilogue now rounds the projection to the
stored BF16 value (`gdn_conv_projection`) before convolving and before publishing history, so every
fused route computes what the materialized route computes. This is the value the materialized route
already used, so no route becomes less accurate than the shipped batched path.

Evidence: after the fix the stage dumps show `gdn_qc/kc/vc/z` bitwise equal between the solo and the
batched run at the first decode step; the op tests (`ninfer_gdn_input_proj_conv_snapshot_test`,
`..._conv_record_test`, `..._gdn_input_proj_test`) stay green including their FP64 references; the
27B prompt sweep drops from 5/10 to 2/10. Qwen4 stays at 6/10 because of §10.

## 10. Former suspect (ruled out): a lane's GDN recurrent state depended on its position in the round

> Ruled out in §16: the single-sequence and batch recurrence paths agree bit for bit, and the two
> lanes of one batch agree with each other.

After the §9 fix, the first divergence moves to the **recurrent output** of the next GDN layer, with
`q/k/v/g/beta` bitwise equal and the first 16 bytes of the recurrent state equal. Two identical
prompts in one batch (a *twin* round) reproduce it deterministically:

```
row 0 (lane A) recurrent state hash  ee82c68e...   == solo run
row 1 (lane B) recurrent state hash  8505aa48...   != solo run
```

Per-head state sums show the difference is 1e-4..5e-3 relative on some heads and exactly zero on
others, i.e. a *numeric* difference, not a stale or mis-indexed slot:

```
row 0  head1 0.841874   head3 2.21437   head4 0.38649   head5 identical
row 1  head1 0.842147   head3 2.21499   head4 0.39123   head5 identical
```

Ruled out for this stage: prefill chunking (`--prefill-chunk 4096` gives the same hashes), the
context cache (`--no-prefix-reuse` is already set), row 0 (always equal to the solo run, for both
prompts), and the recurrent kernel's coordinate mapping (per-`blockIdx.y` row, per-row state slots -
it has no cross-row reduction). So the difference is introduced while the state is *produced*, i.e.
by the chunked prefill/state-passing arithmetic or by which of them ran for that lane, and 1e-4 is
the scale of an FP32 accumulation-order difference, not of a BF16 rounding.

This is the remaining cause of the Qwen4 divergence and it is not a one-line change: chunked state
passing has to become independent of how the prefill was divided (fixed chunk-boundary-free
accumulation, or a canonical WY representation), which is the same "make the reduction order a
function of the request, not of the schedule" work the rest of this document describes.

## 11. Former suspect (ruled out): the GDN input projection's schedule is keyed on aggregate columns

> Ruled out in §15: dispatching the single-column kernel per lane leaves the batch split unchanged.

> Tested and ruled out in §15: a one-token decode step runs DecodeR8Direct with one request and
> SplitKMmaDirect with several, but dispatching the single-column kernel per lane leaves the batch split unchanged.

The projection itself is planned by column count (`DecodeR8Direct` at `cols == 1`,
`SplitKMmaDirect` at `2 <= cols <= 96`). A batch of `B` decode lanes has `cols == B`, so the solo and
the batched case run different GEMM kernels. Their BF16 *outputs* agree (int8 dot products are
exact, and the §9 rounding makes the convolution agree), but their FP32 accumulators differ below one
BF16 ulp, and that difference is visible through the published history `p` for the channels that
straddle a rounding boundary. A bitwise output test can therefore pass while the state drifts, which
is what the twin round in §10 shows after one step.

Closing this means either dropping the decode-shaped projection route (it exists for a reason) or
making both schedules accumulate the 64 group scales in the same order. Either is a performance
decision, not just a correctness fix, so it needs an explicit product call.

## 12. Long-context repeats, KV quantization, and what is still open (2026-12-10, later)

The same investigation continued against the KV quantization work. Its findings are recorded here
because they are the same class of defect and they gate every quantized-KV decision.

### 12.1 Measured `--kv-dtype` matrix on this artifact (sm_89)

Same artifact, same corpus (29,413 tokens, `--context 2048 --stride 1024`, `ninfer-perplexity`), and
"natural-text prompt, four greedy repeats":

| `--kv-dtype` | mean NLL | perplexity | 4 natural-text repeats | status |
|---|---|---|---|---|
| `bf16` | 2.045296 | 7.731447 | identical | supported |
| `int8` | 2.043429 | 7.717024 | identical | supported |
| `fp8` | 2.043360 | 7.716496 | identical | **experimental switch removed** |
| `rk8v4` | 2.044051 | 7.721830 | 2 distinct / 4 | selectable, startup warning |
| `rk4v4` | 2.046211 | 7.738528 | 2 distinct / 4 | selectable, startup warning |
| `rk4v4-e8` | 2.045454 | 7.732667 | 2 distinct / 4 | selectable, startup warning |
| `rk2v4-e8` | 2.066975 | 7.900884 | 3 distinct / 4 | selectable, startup warning (worst) |
| `nvfp4`, `k8v4` | - | - | - | refused: compute capability 12.0 |

The corpus is repetitive documentation prose, so the perplexity spread is small and this table ranks
nothing; it exists to show that every quantized mode is now *measurable* (the `ninfer-perplexity`
`--kv-dtype` list used to omit the four rotated variants) and that their cost is on the order of 1%.

**fp8 no longer needs `NINFER_EXPERIMENTAL_FP8_KV`.** Its stated reason was "the Qwen4 sparse gather
has no deterministic fp8 decode yet", but the drift is not fp8-specific: bf16 drifts on the same
prompt, `--qsa-dense` drifts too, and on natural text bf16/int8/fp8 are all reproducible. fp8 scores
the same perplexity as int8 and passes the real-artifact causal-score check
(`ninfer_qwen3_5_score_real_test`, 1537-token windows, fp8 KV). The shared gap stays tracked in this
note instead of being pinned on one dtype.

**The four rotated-int4 modes stay selectable but warn once at startup.** They already diverge on a
natural-text repeat, where bf16/int8/fp8 do not, and `rk2v4-e8` is the worst of the set by
perplexity. Their output is still a well-formed greedy continuation - the divergence is only visible
when the *same* greedy request is repeated, and a single request has nothing to compare against - so
`planning/startup.cpp` prints a warning instead of refusing the mode.

What the drift does and does not affect, from the measurements in this note:

| scenario | affected |
|---|---|
| one request, any dtype | no - the continuation is a valid greedy path for the numbers it computed |
| repeating the same greedy request at long context | **yes** - can differ; on a tie-heavy prompt (repeated sentences) every dtype drifts, on natural text only the rotated-int4 modes did |
| temperature sampling | masked - the sampler's own randomness dominates a logit shift of a few 1e-3 |
| session save/restore, prefix-cache replay | **yes** - replaying a retained prefix continues differently from the uninterrupted run (`cache_n 0` vs `25` measured in section 12.2) |
| speculative decoding | output stays valid (acceptance is recomputed against the target each round); only the acceptance rate, and therefore the speed, can wobble |
| evaluation and regression suites | **yes** - a run is not reproducible, so a diff cannot be attributed to a change |
| crash risk | one intermittent access violation was observed once in the fp8 scoring test, and `compute-sanitizer --tool initcheck` reports ~4e5 uninitialized reads (first ones in `bf16_linear_generic_kernel`), so "only a wording difference" is not yet a safe assumption at untested shapes |

### 12.2 Long-context repeats are not reproducible for *any* dtype

One ~3.9 k-token prompt, greedy, `--no-prefix-reuse --no-cuda-graph --max-concurrency 1`, repeated:

- `bf16`, `int8`, `fp8`, `rk8v4`, `rk4v4`, `rk4v4-e8`, `rk2v4-e8` all drift on a tie-heavy prompt
  (repeated sentences); on natural text only the four rotated-int4 modes did (§12.1);
- `--qsa-dense` still drifts at >= 2 prefill chunks; single-chunk prompts (< 512 tokens) do not;
- `max_tokens=1` is stable; the first differing token appears later, so the drift enters during
  prefill and is amplified by the indexer's discrete selection;
- the pattern is *deterministic*, not random: repeating the same request sequence in two fresh
  processes reproduces the same group sequence (e.g. `0,1,2,0,1,2,0,1`).

### 12.3 Root cause 1 (fixed): the masked top-k resolved ties by thread arrival order

`indexer_topk_masked_radix_kernel` (`src/ops/kernel/indexer.cuh`) selects the pools strictly above a
radix `prefix` and then filled the remaining slots from the scores exactly equal to it with

```cpp
// ties take whichever rows the threads reach first
const std::int32_t slot = atomicAdd(&filled, 1);
```

so *which* tied pools were selected depended on thread scheduling. A repeated prompt (logs, code,
templates - the engine's own long-prompt fixture is repeated prose) gives hundreds of pools the same
score, so two identical requests selected different cell sets and their greedy continuations parted
company. The reference indexer states the rule: the best blocks with **"ties to the lower block
index"**, and it writes selections in increasing order for the same reason.

This explains the split between prompt shapes measured here:

| prompt (~3.9 k tokens) | 6 greedy repeats |
|---|---|
| one sentence repeated 140 times (mass ties) | DRIFT, 3 distinct continuations, deterministic 3-cycle |
| varied prose (no ties) | deterministic |

Fix: each tied row now gets its rank within the tied set (chunked exclusive scan over 512-row
chunks) and only ranks below the remaining count are written, so the lowest indices win; the
existing bitonic sort still orders the result by score with ascending index. Verified two ways:

- new `tests/ops/test_indexer.cpp::run_topk_masked_ties` asserts the rule and repeatability. On the
  pre-fix kernel it fails with `selection 0 1 2 3 4 5 6 7 32 33 34 35 36 37 38 39` - the first eight
  tied rows of one wave, then eight of another; with the fix it selects `0..15` and four repeated
  calls agree;
- the same three cases pass in a standalone check linked against the shipped `ninfer_ops.lib`.

### 12.4 Root cause 2 (fixed): `stage_ple` undid its own state reset

The tie fix was necessary but not sufficient, and the residual difference turned out to sit in the
PLE layer rather than in layer 0:

- with per-stage hashes (input residual, hyper-connection `normed`/`low`/`mixed`, GDN `qkv`/`z`,
  conv `q`/`k`/`v`, recurrent output, `linear_add`, MLP output), **layer 0 is byte-identical across
  requests in all three prefill chunks**, including requests whose *predecessors* differed;
- the first difference is layer 1's **input residual**, and layer 1 is the PLE layer
  (`ple.layers = [2]`). Everything from layer 1 on then differs, which is why every later probe,
  including the first decode step's indexer selection, had looked like an independent defect.

`execution/ple_stage.cpp` zeroed the program's staging plane for a starting sequence and then called
`stage_ple_state`, which copies the **sequence's own** buffer into that same plane:

```cpp
if (start_position == 0 || !runtime.state_ready) {
    cudaMemsetAsync(runtime.state_stage.p, 0, state_bytes, stream);   // zeroed ...
}
stage_ple_state(runtime, stream);   // ... and immediately overwritten from the sequence buffer
```

So the zero was dead: a fresh request ran its first PLE round with the *previous* request's
convolution state, its PLE injection differed, and the continuation diverged from layer 1 on. That is
exactly the observed shape of the bug: prompt-shape dependent (a tie-heavy prompt amplifies a small
hidden-state difference into a different argmax), predecessor dependent, deterministic per request
index (a fixed point cycle of "start from the last request's tail"), dtype independent, and invisible
on natural text where the margin is wide.

Fix: stage the sequence's state into the planes **first**, then zero both planes when the sequence
starts from scratch (the body reads the staging plane, and `stage_ple_state` copies the other one at
the next round).

Verification on this artifact (`--no-prefix-reuse --no-cuda-graph --max-concurrency 1`, greedy):

| workload | before | after |
|---|---|---|
| repeated-sentence prompt (~3.9 k tokens), 24 tokens, 6 repeats | 3 distinct continuations | **6/6 identical** |
| the same prompt, 64 tokens, 4 repeats | - | 2 distinct / 4 (residual, see §12.7) |
| natural prose prompt (~3.7 k tokens), 24 tokens, 4 repeats | identical | identical |
| serial repeat of two short prompts on a 2-lane server | - | identical |

### 12.5 What upstream does differently (reference design)

`iamwavecut/ninfer-all` (`master` and `dev/rebase-698`, reachable through the local proxy) implements
the same model family with a cleaner QSA contract (`include/ninfer/ops/qsa_indexer.h`):

- "the min(512, blocks) best blocks, **ties to the lower block index**" - the tie-break is part of the
  contract, so a selection is reproducible;
- "writes each query's selected blocks **in increasing order**" - the cell order does not depend on
  the scoring order;
- "Pooled keys are deterministic functions of the cached raw keys: **an engine caches `K_b` once per
  completed block**" - pools are written once and never rebuilt, so no rewind path can perturb them.

Our fork's `rewind_indexer_sequence` re-derives pools and the carried tail from the token ring, which
is exactly the kind of rebuild that can make a repeated request differ. Adopting the upstream shape
(pool once per completed block; explicit lower-index tie-break; increasing cell order) is the design
target for this fix, not a local patch.

### 12.6 Also found

`ninfer-perplexity` cannot score this artifact at all: `text/layers/1 prefill columns=1024:
text/layers/ple: the round has no staged n-gram embedding`. The offline CausalScoring route does not
stage PLE for Qwen4, so there is currently **no perplexity-based quality metric** for any KV dtype;
`tools/eval` (45 tasks against a served endpoint) is the only available quality gate.

### 12.7 State at handoff (2026-12-11) and what is still open

Fixed and verified in this tree:

- the masked top-k tie rule (§12.3), with an op test that fails on the pre-fix kernel;
- the GDN input convolution schedule (§9), which made a batch of one and a batch of N pick different
  arithmetic;
- Qwen4 CausalScoring (§13): the route now stages PLE, so `ninfer-perplexity` scores this artifact;
- the PLE staging order (§12.4), which made a fresh request inherit the previous request's PLE
  convolution state and was the remaining cause of the long-context drift;
- the fp8 KV gate is gone and the rotated-int4 modes warn (§12.1).

Still open, in the order I would attack them:

1. **A residual difference survives at longer generations** (§12.4): with the PLE state fixed a
   repeated-sentence prompt is stable for 24 tokens (6/6) but still produces two distinct
   continuations in four 64-token repeats. The same class of bug ("a per-sequence buffer that the
   previous request leaves behind") is the first thing to check, in this order: the PLE *history
   ring* (`runtime.history` is only bounds-checked by `rewind_ple_state`, never cleared), the
   indexer's 32-token ring (`reset_indexer_sequence` clears the counters but not the contents), and
   the GDN conv/recurrent planes at *decode* time. A useful discriminator is the predecessor test
   from §12.4: interleave a short request between the long ones and see whether the two variants
   collapse into one.
2. **The real-artifact scoring test crashes intermittently on Qwen4** (error codes `0xC0000005` and
   `0xC0000374`, i.e. access violation and heap corruption) while `ninfer-perplexity` runs many
   windows without crashing. GPU memory is clean under memcheck (0 errors), so the fault is
   host-side. The PLE staging change is not the cause: without it the route always throws, and the
   pre-change build crashes too (for that reason). Next: a small harness that calls `causal_score`
   twice on the same Program to reproduce it outside the test, then bisect the host staging code
   (`score_logprobs_host`, `staged_targets`, `flush`).
3. The rotated-int4 determinism (§12.1) - they diverge on a natural-text repeat where bf16/int8/fp8 do
   not; the warning stays until their encode/decode path is shown reproducible.

1. Point the cold-start difference at its resource (dump the first-use allocations and the plan
   widths for request 1 versus request 2 in the same process).
2. Compare `history_frontier`/`history_valid_from`/`tail` and the state slots per round for two
   requests whose prefill pools are byte-identical, and check whether the rewind rebuild is fed from
   the previous request's ring.
3. Only then re-judge the fp8 gate and the int4 variants with data.

- `start-server.ps1 -Extra '--no-prefix-reuse --no-cuda-graph'` - one server, flags appended.
- `invariance.ps1 -Model <artifact> -Pair b,a` - solo reference, then the same two prompts as one
  batch, prints the first differing character per lane.
- `sweep.ps1 -Model <artifact>` - the 10-prompt sweep used for the table in §8.
- `NINFER_DUMP_DECODE=1` (a temporary tap, removed after use) printed per-layer and per-stage
  checksums (`DECD`), the token id and cache position per row (`DECID`), the recurrent state slot
  hash per row (`DECSTATE`/`DECHEAD`) and the top-2 logit margin per row (`DECLOGIT`).
## 13. P1 fixed: CausalScoring stages PLE for Qwen4 (2026-12-10)

`ninfer-perplexity` failed on this artifact before any window was scored:

```
error: scoring ppl.txt window 0 failed: text/layers/1 prefill columns=1024:
       text/layers/ple: the round has no staged n-gram embedding
```

`ProgramImpl::causal_score` built its `PrefillContext` with the default `ple_plan`, and
`TextContext::ple_inject_lane` throws when the plan is missing or too narrow. Generation's prefill
and decode rounds stage PLE from the prompt's token history; the scoring route did not.

Fix (`program/src_impl.cpp`, `causal_score`): the route now owns a `PleRuntime` bound to the
program's fixed `PleScratch`, and per chunk calls `stage_ple` with the chunk's tokens plus the last
`ngram_size - 1` preceding tokens, then `advance_ple_history` + `unstage_ple_state` after the chunk —
the same lifecycle generation uses, so the PLE convolution state carries across chunks.

Evidence:

- `ninfer_qwen3_5_score_real_test` against this artifact (1537-token windows, **fp8 KV**, two
  windows that must agree) prints `OK causal_score_real`. Note the test needs
  `NINFER_EXPERIMENTAL_FP8_KV=1` for Qwen4; without it the Engine constructor throws and the process
  aborts with no diagnostic, which is how it failed before.
- `ninfer-perplexity --kv-dtype bf16|int8|fp8` now scores this artifact.

### 13.1 First quality numbers per KV dtype (same corpus)

29,413 tokens, `--context 2048 --stride 1024`, one Qwen4 artifact, mean NLL / perplexity:

| `--kv-dtype` | mean NLL | perplexity |
|---|---|---|
| `bf16` | 2.045296 | 7.731447 |
| `int8` | 2.043429 | 7.717024 |
| `fp8` | 2.043360 | 7.716496 |

The corpus is repetitive documentation prose, so the spread is small and this table ranks nothing;
it exists to show the measurement now runs and to fix the command. A natural-text corpus is needed
before any dtype decision. Also note `ninfer-perplexity`'s `--kv-dtype` list omits the int4 variants
(`rk8v4`, `rk4v4`, `rk4v4-e8`, `rk2v4-e8`), which the server accepts — until that is aligned, those
dtypes have no quality route at all.

- start-server.ps1 -Extra '<flags>' - one server, flags appended (empty args filtered).
- drift.ps1 -Tag X -Sentences N -MaxTokensList @(1,24) -Repeats K - warms up, then repeats one long
  prompt and reports the distinct-continuation count, plus the group id of each run.
- kvmatrix.ps1 -Dtypes bf16,int8,fp8,... - which KV dtypes start, and their long-context repeat
  behaviour; kvdet.ps1 is the warm-repeat variant.
- invariance.ps1 / sweep.ps1 - the batch-invariance pair and 10-prompt sweep of §8.
- Temporary probes used above, all env-gated and reverted: NINFER_DUMP_DECODE (per-step logits
  hash/argmax/margin), NINFER_DUMP_SELECTION + NINFER_DUMP_AT (indexer selection cells per
  position), and a NINFER_PROBE_POOL hash of the freshly pooled keys per chunk.

## 14. Tooling used on this host (not committed; out/batchdiv)

- `start-server.ps1 -Extra '<flags>'` - one server, flags appended (empty args filtered).
- `drift.ps1 -Tag X -Sentences N -MaxTokensList @(1,24) -Repeats K` - warms up, then repeats one long prompt and reports the distinct-continuation count, plus the group id of each run.
- `kvmatrix.ps1 -Dtypes bf16,int8,fp8,...` / `kvdet.ps1` - which KV dtypes start, and their long-context repeat behaviour.
- `invariance.ps1` / `sweep.ps1` - the batch-invariance pair and the 10-prompt sweep of section 8.
- Temporary probes used above, all env-gated and reverted: `NINFER_DUMP_DECODE` (per-step logits hash / argmax / margin), `NINFER_DUMP_SELECTION` + `NINFER_DUMP_AT` (indexer selection cells per position), `NINFER_PROBE_POOL` (freshly pooled keys per chunk), `NINFER_PROBE_PREFILL` (per-layer prefill residual), `NINFER_PROBE_SLOT` (the GDN state a chunk reads).

## 17. Retracted: the configured concurrency does not change the numbers (2026-12-11)

The probes above were rebuilt with the cache position attached to every hash, so a batched lane can be
compared against a solo run at the same position. The surprising result is not about batching at all:

```
(layer, position) keys: 210; keys with more than one distinct hash: 210
  L5_P12 -> 709f8104b398a1a6, 7e44d2a1cc54784f, 4266a89fbfc95cc9
```

Three distinct residuals at every (layer, position): one from the one-lane engine (`solo`), one from
the two-lane engine serving a **single** request (`alone`), and one from the pair. So a request that
runs alone through a two-lane engine does not compute what the same request computes through a one-lane
engine - the difference needs **no batching, no second request and no overlap**, only a different
`max_concurrency`.

**This conclusion is retracted.** The probe was grouping hashes by `(layer, position)` without
distinguishing which configuration produced them; once each hash is labelled with its phase, the
picture is the opposite:

```
--- position 6 ---   alone lane0 37ad3665...   pair lane0 37ad3665...   pair lane1 4f36876b...
--- position 7 ---   solo  8f256467...   alone 8f256467...   pair lane0 471e8980...   pair lane1 46c28980...
--- position 8 ---   solo  c85e5ff3...   alone c85e5ff3...   pair lane0 2ab6b5f9...   pair lane1 2b6eb5f9...
```

`solo` and `alone` agree at every position, so a request running through a one-lane and a two-lane
engine computes the same numbers; only the co-batched round differs. The earlier "three distinct values
per key" was the pair's two lanes plus the reference, not three configurations.

### 17.2 The embedding is identical, so the difference starts inside a layer

The decode entry (`ordinary_decode_batch`) embeds the round's tokens and hands the residual to
`run_layers`, which makes the embedding the first place a per-lane difference could exist. Probing it
per lane, with the token id and the cache position printed alongside:

```
--- position 6 ---   alone col0 tok=248044 11786cc2...   pair col0 tok=248044 11786cc2...   pair col1 tok=248044 11786cc2...
--- position 7 ---   solo  col0 tok=22     74db2f5c...   alone col0 tok=22 74db2f5c...      pair col0 tok=22 74db2f5c...   pair col1 tok=22 74db2f5c...
```

Every configuration produces the same embedding for the same token at the same position, so the
divergence is not in the input. Combined with §17.1's corrected alignment (`pair round k, lane b`
against `solo round k`), the first differing residual is **layer 5's output** (§16.2g), i.e. inside a
GDN layer whose input matches the solo run's.

The earlier "the layer input differs at position 7" line was the broken `nb[2]` lane index, not a
measurement; it is struck from the record.

### 17.3 The lane-1 state write is what differs

Probing layer 5's GDN state per lane (convolution and recurrent, at the slot each lane owns) gives the
first fully aligned, unambiguous result:

```
position 6  alone lane0 conv=43d0990f... rec=92538f77...   pair lane0 43d0.../9253...   pair lane1 43d0.../9253...
position 7  solo  lane0 conv=3f6311a2... rec=07196fe2...   pair lane0 3f63.../0719...   pair lane1 a608.../8c5a...
position 8  solo  lane0 conv=730a3162... rec=06cf0084...   pair lane0 fc2a.../9665...   pair lane1 f87a.../2582...
```

At position 6 every configuration hands the layer the same state, and the tokens are the same
(`248044`), yet after that step lane 1's state is different at position 7 while lane 0's is still
identical to solo's - and by position 8 lane 0 diverges too, because it has consumed one state written
inside a two-lane round.

So the defect is in the **state write of a batched step, for every lane but the first**: lane 0 lands on
the correct values, lane 1 does not, from the same input state and the same token. Both ops involved
(`gdn_input_proj_conv_snapshot` for the convolution history, `gated_delta_net_batch_update` for the
recurrent state) pass their existing oracle tests, which evaluate each lane against the FP64 reference
with a tolerance - so the likely remaining hole is the *slot mapping*: which slot each lane's new state
is written to, which those tests exercise with their own slot layout rather than the engine's.

Next: an op-level check that writes two lanes' state through the snapshot op with the engine's exact
slot assignment and compares each lane's written state against a one-lane call, bit for bit. If the
slots are right and the values still differ, the same comparison moves to the recurrent update.
Next: probe layer 5's GDN block itself - the convolution state that goes in and out, and the recurrent
state before and after - per lane, at the same position, comparing the batched lane against the solo
run. That is the last unmeasured link, and the ops are already known to be batch-invariant in
isolation, which points at the state a lane is handed rather than at the arithmetic.
Two further corrections to the instrument: the probe indexed a lane with `nb[2]`, but the residual is
`(hidden, columns)`, so the lane stride is `nb[1]` and every "lane 1" value printed above is invalid;
and "pair lane 0 differs from solo at position 7" is the one trustworthy difference in this run, which
is where the next measurement has to start.

That reframes the whole search:

- it is not "the second lane is special" and not "sharing a round changes the arithmetic"; it is that
  the engine's configuration leaks into the per-token arithmetic;
- the earlier observations fit: with `--max-concurrency 1` every repeat agreed (§12.4 verification),
  while a four-lane server produced variants (§15), and the "overlap required" result of §15 was really
  "a server with more than one lane required";
- the leading explanation is a schedule keyed on **planned capacity** (workspace extents, lane count,
  token interval) instead of the live token count - the same class as §11's projection keyed on
  aggregate columns, and the shape the planning queries expose (`..._workspace_capacity_bytes(...,
  min_tokens, max_tokens)`).

### 17.1 What the schedule probes showed, and why the residual hashes are not trustworthy

Two capacity-keyed candidates were probed directly and both are innocent:

- **the q8 linear's inner split**: `launch_slice` sets `full_slabs = aligned_x ? k / 1024 : 0`, and
  `aligned_x` depends on the *pointer* alignment of the activation, which follows the workspace layout
  and therefore the configured lane count. Printing it for every call in both configurations gives
  identical values for all six `(n, k, t)` shapes the decode round uses.
- **the fused projection's plan**: `resolve_q8_conv_plan(width, batch)` returns
  `gdn_input_proj_conv.q8.decode.fused` for `w1b1` in *both* configurations, i.e. one request takes the
  same convolution kernel whether the engine is configured for one lane or two.

The per-stage residual hashes from §17 are a different story: they hash `scratch.mixed`, a *workspace*
view, and a workspace view may carry padding or a different column stride per configuration, so the
three distinct values per `(layer, position)` may be an artefact of the instrument rather than of the
arithmetic. The observation in §16.2f does not have that weakness - it reads `ordinary.logits`, a real
tensor with an explicit `vocab` stride, and there the margins at one position are 1.7500 for a
one-column call, 1.6250 for lane a of a two-column call and 1.1875 for lane b.

So the reliable observable is the **logits** (and `hidden`, which the Program already keeps as a real
tensor), not the workspace scratch. The next instrument should use the existing per-layer capture path
(`Tap::capture_layer` writes the residual into a real buffer, the one the verify-batch test uses)
rather than probing workspace views, and then compare one configuration against another layer by layer
on that buffer.
Next: print the schedule names the decode round actually chooses (projection, convolution, linear,
attention) in a one-lane and a two-lane engine for the same request and diff them. Whatever differs is
the capacity-keyed choice, and it has to be made independent of the configured lane count - the
acceptance test becomes `max_concurrency 1` and `max_concurrency 4` producing the same tokens for a
single request, on top of the existing `solo == alone == lane a == lane b`.
### 18.0 Result: the projection is lane-invariant at the decode shape

Extending `run_batched_case` with a per-lane rerun over the **same** data settles it. Restricted to the
decode shape (`W=1`, one token per lane) the rerun reports zero differences:

```
Q4/Q5 A16 B=8 W=1: W=1 per-lane rerun, lanes with a query difference 0
Q8    A16 B=2 W=1 dense: W=1 per-lane rerun, lanes with a query difference 0
```

So at `B = lanes, W = 1` a batched call reproduces the per-lane calls **bit for bit**, for both the
Q4/Q5 two-parent form and the Q8 single-parent form that qwen4 uses. The criterion failure that started
this section (`0.287109` against `0.285026`) is therefore a BF16 margin against the FP64 oracle - about
one ulp, on data whose seed differs from the passing cases - and not a route split. **Section 18's
earlier conclusion is retracted**, and the gated case that carried it is removed rather than kept as a
known-false check.

The per-lane rerun now runs unconditionally inside `run_batched_case` for `W=1` cases, where it is a
valid exact check: it fails if a decode-shaped batched call ever stops matching a single-lane one, which
is the property this note needs. For wider shapes the rerun is deliberately not applied, because there
the projection is routed from the aggregate column count by design (the file's own mixed-width case
documents that), so a difference is expected and is a performance decision rather than a defect.

### 18.2 The fused projection is also lane-invariant in what it *writes*

Extending the `W=1` rerun to every output plus the state slots a lane owns gives the same verdict:

```
Q4/Q5 A16 B=8 W=1:        W=1 per-lane rerun, lane differences 0
Q8    A16 B=2 W=1 dense:  W=1 per-lane rerun, lane differences 0
```

The Q8 case is the engine's decode shape, and the rerun compares `query`, `key`, `value`, `z` **and the
snapshot state written into the lane's own slots** bit for bit against one call per lane. Its oracle
comparison runs with a relaxed criterion (`1e-2`) because a BF16 output sits about one ulp from the FP64
reference at this shape; the exact check is the rerun.

So the op - projection, convolution, SiLU, z and the state write - is not the source of §17.3's state
difference. Combined with the recurrent update's existing bitwise single-versus-batch test, both pieces of
GDN state machinery are cleared at their own boundaries.

What is left is the **engine's slot plumbing**: which source slot each lane selects, and what happens to
the destination slots between two steps. §17.3 measured the pool through `state_.conv_slot(gidx, src)`
and saw lane 1's state differ after a step whose inputs matched the solo run's; since the op itself is
invariant, the difference has to be created by the call - the slots handed to it, or a copy/advance
performed around it - rather than by its arithmetic.

Next: print, for one decode round, the exact `(layer, src, dst, base)` quadruple the engine passes for each
lane, and confirm that the values it reads at `src` are the ones the previous step wrote at `dst`; a
mismatch there localizes the defect to the plumbing with the op exonerated.
Consequence: §17.3's "lane 1's state differs" is not explained by the projection. The next candidate is
the state *write* itself - `gated_delta_net_batch_update` and the convolution's snapshot slots - which
§17.3 localized and which is still unmeasured at the same level of rigour.
### 18.1 The batched route differs from per-lane calls *by design*, and that is the defect

Extending `run_batched_case` itself - it builds the activation, the conv weight, the per-lane initial
slots and the guarded outputs the op expects - with a per-lane rerun over the *same* data gives the
answer:

```
Q4/Q5 A16 B=3 W=16 masked lane 0 value: batched differs from the single-lane call at 622
Q4/Q5 A16 B=3 W=16 masked lane 0 z:     batched differs from the single-lane call at 116
Q4/Q5 A16 B=3 W=16 masked lane 1 query: batched differs from the single-lane call at 32816
```

The harness's own comment on that case states the reason: *"The projection is routed once for the whole
call from that aggregate column count - so this case exercises the mixed valid prefixes and the
exact-zero invalid tails, not three different projection routes for the three batch rows."* The
projection kernel is chosen from the **aggregate** column count, so a batched call and a per-lane call
take different routes and round differently - by design, and documented as such.

A decode step is `B = lanes, W = 1`, so its aggregate column count *is* the lane count: one request
selects the route for one column, two requests select the route for two, and the same token is
projected by different kernels depending on how many requests happen to be resident. That is precisely
the "one arithmetic per token, independent of the batch" property this note is about, and it is now
established at the op level with the harness's own construction (§11 said the same thing before the
search wandered).

Consequence for the fix: the per-lane rerun is **not** a valid regression test as written - it fails for
every batched case by design, including the mixed-width ones the file documents as intentional. What the
fix has to do is make the *decode* shapes route the same way regardless of lane count: either select the
projection route from the per-lane extent instead of the aggregate, or make the batched route
numerically identical to the one used for a single lane. Then a per-lane rerun becomes an exacting and
valid check, and the engine's `solo == alone == lane a == lane b` acceptance test should follow.
## 18. Retracted: the fused projection is lane-invariant at the decode shape

Adding the engine's actual decode shape to the fused projection's op test reproduces the defect at op
level. `tests/ops/test_gdn_input_proj_conv_snapshot.cpp` had the Q8 single-parent form at `B=1` (every
width) and at `B=2` with `W=16`; the engine runs it at **`B=lanes`, `W=1`**, which no case covered. With
that case added:

```
Q8 A16 B=2 W=1 dense query: reduction criterion failed at index 59 actual=0.287109 reference=0.285026
Q8 A16 B=2 W=1 dense value: reduction criterion failed at index 35 actual=0.277344 reference=0.275986
Q8 A16 B=2 W=1 dense: compared 192 output values + 576 state values, failures 2
```

The same form at `B=1, W=1` passes (the `DecodeFused` route), and `B=2, W=16` passes (the materialized
route at a wide shape). So the failure is specific to the *narrow batched* shape, and the plan explains
why:

```cpp
// q8_gdn_input_conv_resolve_plan
if (batch_size > 1)          { return Materialized; }   // B=2..8, any width -> taken at W=1
if (problem.cols == 1)       { return DecodeFused; }    // B=1, W=1 only
```

A batched decode step therefore runs `Materialized` at `W=1`, a shape its arithmetic was never calibrated
on, while the single-lane step runs `DecodeFused`. A one-BF16-ulp deviation in the projection's output
is enough to move the recurrent state and, a few tokens later, the argmax - which is the drift measured
end to end in §16.2g and §17.3.

The case is behind `NINFER_TEST_Q8_SNAPSHOT_W1_BATCH` so the default suite stays green until the route
is unified; removing the switch is part of the fix.

**A first fix attempt did not hold, and it is worth recording why.** Routing the narrow batched case
through the fused single-lane launch (`q8_gdn_input_decode_conv_snapshot_launch`, once per lane, inside
the op) executes - a print confirmed `PERLANE width=1 batch=2` - and produces **bit-identical** outputs
to the composed path. So at `W=1` the two routes agree, and the criterion failure above is not evidence
of a route split.

What it may be instead: the criterion is marginal at this shape. The deviation is ~7e-3 relative
(`0.287109` against `0.285026`), i.e. about one BF16 ulp, and the same criterion passes at `B=1, W=1`
and at `B=2, W=16` - but those cases use different activation and initial-state seeds
(`run_batched_case` seeds by `1103 + width + batch`, `run_q8_case` by `701 + tokens`), so the comparison
is not like for like. A BF16 output compared against an FP64 oracle sits one ulp away by construction,
and whether that crosses a 3.2e-3 relative bound depends on the data.

**The same-data comparison was attempted and hit the layout trap again.** A hand-written case built
each lane's activation as one contiguous block, handed the op a `(hidden, 1, 2)` tensor whose
auto-computed strides interleave the lane innermost, and compared the results accordingly; it reported
every output differing at index 1 (`row 0, lane 1`). That is not usable either way: the file's own
`run_batched_case` builds the activation through `make_bf16_activation(hidden, aggregate_columns)` and
a `Tensor` of the same logical shape, which is the construction the op was written against, and the
hand-rolled one disagrees with it about where lane 1 lives.

The right way to settle §18 is therefore to extend `run_batched_case` itself - it already builds the
activation, the conv weight, the per-lane initial slots and the guarded outputs the op expects - so that
it *also* runs the same rows one lane at a time and compares the two bit for bit, instead of
re-deriving the layout by hand. This is the third time in this note that a hand-built comparison
reported a difference that the harness's own construction does not reproduce; the layout, not the
kernel, keeps being the thing that differs.
The attempt was reverted. The case stays gated behind `NINFER_TEST_Q8_SNAPSHOT_W1_BATCH` but is now a
*pending* qualification: to settle it, run `B=1` and `B=2` on **identical** activation and initial state
and compare bit for bit. If they differ, the route split is real after all and the fix stands; if they
agree, the failure is an ordinary BF16 margin and the section 17.3 state difference must come from
somewhere else.
Fix direction: give the narrow batched call the single-lane arithmetic - loop the lanes through the
fused decode launch inside the op (it already owns the tensors and the slot selectors, so no allocation
is needed), or make the materialized accumulator reproduce the fused rounding at `W=1`. Then the case
above, the Engine harness (`solo == alone == lane a == lane b`) and the `max_concurrency 1 == 4` check
all become acceptance tests for one arithmetic.
### 19.1 Found it: the PLE path

Disabling the PLE injection at its one call site (`ple_inject`, gated by a temporary environment
variable for the experiment) makes the same pair deterministic:

```
=== PLE on ===   pair lane b: 248044 22 15 20 16 17 18 19
                 solo==1-lane-vs-2lane 1 | alone==a 1 | a==b 0 | solo==a 1
=== PLE off ===  pair lane b: 3056 271 3056 198 3056 198 ...
                 solo==1-lane-vs-2lane 1 | alone==a 1 | a==b 1 | solo==a 1
```

The token stream with PLE off is meaningless on its own - PLE is part of the model's mathematics - but
that is not what this comparison measures. What it measures is whether two co-batched identical requests
compute the same thing, and with PLE out of the loop they do: `a == b == solo == alone`.

So the batch-dependent arithmetic is in PLE: the n-gram hash, the gather, the per-lane convolution or the
injection into the residual streams. That also explains the content dependency of §19 - PLE is the only
part of this model whose work is a function of the token history rather than of the current token alone,
so it is the only part that can behave differently for two *equal* histories while behaving correctly for
two different ones.

The temporary switch is reverted; the next step bisects PLE's stages the same way (hash, gather,
convolution, injection), each gated by its own temporary switch, and the engine pair as the oracle. Given
that the convolution state is committed lane by lane in `ple_commit_verify` and that the PLE plan carries
per-lane `record`/`snapshot`/`state` buffers, that commit is the first place to look.
## 19. It takes two *identical* requests (2026-12-11)

Three facts together finally separate the cause from the noise:

1. `CUDA_LAUNCH_BLOCKING=1` does **not** remove the divergence, so it is not an asynchronous-ordering
   race: the arithmetic really does differ.
2. Two requests with **different** prompts, co-batched in one round, each reproduce their own solo run
   exactly:

```
distinct lane a (p): 248044 22 15 4 314 220 22 15      solo p: 248044 22 15 4 314 220 22 15
distinct lane b (q): 14265 220 95726 110738 ...        solo q: 14265 220 95726 110738 ...
p lane matches solo 1 | q lane matches solo 1
```

3. Two requests with the **same** prompt diverge in the second lane, and they still do when the two
requests differ in length limit (`7` against `8` tokens): `pair lane b: 248044 22 15 20 16 17 18 19`.
So the collision is on the **token content**, not on the request object, its options, or submission time.

That is the sharpest statement of the defect so far: *co-batching two identical requests makes the second
one's arithmetic differ*, while co-batching two different requests is exact. It also explains why every
op-level test passed: the ops are fine; something keyed by the request's content is being shared.

What can be keyed by content in this engine: the context/prefix cache and the device state slots
(`--device-state-slots`), which exist to hand a repeated prompt its earlier state. With
`--no-prefix-reuse` the *prompt* path is disabled, but the state cache and its slot bookkeeping are still
in play, and it is the only mechanism in the product that would treat two equal token streams as one.

Next: run the same pair with the context cache taken out of the picture (the state-slot capacity option,
or the cache disabled), and check whether the second lane then matches. If it does, the defect is in the
cache's per-request bookkeeping rather than in any kernel - which is also where the "identical requests"
condition points.
### 21.1 The instrument exists and confirms it

`program/decode.cpp` now prints the per-lane top-1 margin for every decode position when
`NINFER_PROBE_MARGIN` is set (host-side and synchronising, so diagnosis only, with CUDA Graphs off):

```
NINFER_PROBE_MARGIN=1 out\batchdiv\engineprobe.exe out\qwen4_35b_a3b_q4e_q8.ninfer raw test
```

```
--- position 6 ---   solo lane0 arg=15 margin=5.875    alone lane0 arg=15 margin=5.875    pair lane0 arg=15 margin=5.875
--- position 7 ---   solo lane0 arg=22 margin=5.0625   alone lane0 arg=22 margin=5.0625   pair lane0 arg=11 margin=6.6875
```

`alone` reproduces `solo` exactly at both positions, and the **first lane's** batched margin moves at
position 7 (5.0625 against 6.6875) even though it keeps its token. That is the defect stated as a number:
co-batching changes the logits of every lane, and the token stream only reports it for the lane that
happens to cross an argmax boundary.

So the acceptance criterion for the remaining work is: with `NINFER_PROBE_MARGIN` set, `solo`, `alone`
and **both** lanes of an identical pair must print the same `arg` and the same `margin` at every
position. Anything else is the bug, and it is measurable without relying on a token continuation.
## 21. The criterion: the logits differ for *every* lane in a batch (2026-12-11)

Worth stating plainly, because several experiments in this note were judged the wrong way. From the
same-position logits in §16.2f:

```
one-column call   p7 arg=15 margin 1.7500
batched lane a    p7 arg=15 margin 1.6250
batched lane b    p7 arg=16 margin 1.1875
```

The **first** lane's logits differ from the solo run too, by 0.125; it merely keeps the same argmax for
the eight tokens measured, while the second lane crosses a boundary. So "the two lanes produced different
tokens" is a *symptom*, and "lane a matched solo" was luck, not evidence that lane a is computed
correctly.

Consequences for how this work should continue:

- The observable to fix is **`logits(batch) == logits(solo)` bitwise at every position**, not token
  equality. A perturbation experiment judged by a short token continuation can pass or fail by accident -
  the PLE experiments in §18/§19 are exactly that failure mode, and were withdrawn.
- The engine harness should compare margins, not sequences: run one request alone, then the same request
  co-batched, and diff the per-position top-1 margin. The existing `NINFER_PROBE_LOGITS` dump in
  `program/decode.cpp` prints `p<position> arg<index> m<margin>` and is enough to do it.
- Every "this op is batch-invariant" claim in this note is still valid, because those were bitwise
  op-level comparisons with distinct per-lane data, not token comparisons.

The first instrument to build next is therefore the margin diff: same request, alone versus co-batched,
per position. That turns "one lane diverges after three tokens" into "the logits move by X at position p",
which is what a fix has to drive to zero.
## 21b. The shared-prefix fork is the cause (verified 2026-12-11)

§19 pointed at "something keyed by the request's content". Two experiments on the serving path settle
it. Same prompt sent twice concurrently, `--max-concurrency 2`, greedy, 48 tokens, compared with the
same request run alone:

| configuration | lane 1 == lane 2 | serial == lane 1 | serial == lane 2 |
|---|---|---|---|
| default | DIFFER | SAME | **DIFFER** |
| `--no-prefix-reuse` | SAME | SAME | **SAME** |
| `--device-state-slots 8` | DIFFER | SAME | **DIFFER** |

So:

* **The context/prefix cache is the cause.** With prefix reuse off, both lanes reproduce the solo run
  exactly - no arithmetic difference at all. Everything the op-level tests cleared really is fine.
* **It is not state-slot capacity.** Eight slots instead of two changes nothing, so this is not a
  destination that ran out or got recycled; the fork itself is wrong.

That also explains why only *identical* requests collide (§19): the shared-prefix path is the only
thing in the engine that treats two equal token streams as one, and it is the only path where two
requests point at the same checkpoint.

### Where it points

`prefill.cpp` (retained materialization) is the fork site:

```cpp
const StateImageHandle selected = private_source_ready
    ? selected_state(continuation_states[transaction.source_index], ...)
    : shared_prefix_states[transaction.shared_source_index].state;   // both lanes, same handle
const StateImageHandle current = transaction.reserved_states[0];
state_store->begin_fork(selected, current);                          // pins source, marks destination
sequence.state = {.read = selected, .write = current, .fork_pending = true, ...};
```

`read` stays on the shared, immutable checkpoint and `write` is the private destination, with
`fork_pending` deferring the copy until the first write. Three things in that arrangement can produce
"first round agrees, later rounds do not":

1. the deferred copy of `selected` into `current` is not actually issued for this route before the
   first GDN write (the `copy_dflash_local` beside it is the dflash branch only), so round two reads a
   destination that only received round one's incremental update rather than a full base;
2. `commit_fork` does not move `read` from `selected` to `current`, so every later round reads the
   shared checkpoint plus this lane's deltas applied to the wrong base;
3. the KV side of the same fork (`transaction.text_prefix_fork`, `prefix_forks_ready`) shares pages and
   its copy-on-write is wrong.

Evidence favours (1) or (2) over (3): the first differing residual is layer 5's output, a GDN layer
(§16.2g), and a KV-page defect would have shown at an attention layer first.

### The next check that would separate them

Turn `NINFER_PROBE_MARGIN` on and run the identical pair with `--no-prefix-reuse` as the reference:
the margin dump then tells you whether lane 2's *first* round is already slightly off (copy missing
before round one) or only its second round is (copy or `read` handover after round one). The margin
at position 6 in §21.1 is currently identical everywhere, which argues for the handover.

## 21c. Three more shared resources found and fixed; the divergence survives (2026-12-11)

Chasing the shared-prefix fork (§21b) turned up three genuine defects in the batched path. All three
are fixed, the single-request continuation is unchanged, and **none of them removes the divergence** -
recorded here so the next attempt does not re-find them.

1. **The PLE staging slice was the constant 0 for every sequence in prefill** (`prefill.cpp`,
   `bind_ple_scratch(sequence.ple, ple_scratch)` with the default `lane = 0`), while decode bound each
   lane to its own `row`. Two sequences starting in one round staged their convolution state into the
   same plane. Now bound to `lane`.
2. **The PLE write-back only ran for a single-lane round** (`decode.cpp`, `unstage_ple_state` inside
   `if (lanes.size() == 1)`). The batch path staged each lane's state into its slice every round and
   never copied it back, so the next round staged the same stale state over it. Now every lane that
   staged also unstages.
3. **The prefill tail hidden was written into the image being forked from**
   (`copy_tail` -> `sequence.tail_hidden`, which `refresh_state_views` points at `state.read` while
   `fork_pending`). Two lanes forking the same shared prefix wrote their tail into that one slot. A
   separate `tail_hidden_destination` view now always names `state.write`.

Measured after all three, same-prompt pair against solo: `lane1 == lane2` DIFFER,
`serial == lane1` SAME, `serial == lane2` DIFFER - exactly as before. Single-request tokens are
unchanged (`279 8906 172113 13081 28417 639 24834 11`) and the indexer, Qwen4, sparse, PLE, GDN and
MoE suites pass (18/18).

### What this narrows

The divergence is not PLE staging, not PLE write-back, not the tail hidden, not GDN in/out slots, not
the KV tail-page COW (that one is correct: `copy_payload` only when the frontier is not page aligned),
not state-slot capacity, not `CUDA_LAUNCH_BLOCKING`, and not attention/MoE/indexer at the op level.

What remains shared between two lanes that fork one prefix, and is not yet cleared:

* whether `settle_state_fork`'s release of the read image can run for the second lane while the first
  still reads it (`read_ownership` is `ExternalOwner` at fork time, which suppresses the release, so
  this looks right - but it is the one thing that would explain "the *second* lane is the wrong one");
* the `rewrite_state` / `rewrite_checkpoint_hidden` pair, which the same code path also re-points;
* the shared-prefix *catalog* bookkeeping (`shared_prefix_states[index].state`), if the two forks
  resolve to one handle and one of them settles it.

The sharpest next instrument is per-lane hashing of the state image itself (not the residual, not the
tokens) before and after each round: if lane 2's *input* image already differs at round 2, the fork
is the problem; if only its output differs, the round is.

## 21d. The state hash probe: the lanes diverge in *prefill*, not in the fork (2026-12-11)

`NINFER_PROBE_STATE=1` hashes each lane's GDN state slot (convolution + recurrent, every layer,
FNV-1a) before and after every decode round, and traces `copy_slot`. That is the instrument the
earlier attempts lacked: tokens and the per-lane margin both hide which side of a fork moved.

It answers the question in one run:

```
[state] pre  lane=0 rslot=2 wslot=2 own=0 pins=0 read=8710019377c11fb7
[state] pre  lane=1 rslot=3 wslot=3 own=0 pins=0 read=f27c9277bc808c57   <- differs on entry
```

Both lanes are already settled onto their own slots (`own=0`, `pins=0`, distinct `rslot`), so the
fork is not what separates them - **their state differs on the first shared round, which means the
difference was produced in prefill.**

And that, in turn, needs concurrency: sending the same request three times **sequentially** gives
`1 vs 2 SAME`, `1 vs 3 SAME`, `2 vs 3 SAME`, so the per-request path including the prefix-hit fork is
correct. Only overlapping requests diverge.

### What that clears

Workspace (`work_.reset()` runs per prefill chunk, and chunks execute one after another on the
stream), PLE staging and write-back (both fixed in §21c and symmetric now), the GDN in/out slots
(distinct per lane and read/written correctly), the fork copy (`copy_slot` does not even run here -
the prefill settles it), the KV tail-page COW, and state-slot capacity.

### One more defect fixed on the way

The `Ordinary` branch of the pending-fork settlement (`decode.cpp`) settled without copying. A fork
that survives to that point never ran a token - `advance_prefill` settles as soon as it materializes
anything - so the destination image was still whatever that slot held. It now copies first.

### Where the probe points next

Move the same hash to the **prefill** chunk boundary (`advance_prefill`, after each
`result.processed_tokens`). Two identical prompts prefilling concurrently must produce the same hash
after every chunk; the first chunk whose hashes differ names the stage, because everything before it
is shared and everything after inherits the difference.

## 21e. The divergence is inside one prefill chunk (2026-12-11)

The same hash moved to the prefill chunk boundary (`[pstate]` in `advance_prefill`) settles it. Two
identical prompts prefilling concurrently, the pair's two lanes:

```
[pstate] lane=0 cursor=25 slot=0 read=fb6389a1517db6d2 write=468abb546116d1de pending=1
[pstate] lane=1 cursor=25 slot=0 read=fb6389a1517db6d2 write=cbab884001673cd4 pending=1
```

**Same `read` hash, same cursor, same slot - different `write` hash.** Both lanes enter the chunk
from an identical state and an identical token range, and leave it with different GDN state. So the
defect is *inside one prefill chunk*, not in the fork, not in the prefix bookkeeping, and not in the
round loop. The later rounds inherit it from there.

That also explains why this needed three separate observations to pin down: the request is correct
alone, correct sequentially, and only differs when a second identical request is in flight during the
same chunk.

### What this makes suspect, in order

Everything in a prefill chunk that is shared or lane-indexed:

1. **PLE injection.** `stage_ple` hardcodes `stage_ple_lane(..., 0, 1, stream)` - a single-lane plan -
   while the runtime it fills is now per-lane. If `ple_inject` reads `plan.record[slot]` with a slot
   other than 0, or if the two sequences' plans alias one plane, the injected n-gram embedding
   differs and the whole chunk follows.
2. `active_valid_columns_` / envelope values under two concurrent prefills.
3. The MoE batch grouping inside a chunk.
4. Anything reading the shared `workspace_plan.text_prefill` region without its own copy.

### The next probe

Hash the residual stream per layer inside a prefill chunk (`run_layers` for `Phase::Prefill`, after
each block) for both lanes. The first layer whose hash differs is the one to read, and if it is the
PLE layer (layer 0) then (1) is confirmed without further work.

## 21f. Per-layer probe: the two lanes do not run the same prefill (2026-12-11)

`NINFER_PROBE_LAYER=1` FNV-hashes the whole residual stream after every block, labelled with the
state slot (which identifies the lane). One solo request followed by an identical pair:

```
slot=0 x40 cols=22    <- solo prefill (22 prompt tokens)
slot=0 x40 cols=1     <- solo decode
slot=0 x40 cols=23    <- ONE prefill of 23 columns
slot=0 x40 cols=2
slot=1 x40 cols=3
slot=2 x40 cols=1
slot=1 x40 cols=3
slot=2 x40 cols=1
slot=0 x40 cols=2
slot=3 x40 cols=3
slot=3 x40 cols=1
```

The pair does **not** produce two comparable prefill runs of the same width. One lane runs a
23-column prefill; the others show 1-3 column runs in the prefill phase, which are the continuation
and verify shapes. So the two requests genuinely take different prefill paths, and the lane that
skips most of prefill has its state come from the fork alone.

That is consistent with every earlier measurement: the divergence is created when one request reuses
the other's prefix and the fork is the only thing carrying its state, and it disappears when prefix
reuse is off (§21b) because both then prefill from zero.

### Why the probe still needs one more iteration

The per-layer hashes for the two lanes are not yet directly comparable: they are only emitted for the
shapes each lane happens to run, so there is no layer-by-layer pair to diff. The probe needs to hash
a **fixed prefix width** (dump the first `min(T, 8)` columns only), which makes every prefill run
comparable regardless of how many tokens it processed. That is the next change, and it is small.

## 21g. The divergent lane never prefills at all (2026-12-11)

The per-layer probe now hashes a **fixed 8-column prefix** instead of the whole residual, which is
what makes runs of different widths comparable. One solo request followed by an identical pair, with
the run structure and the comparable runs:

```
runs:            (0,22,8) (0,1,1) (0,23,8) (0,2,2) (1,3,3) (2,1,1) (1,3,3) (2,1,1) (0,2,2) (3,3,3) (3,1,1)
                 ^slot, cols, probe-width
probe=8 runs:    only two - (slot 0, 22 cols) and (slot 0, 23 cols)
```

**Only one of the pair's lanes ever runs a `probe >= 8` prefill.** The other lane appears only with
1-, 2- and 3-column runs, which are continuation and verify shapes. The lane that diverges therefore
never recomputes its prefix: every bit of its state comes from the fork's `copy_slot`.

That is the sharpest statement of the defect so far, and it makes the remaining question narrow:

> If a lane's entire state comes from `copy_slot(source, destination)`, is the source still the
> prefix's state at the moment of the copy?

Three ways for it not to be, all of them reachable in this code:

1. the shared checkpoint's state slot was **reused** after the first lane settled - `settle_state_fork`
   releases the source when `checkpoint_references(source) == 0` and the source is not externally
   owned, and the second lane is still reading it;
2. the first lane's prefill mutated the shared slot in place before the second lane copied it
   (`GdnStateAction::UpdateInPlace`);
3. the copy happens after the destination has already been written for this round.

### Next

Instrument `settle_state_fork` and `begin_fork` with the pin count, the reference count and the
physical slot on every transition, and run the identical pair. If the source slot number reappears in
a later `begin_fork` for a different lane, (1) is confirmed; if the source's *hash* changes between
the two forks, (2) is.

## 21h. Two forks resolve to the same destination slot (2026-12-11)

`NINFER_PROBE_FORK=1` prints every `begin_fork`/`commit_fork` with its source slot, destination slot,
pin count, reference count and content epoch. One solo request followed by an identical pair:

```
[fork] begin  src_slot=0 dst_slot=1 pins=1 refs=0 epoch=3
[fork] commit src_slot=0 dst_slot=1 pins_left=0 refs=1
[fork] begin  src_slot=1 dst_slot=2 pins=1 refs=0 epoch=4
[fork] commit src_slot=1 dst_slot=2 pins_left=0 refs=1
[fork] begin  src_slot=1 dst_slot=2 pins=1 refs=1 epoch=4   <-- same destination
[fork] commit src_slot=1 dst_slot=2 pins_left=0 refs=1
[fork] begin  src_slot=0 dst_slot=3 pins=1 refs=1 epoch=3
[fork] commit src_slot=0 dst_slot=3 pins_left=0 refs=1
```

**Two forks take the same `src_slot=1` into the same `dst_slot=2`**, and the second one sees
`refs=1` where the first saw `refs=0` - i.e. by the second fork the source has become a live
checkpoint. With `--max-concurrency 2` there are exactly two lanes, so these two forks are the two
requests of the pair, and they are handed one destination slot between them.

That is the collision: whichever lane writes second overwrites the other's GDN state, and the lane
that never re-prefills (21g) has nothing to correct it with.

### The two readings, and how to tell them apart

* **Illegal reuse.** `reserve_destination()` popped `free_device_slots_`, which only contains a slot
  after `release()` returned it. If lane A's binding is still active when that happens, B and A share
  the slot and the defect is in the lifetime rule that allowed the release.
* **Legal reuse with a stale binding.** The image really was dead, but a `SequenceState` still holds
  the handle (its `read`/`write` were never refreshed), so lane B's writes land on a slot A's view
  still names.

Both are decided by one more line of tracing: print `release` and `physical_slot` per handle, and
check whether lane A's handle was released before lane B was given its slot.

## 21i. The fork never copied its payload - fixed, and the divergence still stands (2026-12-11)

Full `alloc`/`release`/`begin`/`commit` tracing of the pair shows a fork being settled immediately
with no state transfer anywhere between:

```
[fork] alloc handle=2 slot=2 role=3
[fork] begin  src_slot=1 dst_slot=2 pins=1 refs=1 epoch=4
[fork] commit src_slot=1 dst_slot=2 pins_left=0 refs=1
```

`copy_slot` is traced as well and **never appears**. So the destination kept whatever the released
slot held, and the lane started from the previous request's state. Both fork sites in `prefill.cpp`
now call `state_images->copy_slot(selectors.source, selectors.destination, device.stream)` right
after `begin_fork`; `fork_pending` defers *settling*, not the payload copy.

That is a real correctness fix and it changes nothing else: tests 18/18, single-request tokens
unchanged.

**The divergence survives it.** The two lanes still enter the first shared decode round with
different state hashes:

```
[state] pre lane=0 rslot=2 read=f8f1ec2fdabf6123
[state] pre lane=1 rslot=3 read=4140146cfb75ac11
```

### What the trace now shows instead

The fork lifecycle is more interesting than a simple collision. Reading the sequence in order:

```
alloc slot=0, release slot=0, alloc slot=0
alloc slot=1,  fork src=0 -> dst=1   (lane A seeds its own state from the checkpoint)
alloc slot=2,  fork src=1 -> dst=2   (a second fork, from lane A's own state)
release slot=2                        (lane A finishes and frees it)
alloc slot=2,  fork src=1 -> dst=2   (lane B forks from lane A's state in slot 1)
alloc slot=3,  fork src=0 -> dst=3
```

Lane B forks `src_slot=1`, which is **lane A's mutable state**, not an immutable prefix checkpoint:
`begin_fork` requires `role == CheckpointImmutable`, so slot 1 has been re-typed as a checkpoint, but
its contents are the state of a lane that has already advanced past the prefix boundary. Lane A also
keeps decoding from it afterwards, in place.

So the remaining question is precise and no longer about slots:

> Does the state a lane hands to `begin_fork` correspond to the *prefix frontier* the other request
> is resuming from, or to wherever that lane has since advanced to?

That is a frontier-correctness question, and it is checkable by hashing slot 1 at every fork and
comparing against a hash taken right after the prefix was materialized.

## 21j. Root cause: a shared prefix catalogues the owner's *writable* image (2026-12-11)

`transactions/capture.cpp` publishes a shared prefix with

```cpp
transaction.source_state = sequence.state.write;      // the owner's WRITABLE image
...
shared.state = transaction.source_state;              // catalogued as the prefix checkpoint
```

and does not copy it. The only placements that get a destination copy are `HostSnapshot` and
`recycles_private_state`; the ordinary device placement catalogues the live handle itself.

The owner then keeps decoding and prefilling, writing **in place** through `sequence.state.write`,
which is that same handle. So the catalogued "immutable checkpoint" is a moving target: a second
request that forks it receives the owner's state at whatever frontier the owner has since reached,
not the state at the prefix boundary the request is resuming from.

That accounts for every observation collected so far, and none of the earlier fixes could have helped:

* it needs a second request with the **same prefix** - only then does the catalogue entry get forked;
* it needs them **overlapping** - sequential requests find the owner finished and the entry settled at
  the right frontier;
* `--no-prefix-reuse` removes it because nothing is forked;
* the resuming lane **never re-prefills** (21g), so it has no way to recompute what it was handed;
* the two lanes enter decode with different state hashes (21i) even though both forked "the same"
  checkpoint, because the owner advanced in between;
* `copy_slot` was missing as well (21i) and adding it only copies the wrong contents faithfully.

### The fix

**Correction to the paragraph above.** The image *is* frozen - `prepare_active_capture` calls
`state_store->freeze(transaction.source_state)` (`capture.cpp:684`) - but the re-binding that goes with
it happens **only for the `DeviceFork` placement**:

```cpp
state_store->freeze(transaction.source_state);
if (transaction.state_placement == CaptureStatePlacement::DeviceFork) {
    (void)state_store->begin_fork(transaction.source_state, transaction.destination_state);
    sequence.state = {.read = transaction.source_state,
                      .write = transaction.destination_state,
                      .fork_pending = true};
    refresh_state_views(sequence);
}
```

So on the ordinary shared publication the owner's write handle is frozen while
`sequence.state.write` **still names it**, and `freeze` does not stop a write - it only re-types the
object. The owner's next round memcpy's straight into the catalogued checkpoint. That is the whole
defect: **freeze without rebind.**

The fix is therefore smaller than described above, and it is to make the shared publication take the
same branch `DeviceFork` already takes: reserve a destination for the owner, fork into it, and re-point
the binding, so the frozen image stops moving the moment it is catalogued. The alternative - copying
the state into a separate catalogued image and leaving the owner's binding alone - is equivalent in
effect but keeps a redundant frozen slot alive for as long as the prefix is cached.

## 21k. Withdrawn: §21j and the freeze-without-rebind reading (2026-12-11)

Both are withdrawn. `CaptureStatePlacement` has exactly two values, `DeviceFork` and `HostSnapshot`,
and **both re-bind the owner and refresh its views**:

```cpp
// DeviceFork
state_store->freeze(transaction.source_state);
begin_fork(source, destination); sequence.state = {source, destination, pending}; refresh_state_views(...);

// HostSnapshot
state_store->split_device_replica_identity(source, destination);
sequence.state = {destination, destination}; refresh_state_views(...);
```

So the owner does not keep writing the catalogued image, and the catalogue entry is a frozen handle
distinct from the owner's new destination. The `begin src_slot=0 dst_slot=1` in the fork trace is
precisely the owner being re-bound, i.e. the mechanism working, not failing.

Two rounds of mechanism hypotheses have now been written and withdrawn (`§21j`, `§21k`). The lesson is
the one this note keeps repeating: reading the code has produced three wrong theories, while each
probe has produced one right fact. **Do the measurement first.**

### The measurement that is actually needed

Hash the **catalogued shared checkpoint** (not the lanes' slots) at two moments:

1. immediately after publication, and
2. at every `begin_fork` that names it as `source`.

If the hash at (2) differs from (1), the catalogue entry moved. If it does not, the entry is correctly
frozen and the divergence is in what each lane does *after* forking - which the fork trace already
shows is asymmetric: the first lane forks the original checkpoint (`src_slot=0`), the second forks the
first lane's post-fork image (`src_slot=1`), so the two lanes resume from **different frontier
states**, and a difference in the prefix they cover is the remaining candidate.

## 21l. The two lanes resume through *different* paths, with different state (2026-12-11)

Hashing the fork source and destination at the fork sites gives the first measurement that explains
the lane asymmetry observed all along:

```
[fork] begin src_slot=0 dst_slot=1                       (capture publication)
[fork] begin src_slot=1 dst_slot=2
[ckpt] private-fork src=1 src_hash=468abb546116d1de dst=2 dst_hash=cee88307237ad921
[fork] begin src_slot=1 dst_slot=2
[ckpt] before-fork  src=0 src_hash=fb6389a1517db6d2 dst=3 dst_hash=6dd643f6882b0383
[fork] begin src_slot=0 dst_slot=3
```

The two requests of the pair do not share a resume path at all:

| lane | site | source | state hash |
|---|---|---|---|
| A | **private continuation** (`prefill.cpp` private fork) | slot 1 | `468abb546116d1de` |
| B | **shared prefix** (retained materialization fork) | slot 0 | `fb6389a1517db6d2` |

So lane A resumes through the same private-continuation path the solo run used, which is exactly why
`serial == lane1` and `serial != lane2` in every reproduction: **A is not just similar to the solo run,
it takes the identical path.** Lane B is the one that goes through the shared-prefix catalogue, and it
receives a different state for what is nominally the same prefix.

That reframes the whole investigation. The question is no longer "why does co-batching change the
arithmetic" but:

> For the same prompt prefix, why does the shared-prefix catalogue yield a different state than the
> private continuation?

Two candidates, both checkable with what is already instrumented:

1. the two paths record **different frontiers** - the catalogue stores `transaction.group.frontier`
   while the private continuation stores the continuation's own frontier, and a one-token difference
   is enough;
2. the catalogue's state was captured **before** the last prefix token was folded in (e.g. at the
   capture group's frontier rather than the cursor the request actually reached).

The check is to print both frontiers next to the hashes above (`shared.frontier` and the continuation's
frontier at the same moment) and compare them with the prompt length.

## 21m. The two identical requests resume from different positions (2026-12-11)

One line per request, printed at `start_sequence`, settles the shape:

```
[plan] lane=0 reuse=2 base=25 prompt=29 private=1 shared=0 shared_frontier=-1
[plan] lane=1 reuse=5 base=23 prompt=29 private=0 shared=1 shared_frontier=23
```

**Both requests carry the same 29-token prompt and resume from different positions**: lane 0 from 25
through a *private continuation*, lane 1 from 23 through the *shared prefix* (whose recorded frontier
is 23). Lane 0 therefore prefills tokens 25..28, lane 1 prefills 23..28.

That also disposes of "the second lane never prefills" (§21g): it does prefill, just six columns, which
is below the eight-column width the earlier probe required to look like a prefill.

### Why this is enough to explain the divergence

Resuming at 23 and at 25 must produce the same state at 29 if both checkpoints are faithful records of
the same token stream. They do not, and the reason the pair disagrees is simply that **the two requests
are not doing the same work**: one folds tokens 23..28 into a state that already covers 0..24, the
other folds them into a state recorded at 23.

So the defect is a **frontier disagreement between the private continuation and the shared prefix for
the same prefix**. Either

1. the private continuation legitimately covers 25 tokens where the shared prefix only covers 23, in
   which case the shared prefix is a *shorter* cached prefix - and lane 1's arithmetic is correct but
   different, meaning the two answers are both "valid" for different amounts of cached history, which
   is still a contract violation for a greedy server; or
2. one of the two recorded 23 / 25 is off by one against the state it actually stores - the shape
   `shared.backend_frontier = group.frontier - 1U` in `capture.cpp` is the kind of place that happens.

Candidate 2 is checkable and cheap: hash the shared prefix's state at its recorded frontier and compare
it against the state the solo run holds after exactly that many tokens. If they differ, the catalogue's
state and its recorded frontier are inconsistent, and that is the whole bug.

### Note on what this means for the earlier hypotheses

Every earlier hypothesis assumed the two lanes were doing the same work on different resources. They
are not: they resume at different offsets. That is why the state hashes always differed, why
`--no-prefix-reuse` "fixed" it (both then resume at 0, identically), and why nothing in the fork
machinery was ever going to explain it.

## 21n. The mechanism: resume position changes the floating-point association (2026-12-11)

§21m established that the two requests resume from **25** and **23** for the same 29-token prompt. That
is not a corrupted cache - both frontiers are legitimate; they differ because one request found a
*private continuation* covering 25 tokens (the one the solo run left behind) and the other, that
continuation having been consumed, fell back to the *shared prefix* at 23.

Folding tokens 23..28 into a state that covers 0..22 and folding 25..28 into a state that covers 0..24
is the same mathematics but **not the same floating-point association**. The difference is small - the
earlier margin dump shows the same argmax with a different margin - and it flips the occasional token.
So:

> A greedy answer depends on how much prefix happened to be cached when the request arrived.

That is the whole defect, and it explains everything in this note without requiring any of the
mechanism hypotheses that were tried and withdrawn: `--no-prefix-reuse` removes it because both
requests then resume at 0 and do identical work; serial requests agree because they reuse the same
continuation length; it needs identical prompts because only they compete for the same cache entries;
and no op, kernel, fork or slot was ever at fault.

**This is the batch/prefix-invariance class of problem.** It is not specific to Qwen4 and not specific
to this engine; serving stacks generally have it because reductions are grouped by the actual work
shape.

### The fix, and why the first attempt failed

The answer is to make the resume position a function of the **prompt alone**, not of what happened to
be cached: round it down to a fixed quantum, so a 29-token prompt always resumes at 0 and a 600-token
prompt always resumes at 512.

The first attempt rounded `request_plan.reuse_base` where it is copied into `RequestControl::Prefill`
(`materialization.cpp`), and every co-batched request then failed with HTTP 500. That is the right idea
in the wrong place: by then the plan has already reserved state and KV for the planned frontier and
computed its capture groups, so lowering the base invalidates them.

**It has to be applied inside the planner, before the source is selected and resources are reserved**
(`request_plan.cpp`): quantize the frontier first, then let selection, reservation and capture-group
planning run against the quantized value.

A second attempt quantized `plan->reuse_base` *after* the selection block and forced the below-quantum
case to `reuse_base = 0, reuse = Root, source_mode = Retain`. The engine refused to start a request:

```
FATAL warmup failed | 174 ms | isolated-feasible request is blocked in an idle Engine
```

because the reservation, the capture groups and the source bookkeeping had all already been computed
for the unquantized frontier, and mutating the decision afterwards leaves them inconsistent. The
quantization must therefore be part of the *decision*, not a correction applied to it:

* it belongs before the branch that picks a private continuation, a shared prefix or a checkpoint, so
  the selected candidate's frontier is quantized before anything is reserved from it;
* the below-one-quantum case must go down the existing "no source" path rather than rewriting
  `reuse`/`source_mode` afterwards - a request that resumes at 0 has no source at all;
* a small quantum (32 rather than 512) is enough: it makes 23 and 25 both quantize to 0, and it costs
  at most 31 re-prefilled tokens on long prompts instead of 511.

Cost: at most `quantum - 1` extra prefill tokens per request. With 512 that is a few hundred tokens on
top of a prompt that is usually thousands, in exchange for a greedy answer that does not depend on
traffic.

## 21o. Third attempt: disabling reuse for greedy makes it worse (2026-12-11)

The safest-looking policy fix - turn prefix reuse off for greedy requests, since only greedy needs
determinism and a sampling request is non-deterministic anyway - was tried at the point where the
request's plan is built (`base->allow_prefix_reuse = options.allow_prefix_reuse &&
options.sampling.temperature > 0`). It made things **worse**: three requests that previously gave
`serial == lane1 != lane2` now give `serial != lane1 != lane2`, all three differing, with no error in
the log and all three answers well-formed (160, 160 and 165 characters).

That is not the expected outcome for "everyone resumes at 0", and it is worth recording as an
unexplained result rather than dismissing: with reuse disabled there is no cache entry to compete for,
so the remaining difference must come from something that varies between requests even at
`reuse_base == 0` - the first candidate is that `--greedy` does not reach
`options.sampling.temperature` as exactly `0.0F` and the flag is therefore not doing what the
experiment assumed, the second that disabling reuse also clears
`summary.publish_continuation` and something downstream depends on it.

**Both are cheap to check** (print `options.sampling.temperature` and `allow_prefix_reuse` per request)
and neither was verified before the change was reverted. Written down so the next attempt measures
before it edits, which is the lesson §21k already recorded and this round repeated.

## 20. Status and handoff (2026-12-11)

### What is fixed

| Fix | Evidence |
|---|---|
| Indexer masked top-k filled tie slots in atomic arrival order | `tests/ops/test_indexer.cpp::run_topk_masked_ties`, fails on the old kernel, passes now |
| GDN fused convolution did not round its accumulator to BF16 where the materialized path did (§9) | `ninfer_gdn_input_proj_conv_snapshot_test`, and the 27B sweep's failures dropped from 5/10 to 2/10 |
| PLE's per-lane state was clobbered by a reset that ran after the staging, so a fresh request inherited the previous request's PLE convolution state | single-request determinism: 6/6 at 24 tokens, 4/4 at 64, 8/8 at 200 |

Single-request determinism is therefore solved at the shapes that matter for greedy repeats.

### What is localized but not fixed

**A first version of this section said the divergence was in PLE. That is withdrawn** (§19, §21): the
evidence was a token continuation judged after changing the model's mathematics, and the margin dump
shows the batched logits move for *every* lane - including the one whose tokens still match - so token
equality cannot support a conclusion either way.

What is left, stated only in terms of measurements that do not perturb the model:

- co-batching changes the logits of every lane at positions past the first round: at position 7 a solo
  call and a one-request two-lane engine both read `arg=22 margin=5.0625`, while the first lane of an
  identical pair reads `arg=11 margin=6.6875` (§21.1). Token sequences only show this for the lane whose
  margin crosses zero.
- the very first co-batched round still agrees (`arg=15 margin=5.875` everywhere), so whatever changes the
  arithmetic starts after it.
- the first differing residual is layer 5's output, inside a GDN layer whose input matches the solo run's
  (§16.2g).
- it needs two *identical* requests: two different prompts co-batch exactly, tokens and behaviour (§19).

Everything else is cleared, each with its own evidence:

- attention (sparse attention, indexer), MoE, GDN projection, GDN recurrent update: bitwise
  single-versus-batch op tests with distinct per-lane data, all passing;
- the fused projection at the decode shape (`B=lanes, W=1`), including the state it writes: the
  `run_batched_case` per-lane rerun reports zero differences (§18.2);
- `CUDA_LAUNCH_BLOCKING=1` leaves the divergence unchanged, so it is not an asynchronous-ordering race;
- prefix identity (`prepare_tokens(..., false)`) leaves it unchanged;
- two requests with *different* prompts co-batch exactly, so the defect needs two *identical* requests.

### Reproducer

```
out\batchdiv\engineprobe.exe out\qwen4_35b_a3b_q4e_q8.ninfer raw test
```

prints `solo`, `alone`, the identical pair's two lanes, then a distinct-prompt pair. The reference
output is `solo == alone == pair lane a`, `pair lane b` diverging from the third token on, and
`p lane matches solo 1 | q lane matches solo 1` for the distinct pair.

### The staged n-gram embedding is not a pure per-lane function

Two measurements pin the defect to the staging rather than to any kernel:

1. **Content matters.** Replacing the staged embedding with a constant (a `cudaMemsetAsync` of the
   lane's slice, everything else in PLE unchanged) makes the pair deterministic:
   `a==b 1, solo==a 1, alone==a 1`. So the divergence is produced by the *values* staged as the lane's
   n-gram embedding.
2. **Those values are not stable, and they leak across lanes.** Probing the embedding each lane actually
   reads, with its cache position:

```
--- position 6 ---
  solo   lane0 ad70a2d411ef1665
  solo   lane0 c25b5d05ed73eadf      <- the same position, staged twice, two different values
  alone  lane0 ad70a2d411ef1665
  pair   lane0 ad70a2d411ef1665
  pair   lane1 ad70a2d411ef1665      <- lane 1 reads lane 0's embedding
  pair   lane0 ad70a2d411ef1665
  pair   lane1 c25b5d05ed73eadf
```

For one position the staging produces two different embeddings within a single run, and a batched lane
sometimes receives the *other* lane's value. That is the cross-lane contamination this note has been
looking for, and it explains everything above: identical requests share a history, so a stale shift is
indistinguishable from a correct value for the lane that happened to be staged in time; different
requests diverge into different values, and the stale one lands on a different row of the table, which is
why they never showed the fault.

The likely mechanism is the per-lane history the staging is handed: `decode.cpp` builds it from
`sequence.ledger` for `[position - (ngram_size - 1), position)`, and the `n-gram` for the current token
must come from *that* history plus the current token, with nothing from the previous round. A history that
is one token short (or one token long) makes the staged row depend on the round rather than on the
sequence.

Also fixed on the way, and kept because it is correct on its own terms even though it did not change the
outcome: `decode.cpp` and `prefill.cpp` staged PLE with `stream = nullptr` (the legacy default stream)
while the round's kernels run on the device stream, so the staging copy was never ordered against them.
`program_impl.cpp` already passed the device stream. Both now do.

### Retraction: the PLE staging is complete and per lane

The staging dump, read with the phase labelled rather than only its first records, shows the opposite of
the conclusion recorded above:

```
pair  row=0 pos=6 tok=248044
pair  row=0 pos=7 tok=22
pair  row=1 pos=6 tok=248044      <- the position-6 round *is* staged, per lane
pair  row=0 pos=8 tok=15
pair  row=1 pos=7 tok=22
```

Every round is staged for every active lane, `pos=6` included, and the history is that sequence's own
two previous tokens. The two "anomalies" in the embedding probe dissolve once the *prompt* is labelled:

- `pair lane1`'s hash at position 6 equals `pair lane0`'s because the two requests are **identical**, so
  their n-grams at the same position are the same. That is correctness, not a leak.
- `solo`'s two different hashes at "position 6" are the two different `solo` prompts (p and q), which the
  earlier dump did not label.

So the staging is not the defect, and §"the first decode round is not staged" is withdrawn.

### Retraction: "disabling PLE makes it deterministic" is weak evidence

The same misreading infects the earlier headline result. Turning PLE off - or flattening its staged
embedding - does make the two lanes agree, but it also replaces the model's continuation with degenerate
repetition (`3056 271 3056 198 ...`), and a degenerate loop is exactly where a small numerical difference
does *not* flip an argmax within eight tokens. Token equality after such a perturbation therefore says
little.

What that means for the record: **the PLE conclusions in §19 and §18 are not established.** They were
drawn from an eight-token continuation of a model whose mathematics had been changed, without the
same-position logits check that §16.2f used to establish the original divergence. The criterion for any
perturbation experiment has to be the same-position logits or hidden values - as in §16.2f, where the
margins at one position read 1.7500 for a one-column call, 1.6250 for lane a and 1.1875 for lane b - not
a short token continuation.

What still stands, each measured without perturbing the model's mathematics:

- `solo == alone` at every position, so configured concurrency does not change the numbers (§17.2);
- two identical co-batched requests diverge while two different ones do not (§19, token streams);
- the embeddings are identical at the same position (§17.2), the fused projection and the state it writes
  are lane-invariant at the decode shape (§18.2), and the op families are bitwise batch-invariant;
- `CUDA_LAUNCH_BLOCKING=1` changes nothing;
- the first differing residual is layer 5's output, inside a GDN layer whose input matches (§16.2g).

The next experiment must use the same-position logits: run the pair, and for each lane print the top-1
margin at the position where they diverge, with PLE on and with PLE's staged embedding perturbed *only for
one lane*, which isolates PLE without changing the other lane's trajectory.
### The staging inputs are per lane and correct; the first decode round is not staged

Printing what the staging is handed, per lane and per round, clears the history:

```
solo row=0 pos=7  tok=22  hist=198,248044        ledger=...,198,248044,22
solo row=0 pos=8  tok=15  hist=248044,22         ledger=...,248044,22,15
solo row=0 pos=9  tok=4   hist=22,15             ledger=...,22,15,4
```

The history is exactly the two tokens before `position` (with `ngram_size = 3`), taken from that
sequence's own ledger, and the ledger is per sequence. So `decode.cpp`'s staging loop is correct.

What it also shows is the gap: **the first staged decode round is position 7**, while the round that
produces the first generated token runs at position 6. That round's PLE embedding therefore does not come
from this loop at all - it is whatever the previous staging (the prefill's) left in the lane's slice. The
embedding probe agrees: at position 6 a batched lane read the other lane's value
(`pair lane1 ad70a2d4...` equal to `pair lane0`), and the same position carried two different embeddings
across the run.

`stage_ple` - the prefill entry - stages lane 0 of its runtime
(`stage_ple_lane(..., lane = 0, lanes = 1)`), so a prefill leaves a single lane's slice filled. In a
two-lane decode, `ple_inject` reads one slice per lane, and the round at position 6 reads a slice no
staging wrote for that lane.

Next: establish which path serves the position-6 round (`decode_ordinary_batch` stages it, the probe says
it does not, so something else does) and give it per-lane staging; or, equivalently, stage lane `row`
from `stage_ple` too and make the first round's embedding a function of the sequence rather than of
whatever ran before it.

### What has been ruled out inside PLE

- **The convolution state.** Zeroing the per-lane PLE convolution state and skipping
  `ple_conv_state_update` does not remove the divergence (`a==b 0` still), so the difference is in the
  round's own PLE mathematics, not in what the state carries.
- **The staging copy's completion.** `stage_ple_lane` copies the gathered n-gram embedding from a
  `PinnedHostBuffer` that dies with the call, through `cudaMemcpyAsync` on whatever stream the caller
  passes (`nullptr` from `decode.cpp`). That is a use-after-free unless `cudaFreeHost`'s implicit
  synchronisation happens to order it, so an explicit `cudaStreamSynchronize` was measured - and it left
  the divergence unchanged, so it is not the mechanism (the change was reverted rather than kept as
  unproven hardening).
- **The staging loop's per-lane data.** `decode.cpp` stages each lane with its own `ledger` history, its
  own `token`, `start_position = sequence.execution_frontier`, `lane = row` and `lanes = lanes.size()`,
  after `bind_ple_scratch(sequence.ple, ple_scratch, row)`. `ple_inject` likewise loops lanes and every
  per-lane buffer is indexed by `slot = lane`. Reading both loops does not show a shared buffer; if the
  defect is an offset it is inside `ple_gather_host`/`ops::ple_gate`/`ops::ple_conv` at `T=1` rather than
  in the loops.

### Next step

Bisect PLE's stages with the same switch technique, in this order: the n-gram hash and gather
(`stage_ple_lane`), the projected key/value/gate math (`ple_inject_lane` up to `ops::ple_conv`), and the
injection (`residual_add`). `stage_ple_lane` is a host function per lane (`ple_hash_ids` takes one lane's
context and ids), and `ple_inject` already loops lanes, so the defect is likely an *offset* in one of
those two loops rather than a shared buffer; the per-lane slices are the place to read closely.

### Known unrelated issue

`ninfer_qwen4_persistent_state_test` does not link on this tree: `prepare_indexer_sequence` is reported
unresolved even though the symbol is present in `out/build-tests/src/models/ninfer_model_runtime.lib`
(`dumpbin /symbols` shows it defined). The rest of the test tree builds, and the op suite is green.
## 15. Still open: a batched decode step is not one arithmetic

Single-request repeats are reproducible after root cause 2 (§12.4): 6/6 at 24 tokens, 4/4 at 64 and
8/8 at 200 tokens on the repeated-sentence prompt. The *batch* route is not.

Measured on a four-lane server (`--no-prefix-reuse --no-cuda-graph`), same prompt, greedy:

| configuration | result |
|---|---|
| one request, serial reference | one continuation |
| two *identical* concurrent requests | **two distinct**; one equals the reference |
| two identical concurrent, repeated | the same split, both times |
| two identical concurrent, `--qsa-dense` | **still two distinct** - not the sparse route |
| two identical concurrent, per-lane `DecodeR8Direct` | **still two distinct** - not the projection schedule |
| `max_tokens = 1, 2, 4, 6, 8, 12`, two lanes | identical to the reference |
| `max_tokens = 16`, two lanes | **two distinct**, first differing character at offset 51 |
| the request batched with a *different* prompt | matched the reference (weak: the two only overlap partly) |

So the first generated tokens agree and the difference accumulates until an argmax flips around the
13th token, which is what a small per-step numeric difference looks like - it is not a threshold
event and not a race (the split is identical across attempts).

What this round ruled out by experiment:

- **the sparse route**: `--qsa-dense` still splits;
- **a shared prefix or a fork**: these runs report `context_cache enabled=false shared_prefixes=0`;
- **the decode projection's column-count schedule** (§11): dispatching the single-column
  `DecodeR8Direct` kernel once per lane - which makes a batched step's projection bit-identical to a
  serial step's - still returns two distinct continuations. That change was reverted, since it is an
  extra launch per lane and fixes nothing;
- **within-round lane comparison**: this is not a valid instrument. Two concurrent requests sit at
  different positions and phases (the second one's prefill lags), so their per-layer hashes differ
  legitimately; only requests held at the same position can be compared that way, which the engine
  does not offer today.

Remaining suspects, after the op-level work ruled the first two out:

1. ~~the batched GDN recurrence~~ - ruled out in §16 (bit for bit equal to the single path, and
   lane-invariant).
2. ~~the MoE batch grouping~~ - ruled out in §16.1 (a token's numbers do not change with the batch).
3. **the attention path**: the only shared computation still unqualified at op level. An op-level
   comparison (one request's cells against the same cells computed for a lane in a batch) is the next
   instrument.
4. **prefill batching**: two concurrent requests can be prefilled in one round (aggregate columns
   2 x 1024) where a serial run uses 1024, and the prefill stages were only ever compared between
   requests that were prefilled separately.

The fix has to make one arithmetic hold for any batch size, not just for one kernel: the acceptance
test is that N identical concurrent requests return N identical continuations equal to the serial
result for N = 1, 2 and 4, while the `--max-concurrency 1` repeat tests stay at one continuation.

**A repeated request only diverges when it overlaps another one.** Sending the same pair of identical
requests twice into one server, with the second request delayed, isolates the condition:

| delay between the two requests | result |
|---|---|
| 0 ms (they overlap) | 2 distinct continuations |
| 1.5 s (no overlap) | 1 continuation, and it equals the serial reference |
| 4 s | 1 continuation, equal to the serial reference |

The server log shows why: with no delay the second request is admitted while the first is still
decoding and reports `queue 683 ms`, and with 1.5 s it starts after the first finished. So the trigger
is sharing a round, not the prompt length, not the dtype and not repetition - which is the same
conclusion the op-level work reached from the other side (the recurrence and the projection are both
one arithmetic, §16 and §11).

Reproduce with `out\batchdiv\stagger.ps1 -DelayMs <ms> -Tokens 32`.
Reproduce with `out\batchdiv\lanes.ps1 -Lanes <N> -Tokens <T>` (N identical concurrent requests) and
`out\batchdiv\laneorder.ps1` (one request batched with a different prompt).

## 16. The GDN recurrence is one arithmetic (op-level, and a lesson about the harness)

The engine-level chase in §15 cannot tell "a kernel computes differently" from "the request was
scheduled differently", so this was checked at op level: the same one-token 35B-A3B row (16 qk heads,
32 value heads) through `ops::gated_delta_net` (single-sequence path) and through
`ops::gated_delta_net_batch_update` (the path a decode round uses with several lanes), comparing
output and state **bit for bit**:

```
$ ninfer_gated_delta_net_test
OK gated_delta_net correctness          # includes "35b single-vs-batch"
```

The single path, the batch path, and the two lanes of one batch all agree exactly. That is now a
permanent regression case (`tests/ops/test_gated_delta_net.cpp::single_vs_batch_case`): it builds the
registered geometry, runs the single path with an in-place state, runs the batch path with two lanes
carrying the same row and two state slots seeded identically, and compares output and state bit for
bit. It uses an exact comparison on purpose - the tolerance-based cases in the same file cannot see
"two kernels, two roundings", which is the class of defect this note is about.

**A correction worth keeping on the record.** The first version of this case reported the opposite
result - batch versus single disagreeing from element zero, and the two lanes disagreeing with each
other. That was a bug in the *harness*, not in the kernel: the batch dimension is a whole contiguous
row per lane, so a lane's copy is appended, not interleaved element by element. With the interleaved
layout each lane received a different permutation of the same numbers and the comparison was
meaningless. The engine-level expectation was wrong for the same reason: with a last-bit difference
between two identical lanes, the first place to look is the instrument.

So the recurrence is ruled out as the source of the batch divergence. What remains, in the order the
evidence points:

1. **the MoE batch grouping** (`src/ops/linear/gguf/ggml_bridge.cu` places routing pairs with
   `sorted[atomicAdd(cursor + e, 1)] = p`, so the order inside an expert tile - and hence its sum
   order - follows thread arrival);
2. **prefill batching**: two concurrent requests can share one prefill round at twice the columns,
   and every prefill comparison so far was between requests that were prefilled separately;
3. the per-lane selection/gather workspace in the sparse route, which `--qsa-dense` was supposed to
   exclude but which does not explain a divergence that survives the dense route.

Instrument to use for the next attempt: build two requests that are provably in the same round and
compare their per-stage hashes (the server cannot be driven into that state from outside today, so it
needs a Program-level test rather than the HTTP path).

### 16.1 Also ruled out: the MoE batch grouping

`tests/ops/test_sparse_moe.cpp::run_batch_invariance` runs one token's row alone and then as the first
token of a batch of 2, 4 and 8, for two route patterns and all three registered codec profiles
(q4+q5, q4+q6, q8+q8), and compares the destination **bit for bit**. It passes: the router's
atomic-based pair placement does not change a token's numbers when other tokens join the batch, so
the MoE grouping is not the source either.

### 16.2c What is left is the round orchestration, and the instrument is not ready

Two more negative results this round, both narrowing the search:

- **the CUDA-graph path diverges as well.** Serving two identical concurrent requests with graphs
  enabled gives two distinct continuations (and four lanes give three), just like `--no-cuda-graph`.
  An earlier single pair happening to agree was a coincidence of a small sample. So the graph/eager
  split is not the discriminator.
- **the Program-level instrument crashes on this artifact.** `ninfer_qwen3_5_verify_batch_real_test`
  (which is exactly the "two sequences in one round" harness: it compares solo tokens against a
  two-lane engine and against a populated peer) dies with heap corruption inside its first
  `Engine::generate`, before any comparison. The same engine options work through
  `ninfer.exe` and through `ninfer-serve` (`--max-context 2048 --kv-capacity 2048 --prefill-chunk 512
  --device-state-slots 2 --max-concurrency 2` serves a request successfully), so the crash is in that
  test's own path - it prepares raw token ids and builds its own `RequestOptions` - not in the product
  route. Until that is fixed, there is no instrument that holds two identical sequences in one round.

So the remaining gap is precise but hard to observe: every op a decode round touches reproduces a
token exactly (§16, §16.1, §16.2, and §15 for the projection), yet a round with two lanes produces a
different continuation per lane. The difference therefore lives in what surrounds the ops - the
position and RoPE a lane is handed, the per-lane logits and sampling, or the KV write/gather
addressing for a round - and the next step is either repairing that test or writing a small Program
harness that submits two identical prompts, steps one round, and dumps each lane's hidden state at
every layer boundary.
### 16.2d Reproduced through the Engine API, and it is the second lane

A small harness against the public Engine (`out/batchdiv/engineprobe.cpp`, linked against the same
libraries the CLI uses) runs four cases with the test's engine options and the raw-token prompt the
verify-batch test uses:

```
solo 1-lane : 248044 22 15 4 314 220 22 15
alone 2-lane: 248044 22 15 4 314 220 22 15      equal to solo
pair lane a : 248044 22 15 4 314 220 22 15      equal to solo
pair lane b : 248044 22 15 20 16 17 18 19       different, from its fourth token
solo==1-lane-vs-2lane 1 | alone==a 1 | a==b 0
```

So the engine is not "two lanes make everything different": a one-lane engine, a two-lane engine with a
single request, and the *first* of two co-batched requests all agree. The **second** request in the
round is the one that changes, deterministically. That is the sharpest form of the defect so far, and
it needs no HTTP, no sampling and no long prompt to reproduce.

It also exposes a blind spot in the op-level work above: every batch-invariance case fed the *same*
row to both lanes, which cannot detect cross-lane contamination - a kernel that reads the
neighbouring lane's data, or writes into its slot, looks perfect when both lanes hold the same
numbers. The op cases have to be repeated with distinct per-lane data (lane b carrying a different
row) and lane b compared against a solo run of that row before any op can be called batch-invariant
in the sense this bug needs.

The rerun with distinct lanes is done and all three pass: the MoE case feeds patterns p, p+1, ...
across lanes, the GDN case gives each lane its own row, the attention case gives each column its own
data, and in every case each lane reproduces a solo run of *its own* input bit for bit. So the ops are
batch-invariant in the stronger sense this bug needs, and the difference is in what the engine feeds
the second lane rather than in the ops themselves.

### 16.2f The layer stack matches; the logits do not

With per-lane ingress and per-lane logits probes on the plain decode path (`NINFER_PROBE_INGRESS`,
`NINFER_PROBE_LOGITS` in `program/decode.cpp`) the round is fully visible:

- the ingress is correct for both lanes - token, cache position, rope position, KV row and state
  slots all agree with what each sequence should be at that step;
- the per-lane **logits differ at the same position**, and by far more than a last bit:

```
batch=1   p7 arg15 m1.7500   p8 arg15 m0.1250   p9 arg314 m0.8125
batch=2   p7 arg15 m1.6250   p8 arg15 m0.7500   p9 arg314 m1.0000    lane a
          p6 arg22 m5.3125   p7 arg15 m1.1875   p8 arg15 m1.0000    lane b
```

  and lane a and lane b disagree with each other at the same position as well (p7: 1.6250 vs
  1.1875), which is a column-*index* dependent difference, not a column-*count* one.

So the layer stack is not the problem (its residuals are one shared sequence across positions, §16.2e);
the difference appears in what comes after it: the hidden collapse and the lm_head projection that
produce `logits`. That projection is the one call in a decode round that runs with `columns ==
lanes`, and it is the only remaining shape-dependent GEMM in the round.

A first suspect checked and cleared: `stage_ple_lane` applies the lane offset a second time
(`embedding_offset = width * tokens * lane * 2`) although `bind_ple_scratch` already bound the runtime
to its lane's slice. Removing that double offset changes nothing - it is self-consistent, because the
plan's embedding view is built from the same pointer it was written through - so it was reverted.

### 16.2g Localized to one layer: the first difference is a GDN layer's output

Aligning the runs by position (solo's first decode round and the pair's second lane both sit at
position 6 with the same input token, because the two lanes are one position apart, §16.2e) and
comparing the per-layer residual hashes gives the first concrete location:

```
layer 0..4 out : equal
layer 5 out    : solo 17fa5058...  pair lane b dd9a7b56...   <-- first difference
layer 6 out    : solo e6e121c0...  pair lane b ec1246f8...
```

Qwen4's layer pattern is three linear-attention (GDN) layers then one full-attention layer, so layer 5
is a **GDN layer** whose input is identical to the solo run's and whose output is not. That puts the
batch dependence inside the GDN block - the projection, the causal convolution, or the recurrent
update - not in the attention path, the MoE, or the lm_head.

The convolution is the first thing to check there, because its plan still chooses the schedule by shape
(`if (batch_size > 1) return Materialized;` and `if (cols == 1) return DecodeFused;` in
`q8_gdn_input_conv_resolve_plan`), so one lane and two lanes take different kernels. The §9 fix made
their rounding agree at the epilogue and reduced the batch-invariance failures on the 27B from 5/10 to
2/10, but it evidently does not make them identical, and on this artifact it changed nothing.

A stage-by-stage probe inside the GDN block (`NINFER_PROBE_SNAPSHOT`, hashing the fused projection's
input and its q/k/v/z outputs per lane) ran, but its result is **not** usable as evidence, and the
reason is worth writing down: the probe printed no position, so the two-lane rounds could only be
compared against a *set* of one-lane hashes, and almost none of the batched values appeared in that
set. That is expected even when the arithmetic is identical, because the lanes and the solo run do not
cover the same positions in the same order - the same alignment failure this note keeps hitting
(§15, §16.2e).

So the instrument needs one more field before it can convict anything: **print the cache position with
every hash**, then compare a batched lane against the solo run *at the same position* (the two are one
round apart, §16.2e, so the mapping is `pair round k, lane b` <-> `solo round k`). With positions in
the dump, the layer-5 result above can be walked inward stage by stage - projection input, then
q/k/v/z, then the recurrent update - and each step either matches or it does not.
Next: an op-level column-invariance check of the GDN projection+conv pair - column 0 of a one-column
call against column 0 of a two-column call, and each column against a solo run of its own row - which
will say whether §9's unification is complete or whether the two schedules still differ somewhere else
(the order the convolution taps are applied, or where the per-tap rounding lands).
The code confirms the mechanism is available: `ops::linear` dispatches by weight type and then selects
its kernel with the token count in the key -

```cpp
// src/ops/linear/linear.cpp
case QType::Q8_G32_FP16: detail::q8_dispatch(x, w, out, policy, stream); return;  // -> select_q8_launch(output_rows, input_rows, tokens, policy)
```

and `linear_workspace_capacity_bytes` calls the same selector for `min_tokens` and `max_tokens`, which
is only meaningful because the selector keys on the token count. A decode round runs *every* linear
with `tokens == lanes`, so one request and a batch of two take different kernels, and the logits
difference measured above is what that looks like at the end of the stack.

That also makes the fix concrete rather than exploratory: the projection's kernel must not depend on how
many columns are present. Either pick one kernel for the whole decode range (1..lanes) and let it loop
the columns, or make the per-column arithmetic of the variants identical. The first is the same shape of
change as the convolution fix in §9, and the acceptance tests for it already exist: the Engine harness
(`solo == alone == lane a == lane b`) and the three op-level batch-invariance cases.
Next: an op-level check of the lm_head projection across column counts, in the same style as the
other op cases (column 0 of a one-column call against column 0 of a two-column call, and each column
against a solo run of its own row). Whatever schedule it picks, it has to give one arithmetic per
column regardless of how many columns are present.
### 16.2e The lanes never run in lockstep, which is why the hash comparison needs positions

Dumping per-lane residuals in the co-batched rounds (`NINFER_PROBE_LANE`, printing a hash per column
of the residual) shows how the engine actually schedules the two requests:

```
LANESHAPE phase=0 columns=6 lanes=0 width=0     prefill: one request at a time, six tokens
LANESHAPE phase=1 columns=1 lanes=1 width=1     decode: one lane
LANESHAPE phase=1 columns=2 lanes=2 width=1     decode: two lanes in one round
```

In the two-lane rounds the hashes are *shifted*, not equal: lane b's input at round N is lane a's
input at round N-1 (`c1 = 32be...` at round N equals `c0 = 32be...` at round N-1). The two requests
were submitted together but the engine admitted them one round apart, so they stay one position out of
phase for the rest of the generation. Comparing `c0` against `c1` therefore compares different
positions and proves nothing - the same trap as the earlier within-round comparison (§15).

What is still solid from this run is the first-order result: both lanes see the *same* residual at the
same position (each lane's sequence of hashes is a contiguous slice of one shared sequence), yet lane b
produces a different token from index 3 onward. That means the difference is downstream of the
last probed residual - the output head, the logits buffer, or the per-lane sampling - not in the layer
stack. The next probe belongs there: dump the per-lane logits (or their argmax and margin) for the
round in which the two lanes' tokens first differ.
Next: instrument the engine's round body to dump lane b's hidden state per layer in a co-batched round
and compare it against its solo run. The reproduction above takes seconds, so that comparison is now
cheap.

### 16.2 Attention is batch-invariant too (real 35B geometry)

The earlier attempt failed on its own fixture (§16.3 kept below for the record). With the registered
35B-A3B geometry (head_dim 256, 16 query heads, 2 kv heads) and a caller-owned split-K scratch - the
documented way to run this op repeatedly - one column produces the same numbers alone and as the
first lane of a two-column call where *both* columns do real attention:

```
$ ninfer_sparse_attention_test
OK sparse_attention
```

The comparison is `tests/ops/test_sparse_attention.cpp::run_batch_invariance`, bit for bit, and it
now runs in the default suite.

That clears the last shared compute op. Every op a decode round touches - the GDN recurrence, the GDN
input projection (by the per-lane experiment of §15), the MoE and the attention - either reproduces a
token exactly regardless of the batch or was shown not to be the cause. What has *not* been checked is
the round orchestration around the ops: the positions and RoPE a lane is handed, the per-lane logits
and sampling path, and the KV write/gather addressing for a round. The next instrument is a
Program-level test that puts two identical sequences in one round and compares their per-stage
hashes, which the HTTP path cannot arrange (the earlier engine-level attempts never held both
requests at the same position, §15).

### 16.3 Record: the first attention fixture was wrong

The first attempt used a hand-written small geometry (head_dim 8, 2 query heads, 1 kv head, three
selection rows) and got two results: with the second column fully masked the first column was
bit-identical between the one-column and two-column calls, and with the second column carrying a real
selection the test process died with heap corruption (`0xC0000374`) before comparing anything.

That was the fixture, not the op: the geometry was invented rather than derived from the model, and
the workspace for the split-K partials was guessed (`sparse_attention_scratch_bytes(...) + 256`). The
rewritten case derives the geometry from the artifact's own config and passes the scratch explicitly,
which is the contract for repeated calls. Keeping the note because "it crashed" is how a correct op
gets a reputation it does not deserve: derive op-test geometry from the registered shapes, and size
op scratch through the query the op documents.

## The 2-lane 500 under `--spec mtp`: batched MTP verification staging is unimplemented (2026-12-13)

Two requests that actually overlap on a server started with `--max-concurrency 2 --spec mtp` both
return HTTP 500. The response body carries the cause, which the ERROR line in the log does not:

```
Qwen4 PLE: batched MTP target verification staging is not implemented
```

`src/models/qwen4_moe/program/decode.cpp` raises it in the MTP verify-round builder when
`lanes.size() != 1`: the round builds one `execution::PlePlan`, which cannot represent two lanes, so
the batched form was never written. Requests that arrive one after another never take that path, which
is why the symptom looks like "only 2 concurrent requests are unusable" rather than a PLE defect.

Two candidate fixes, neither implemented yet:

1. run the round per lane - call `decode_mtp_batch` once per single-lane span and reassemble the
   `BatchedGeneratedRound` rows (`tokens`, `row_counts`, `row_stride`, layout at `decode.cpp:1036`).
   Both requests keep speculative decoding; the GPU work is serial across lanes;
2. cap the combination at startup (`PLE + --spec mtp + concurrency > 1` -> warn and serve one
   request at a time). Smallest change, no 500s, no parallelism.

A first attempt that routed a multi-lane MTP round to `decode_ordinary_batch` failed with
`ordinary batch execution requires the ordinary backend`: the backend is still `Mtp`, so plain batch
is refused. Degrading therefore has to switch the round's backend or its budget, not just the entry
point.
### Resolution for the 500: refuse the unsupported combination at startup (2026-12-13)

`validate_target_options` now rejects `--spec mtp` with `--max-concurrency > 1` on a PLE model:

```
qwen4 PLE stages one lane's MTP verification per round, so --spec mtp does not support
--max-concurrency above 1; run with --max-concurrency 1 (requests queue) or without --spec mtp
```

The two configurations that do work, both measured on this artifact with bf16 KV:

| configuration | behaviour |
|---|---|
| `--spec mtp --max-concurrency 1` | speculative decoding, one request at a time, ~164 tok/s |
| `--max-concurrency 2` without `--spec mtp` | two requests genuinely parallel, verified correct |

Two overlapping requests on the second configuration answer correctly - `hi` -> "Hi! What's on your
mind today?" and `你是谁` -> "我是千问，由阿里巴巴集团自主研发的大语言模型。" - with `req#1` and `req#2`
both admitted at the same timestamp.

An attempt to keep concurrency and simply switch the round to `decode_ordinary_batch` failed earlier
with `ordinary batch execution requires the ordinary backend`, and switching only the plan's
`speculative_backend` to `None` failed at startup with `speculative accept workspace: invalid draft
interval`, because the accept workspace and the MTP allocations are sized from the unmodified
options. Making concurrency and speculation coexist therefore requires implementing the batched
staging (per-lane replay), not a flag flip.
### Why the 27B shape does not transfer, and where the refactor has to happen (2026-12-13)

`qwen3_5` (27B family) verifies a batch natively: `text.cpp`'s `target_verify_batch_impl` runs one
forward over `lanes.size()` columns with per-row `kv_table_rows` and `valid_columns`, and its MTP
side carries no per-lane state, so nothing has to be staged lane by lane. qwen4 shares that attention
machinery - the batch view, the envelope, `batch_layer_view` - and differs only in two places that
are per-round rather than per-lane:

1. **PLE staging**: one `PlePlan` per round. The plan itself is already lane-aware
   (`embedding/state/snapshot/record/runtime/start_positions` are per-lane arrays), so
   `stage_ple_lane` stages each lane into its own slice - done in `c5258f0a`, together with per-lane
   indexer rewind, PLE history advance and a per-lane `counts` row for the commit op.
2. **The MTP head and the round transaction**: `mtp_forward_hyper/tail` build one hidden state per
   round and reject the widened shape ("MTP output hidden shape mismatch"), and the round opens one
   pending transaction for all its lanes.

Replaying the whole `decode_mtp_batch` once per lane was tried twice and is the wrong layer. A
recursive call per lane trips the transaction bookkeeping ("pending transaction decision is invalid")
because the round's commit expects one decision for the batch. The replay has to live *inside* the
round, after the transaction is opened: stage and run the MTP head per lane, then accept and commit
once for all lanes.

State as shipped: `--max-concurrency 2` without `--spec mtp` serves two requests in parallel
(verified), and `--spec mtp --max-concurrency 1` keeps speculation; the combination is refused at
startup. Making it work is the refactor described in (2), not a wiring change.
### Pinpoint: the MTP AR bridge carries one hidden state, not one per lane (2026-12-13)

Chasing "MTP output hidden shape mismatch" with two lanes lands on `mtp_forward_batch`
(`text.cpp:962`), whose `mtp_hidden` argument comes from `state.execution.io.mtp->ar_hidden` -
one tensor, one slot. The autoregressive bridge in
`src/models/qwen4_moe/program/speculative/mtp.cpp:35-46` writes `ar_hidden`, `draft_tokens` and
`position` for a single lane every step, so a second lane has nowhere to land.

That splits the work cleanly:

* the target verify (`target_verify_batch_impl`) already runs one forward over `width * batch`
  columns and needs nothing;
* the MTP AR scratch (`io.mtp->ar_hidden`, `draft_tokens`, `position`, `ar_positions`,
  `ar_rope_positions`, `ar_valid_columns`) needs a lane dimension, and the bridge then runs once
  per lane writing that lane's slice.

Until that lands, the combination stays refused at startup and the two working configurations are
unchanged: `--max-concurrency 2` without `--spec mtp` (parallel) and
`--spec mtp --max-concurrency 1` (speculative).
### Correction: the failure is on the prefill side, not the decode round (2026-12-13)

The shape mismatch does not come from the batched decode round. The decode AR scratch is already
per-lane - `mtp_decode_batch_body` slices `frame.ar_hidden`, `frame.next_hidden` and the AR position
vectors with `slice(1, 0, batch_size)` - so a two-lane decode has its slices.

What fails is two lanes prefilling together. The prefill-side MTP bridge,
`mtp_bridge_and_propose(PrefillContext&, next_token, previous_hidden, position, rope_position, ...)`
in `program/speculative/mtp.cpp:13`, takes one position and one three-axis rope position, writes the
single `io.mtp->ar_hidden` / `draft_tokens` / `position`, and calls `mtp_forward_batch`, which
requires `mtp_hidden` of exactly `{hidden, T}` for its own `T`. With two lanes in one prefill that
`T` no longer matches.

So the remaining work is smaller than "add a lane dimension everywhere", and it has a cheap option:

* **serialize the prefill** when more than one lane enters it with MTP drafting enabled (the bridge
  then always sees one lane), leaving the batched decode round untouched; prefill is the phase where
  two requests almost never need to be in lockstep, and 10k tokens cost about 2.6 s either way;
* or give the prefill bridge per-lane IO (its own `ar_hidden`/`draft_tokens`/`position` slices and a
  per-lane loop), which is the same shape of change the decode round already has.

The first option is what the next step should try: it is local to the prefill path, it cannot
regress the single-lane path, and it decides quickly whether the batched decode round is already
correct once the prefill stops handing it two lanes through a single-lane bridge.
### Concurrency with speculation now works (2026-12-13)

Two fixes, both required, both small once the diagnosis was right:

1. **The bridge token was not sliced.** `mtp_bridge_and_propose` passed `io.token` whole, which is
   sized for the configured concurrency, so `mtp_forward_batch` read `T = max_concurrency` and
   rejected the one-slot AR hidden. It now slices the token to one column.
2. **The decode-side MTP head ran the whole batch as one sequence.** `mtp_forward_decode_batch`
   called `mtp_forward_core` once with `{hidden, width, batch}` tensors while the head takes
   `T = hidden.ne[1]`, i.e. one sequence's width; the trailing batch dimension then failed the shape
   assertion. It now runs the head once per lane with that lane's slices of ids/hidden/positions and
   its own output slice.

The startup refusal is gone, so `--spec mtp` and `--max-concurrency > 1` coexist:

| configuration | behaviour |
|---|---|
| `--max-concurrency 2 --spec mtp` | two requests served concurrently, each speculative |
| `--max-concurrency 2` (no spec) | two requests served concurrently, no speculation |
| `--max-concurrency 1 --spec mtp` | one request at a time, speculative |

Measured on this artifact, bf16 KV, `hi` and `你是谁` fired together through the HTTP endpoint:

```
req#1 TTFT 222 ms | total 909 ms | output 59 | queue 102 ms
req#2 TTFT  84 ms | total 618 ms | output 47
```

and the sequential comparison on the same server (prefix cached, 82.6% hit) is TTFT 32/42 ms with
totals 390/533 ms. The two requests no longer collide; the second lane's queue time in the concurrent
pair is the round it waited for, not a failure.