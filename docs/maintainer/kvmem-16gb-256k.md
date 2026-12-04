# KVMem on a 16 GB card: a 256K workspace from a device budget

Active work plan for turning the existing compacted-view research into a paging store that
fits a 256K multi-turn workspace on a 16 GB card. Everything below is scoped to *this*
milestone; the 1M workspace, NVMe tier, and rope scaling are explicitly out of scope.

## 0. What this delivers, measured

A paged device pool now carries a 256 K workspace. Everything below was run on the H20-3e
(sm_90, 96 GB) with the repository build; the 5060 Ti run is the operator's step and its
configuration is the one in `docs/kvmem-16gb-playbook.md`.

| Claim | Measurement |
|---|---|
| Session survives compaction and restore | 60 turns answering a fact planted in turn one |
| Full 256 K timeline on a small pool | 259,861-token prompt in a **4.56 GiB** pool (rk4v4 KV) |
| Same on a second model | Bonsai-2.5 to 257,101 tokens, every turn correct, 47 tok/s |
| Retrieval quality from the tier | needles at 33/67/100 % depth; 58 consecutive answers to 248 K |
| Any KV dtype | bf16 64 KiB/token, int8 33, rk4v4 17 — all page and recall |
| Concurrency | two sessions page one pool, each keeps its own reuse chain |
| Explicit rejection | cold prompt beyond the pool: `context_length_exceeded`, Engine keeps serving |
| Cost of a follow-up turn | ~6 s per 4 K new tokens; the pool size does not change it |

The configuration that fits a 16 GB card end to end is `Ternary-Bonsai-2.5-27B-PTQ1` (5.54 GiB of
weights) with `--kv-capacity 262144 --kv-dtype rk4v4`: about 10.1 GiB total for a full 256 K
workspace.

## 1. Target

| Item | Value |
|---|---|
| Card | RTX 5060 Ti 16 GB (sm_120a, 36 SM) |
| Weights | GSQ-RCO 27B, ~12 GB |
| Device KV budget | ~3 GB (the pool the timeline is paged through) |
| Timeline | 256,144 tokens, i.e. inside the artifact's position capacity |
| KV storage | int8 first; 4-bit (`rk4v4-e8`) is a later capacity option |
| Concurrency | 1-8 lanes, as the product already allows |

The timeline stays inside `max_context`; nothing here needs rope scaling. The milestone is a
*capacity* milestone: the same 256K workspace the 32 GB card holds natively, on a card that can
only keep a fraction of its KV resident.

## 2. Why the current branch cannot get there

`docs/maintainer/long-context-workspace.md` records the research line: Mean-K selection, the
compacted view, the address swap. It compacts *once* and releases the dropped pages, so the
history after a compaction is gone. It also never runs with a device pool smaller than one full
timeline, because the planner floors the pool at `page_count(max_context)`.

The measured consequence worth keeping: int8 KV moves the 32 GB card from 208,512 to the full
262,144 position capacity and is faster at the same time. That is the storage this milestone
pages.

## 3. Budgets

Two independent capacities per lane:

- **Timeline** (`max_context`, position capacity): what a request may address.
- **Device pool** (`--kv-capacity`): how much KV can be resident at once. Today it must cover one
  full timeline per lane.
- **Host KV** (`--host-kv-mib`, default 8192): the backing store the paged blocks live in, shared
  with the prefix cache.

Paging is legal when the device pool is smaller than the timeline. The planner accepts that
configuration; a request whose prompt does not fit the pool is refused at admission with the page
counts, rather than failing part-way through prefill.

## 4. Design

### 4.1 One bank, one view per sequence

```
sequence
 ├── bank   inactive address: the whole history in chronological page order, mostly host-resident
 └── view   active address: the selected pages, compacted, entitlement <= the device pool
```

Invariants:

1. `bank.committed_frontier == text_kv_valid + rope_delta`; the timeline is conserved.
2. Every view page is the *same* logical page as the bank page it came from (shared reference).
3. An active view is fully device-resident; a host-only page is restored before it is mapped.
4. A page may be demoted only when its host replica matches `content_epoch` and
   `committed_columns`.
5. Every stage-out is published before any stage-in starts (the destination pool is bounded).
6. A dropped page is either `Paged` (in the bank, recallable) or `Evicted` (host budget refused,
   not recallable, counted).

### 4.2 One recall point

1. Score the boundary (existing `report_recall_boundary`).
2. Fold the view's new tail pages into the bank.
3. Select blocks (`plan_recall`), pinned sink and recent compulsory.
4. Plan movement: `stage_in` = selected but host-only, `stage_out` = device but not selected.
5. Reserve host extents and device pages; refuse into `Evicted` when the host budget is short.
6. Copy out, publish, drop device replicas, fork the new view, activate it (restore), release the
   old view.
7. Update `rope_delta` / `text_kv_valid`, rebuild the index, trace the paged/evicted counts.

Failure at any step restores the previous view and position bookkeeping; a half-compacted
sequence is never observable.

### 4.2.1 What the first live compaction measured (2026-12-04)

A 10,425-token prompt against `--max-context 16384`, with `NINFER_KV_RECALL_BUDGET=4096`, compacted
once:

```
kv recall: boundary 10368 tokens, 81 blocks -> view 4096 tokens (dropped 6272), 32 blocks kept
kv recall: kept blocks 0..21 26 73..80
kv recall: applying pages 64 visible 4096 row 0
kv recall: growth entitlement stays at 64 (std::bad_alloc)
kv recall: applied view 4096 tokens, rope delta 6272, next sample 10368
```

The next decode step then failed with `KV coverage exceeds active entitlement: tokens=4097
required_pages=65 mapped_pages=64 entitlement=64`. Two defects to fix before any acceptance run:

1. **No generation reserve.** The budget filled the view to its last page, so the first generated
   token had no slot. The selection budget must reserve the room a request still needs to generate
   (draft window plus the output bound this request was admitted with), not just the prompt.
2. **The growth entitlement restore fails.** `resize_entitlement` returns `bad_alloc` right after
   the source address is released, so the pool is not handing back the pages the compaction freed.
   `release(source)` ignores its boolean result; that result has to be checked and the freed page
   count has to be visible in the trace before the restore is attempted.

**Root cause (2026-12-04, same session).** The pool never got the dropped pages back because a
*published continuation owns them*. With prefix reuse on, the request publishes its continuation
during prefill, so the source address's pages carry two references and `release(source)` decrements
without freeing anything:

```
kv recall: pool after release released=1 live_pages=64 max_refs=1 allocated=64 ...   # --no-prefix-reuse
kv recall: pool after release released=1 live_pages=162 max_refs=2 allocated=163 ... # prefix reuse on
```

With `--no-prefix-reuse` the whole loop closes: the compaction applies, the growth room is restored
and the request finishes normally (`HTTP 200`, answer `OK`). With prefix reuse on it used to fail at
the next decode step.

Two preconditions now make the swap a decision instead of an experiment, and a refused compaction
leaves the request running uncompacted:

- the device pool must be able to refill the view's growth room
  (`allocated + (entitlement - source_pages) <= capacity`);
- no dropped page may carry a reference another owner still holds
  (`dropping page 46 would orphan another owner's 1 reference (a published continuation or
  checkpoint still holds it)`).

Coordinating with the continuation owner is the next real blocker for multi-turn paging: either the
compaction must retire and re-publish the continuation from the new view (the materialization
transaction already owns that lifecycle), or the request must publish only after the boundary.

### 4.2.2 The bank pages history out (2026-12-04)

Same card, `--max-context 32768 --kv-capacity 16384` (a 256-page pool under a 512-page timeline),
`NINFER_KV_RECALL_BUDGET=4096`, prefix reuse off, 10,425-token prompt:

```
kv recall: staged out 99 pages, pool allocated=64 reserved=99 capacity=256 host_pages=415236096
kv recall: applied view 4096 tokens, rope delta 6272, next sample 10368, address row 0
HTTP 200, answer "OK"
```

163 pages of history became 64 resident + 99 in the host arena, the growth room was restored, and
the request finished generating normally. This is the first working paging step: the dropped pages
are *owned by the bank*, not released, so a later recall can restore them.

Two policy facts it settled:

- **The host arena comes from the context cache.** Disabling the cache (`--no-prefix-reuse`) zeroes
  `host_kv_capacity_bytes`, which leaves a paged sequence nowhere to put dropped pages. Paging
  therefore keeps the cache enabled for its host tier while forcing `allow_prefix_reuse = false`, so
  no continuation is published and no page carries a foreign reference.
- **Without a host arena the swap keeps its old meaning.** The bank is created only when the extents
  store exists; otherwise the view forks from the source and the source's pages are reclaimed, which
  is what the pre-bank code did.

This matches the reference's base configuration, which deliberately leaves its prefix cache off and
re-sends the accumulated transcript each turn.

### 4.2.3 Why a stateless turn needs paged prefill

The reference's base KVMem path deliberately leaves its prefix cache off and re-sends the whole
transcript each turn. That forces a second requirement this tree does not meet yet: the *prefill*
itself must page.

- With prefix reuse off, every turn is a fresh sequence: one prefill, one boundary, then the request
  ends. No second boundary can ever occur, so cross-turn recall cannot be exercised.
- With prefix reuse on, the published continuation owns the source's pages, so a compaction has
  nothing to drop (measured: `live_pages=162 max_refs=2`). Publishing the continuation *after* the
  boundary, from the compacted view, would retire that conflict, but the next turn then re-prefills
  a whole transcript that no longer fits the pool.

Both roads converge on paged prefill: while prefill streams a prompt larger than the device budget,
the oldest non-sink pages have to leave device memory and the view has to be rebuilt from the bank,
so the attention of the next chunk reads a bounded window. The reference does exactly this
(`--kvmem-prefill-budget`, and its FlashInfer device-paged attention path is required even for
serialized serving).

Restoring selected host pages is already wired (`stage_in` in `apply_recall_view`), but it stays a
no-op until a compaction can select a page an earlier one dropped — which is precisely what paged
prefill produces.

### 4.2.4 The coordinate split paged prefill needs

The prefill loop currently treats one number as both the timeline position and the cache row:
`staged.cursor` drives `schedule_state.text_kv_base` (`prefill.cpp:1084`) and then overwrites
`sequence.text_kv_valid` (`prefill.cpp:1139`). A page swap breaks that identity, so paged prefill is
a coordinate split, not a hook:

| Value | Coordinate |
|---|---|
| `staged.cursor`, ledger, prefix identity/digests, capture frontiers | timeline |
| `schedule_state.text_kv_base`, `sequence.text_kv_valid`, `mtp_kv_valid`, `dflash_context_frontier` | cache row = timeline − `rope_delta` |
| prompt `positions` passed to `text_rope` | timeline (the phase must not shift) |

`swap_view` already exists (`decode.cpp`), takes an explicit page set and boundary, and both callers
share it: the boundary decision, and a prefill that has to page. What remains is to make the prefill
loop compute cache rows through `timeline - rope_delta` everywhere it touches KV, then call
`swap_view` with a sink+recent window whenever the view outgrows the budget.

### 4.2.5 Paged prefill: what the first attempt measured

The coordinate split is in (`text_kv_base` and `text_kv_valid` now follow `timeline - rope_delta`),
and an opt-in hook paged a 10,425-token prefill at 160 pages:

```
kv recall: prefill paging 163 -> 160 pages, visible 10220
kv recall: staged out 3 in 0 pages, pool allocated=160 reserved=3 capacity=256 host_pages=12582912
kv recall: applied view 10220 tokens, rope delta 192, next sample 10412
ERROR req#2 failed during generation | HTTP 500
```

The swap itself worked; the *sampling* after it did not. Two things the attempt proved:

- **The address is mapped ahead of the stream.** At the first chunk, `mapped_pages` already covered
  the whole prompt, so a window computed from the mapping discarded columns the next chunk needed
  (visible 832 from a 1,024-token cursor). The window must count `text_kv_valid`, what prefill has
  written, not what the address maps.
- **The final chunk is not a normal chunk.** It samples, commits the tail hidden and the ledger, so a
  swap inside it has to keep the tail-page, `tail_hidden`, and prompt-frontier coordinates in sync
  with the new view. That is the remainder of the coordinate work; the hook stays out of the tree
  until it lands, and an over-pool prompt keeps its explicit 400.

### 4.2.6 Bank space and view space are different index spaces

The second live attempt paged a prefill at 128 pages and reached a fork failure:

```
kv recall: prefill paging 144 -> 128 pages, visible 8192, cursor 9216
kv recall: staged out 35 in 0 pages, ...
kv recall: prefill paging 144 -> 128 pages, visible 8192, cursor 10240
error: KV compacted-view source page is not stable
```

After the first swap the view maps a *subset* of the bank, so view page `i` is no longer bank page
`i`. The prefill window was built in view space while the fork reads bank space, so it selected
pages the bank does not hold at those offsets. Everything that touches pages — fold, demote,
restore, fork, and the reference guard — has to pick one space; the bank is the stable one, because
its order is the timeline.

Three fixes landed on the way, all independent of that refactor:

- **Fold only written pages.** The address maps ahead of the stream (163 pages at the first chunk),
  and an unwritten page has zero columns, so a fold of the whole mapping is rejected.
- **The bank counts as an owner.** A page referenced by the source and the bank has two references;
  the guard used to read that as "another owner" and refused every second compaction.
- **A rollback restores what it staged.** An address with a host-only page cannot be activated,
  because activation restores replicas outside its own reservation, so a failed swap has to bring
  its staged pages back before it reactivates the source.

### 4.2.7 Paged prefill and a restoring boundary (2026-12-04)

With `NINFER_KV_PREFILL_PAGES=128` over a 10,425-token prompt, the whole loop now runs:

```
kv recall: prefill paging 144 -> 128 pages, visible 8192, cursor 9216
kv recall: staged out 16 in 0 pages, pool allocated=128 host_pages=67108864
kv recall: prefill paging 144 -> 128 pages, visible 8192, cursor 10240
kv recall: applied view 8192 tokens, rope delta 2048, next sample 10240
kv recall: boundary 10368 tokens, 81 blocks -> view 4096 tokens (dropped 6272), 32 blocks kept
kv recall: staged out 97 in 30 pages, pool allocated=64 host_pages=541065216
kv recall: applied view 4096 tokens, rope delta 6320, next sample 10416
```

The last line is the milestone: the boundary compaction **restored 30 pages from the host tier**
before it published its view. `stage_in` is exercised for the first time, and the request ends with
HTTP 200.

Four things this required, all of which are in the tree:

- `swap_view` works in **bank space** end to end (fold, demote, restore, fork, reference guard).
- The index is no longer reset by a swap: blocks name timeline spans, so a reset renumbers them.
- The boundary accumulates against the **view that exists now** (`text_kv_valid - visible` grows
  `rope_delta`), not against the timeline.
- The `plan_sequence_view` check uses the true timeline (`text_kv_valid + rope_delta`), not the
  page-aligned history the boundary was scored on.

**What is still wrong: the answer is empty.** The structure runs, the numerics do not. The likely
cause is the `rope_delta` the *execution* sees: `io.rope_delta` is written once at request start, so
a swap mid-prefill leaves the position offset the kernels use stale while the cache rows moved.
That has to be re-published on every swap before this path can be trusted, and it is why the hook is
still opt-in and off by default.

### 4.2.8 A text prefill now rotates at the timeline position

`TextPrefill` carries `rope_delta`, and `PrefillContext` hands it to the text card, so a paged
prefill writes cache row `timeline - delta` while the kernels rotate at `row + delta = timeline`.
Before this the text path had no delta at all: only the multimodal prefill could shift positions, so
every key a paged prefill wrote was rotated at its row instead of its timeline position.

The boundary path confirms the bookkeeping: without mid-prefill paging the same request still answers
`OK`, and its compaction now reports `rope delta 6320` (accumulated against the view) instead of the
old `6272` that subtracted from the timeline.

**Still open: a paged prefill answers nothing.** With `NINFER_KV_PREFILL_PAGES=128` the request
finishes, the compaction reports a sane view, and the model emits an empty answer — even when the
boundary drops nothing (`NINFER_KV_RECALL_BUDGET=32768`, i.e. prefill paging alone). So the defect is
in the mid-prefill swap itself, not in the boundary selection: the next step is to compare the KV the
window holds against a windowless prefill of the same prompt (page-by-page, keys before attention),
which isolates "the swap moved the wrong page" from "the phases are still off".

### 4.2.9 Dropping one page already breaks the answer

The isolation experiment ran: a 10,425-token prompt, boundary budget wide enough to drop nothing
(`NINFER_KV_RECALL_BUDGET=32768`), and a prefill window of 159 pages so the swap drops exactly **one**
page (64 tokens):

```
kv recall: prefill paging 160 -> 159 pages, visible 10176, cursor 10240
kv recall: applied view 10176 tokens, rope delta 64, next sample 10240
HTTP 200, answer ''
```

So this is not a window-quality effect — losing 0.6 % of the prompt would not empty an answer that
reads `OK` without paging. The swap's bookkeeping is wrong somewhere outside the coordinates already
fixed. Candidates, in the order worth checking:

1. The **execution table publication**. `commit_prefix_fork` republishes the destination's rows, and
   the source row is released; a stale table would make the next chunk read the right rows out of the
   wrong pages.
2. The **address growth after the swap**. `ensure_mapped_to_tokens(base + remaining)` appends fresh
   pages after the compacted ones; if the append lands on a page the bank already owns, the view and
   the bank would disagree about a row.
3. The **final chunk's frontier**. With the swap inside the last-but-one chunk, `text_kv_valid` and
   the adoption of the writer have to agree before the tail hidden is copied.

The next measurement is a page-by-page comparison of the window's K after a paged and a windowless
prefill of the same prompt: identical K in the retained pages points at (1) or (3), different K
points at (2).

### 4.2.10 The fork is exact; the drop is what breaks the answer

Three measurements on one prompt, all through the CLI:

| Run | Result |
|---|---|
| windowless prefill | 2 tokens, page 0 hash `15e7b5226f751a1e` |
| **no-op swap** at 1,024 tokens (keeps every page) | 2 tokens, same page 0 hash, `rope delta 0` |
| paging swap, one page dropped at 10,240 | 0 tokens, page 0 hash still `15e7b5226f751a1e` |

So the fork, the table publication, the writer adoption and the release are **bit-exact**: a swap that
drops nothing reproduces the windowless run, and the K of a retained page is unchanged even when the
swap does drop one. The corruption appears only when the view actually loses pages, and it appears
whether the swap runs at 5,120 or at 10,240 tokens, and whether the window keeps a sink or is a pure
contiguous tail.

That leaves the query side: everything after the swap computes queries at rows `visible..`, with
positions equal to those rows and rotation at `row + delta`. Every quantity checks out on paper, so
the next step is to compare the **hidden state of the first chunk after the swap** against the
windowless run at the same timeline tokens. If it diverges there, the fault is in that chunk's
attention; if it matches and only the final logits differ, the fault is in the tail/sampling path.

Two diagnostics in the tree support that: `NINFER_KV_TRACE_K` fingerprints a page's K plane, and
`NINFER_KV_SWAP_NOOP` runs a swap that keeps every page.

### 4.2.11 Same timeline page, same K — and the answer still ends

At the same timeline position (1,280) the paged view and a windowless prefill hold byte-identical K:

```
windowless: K page 20 row 1280 hash 8149d238d056d1bb
paged:      K page 12 row  768 hash 8149d238d056d1bb   (timeline 1280 = 768 + rope_delta 512)
```

So the storage, the row remap and the phases of retained pages are all correct, and a swap that keeps
every page is bit-exact. What still changes the answer is *any* swap that loses pages, whether the
window keeps a sink or not, early or late in the prompt. The remaining difference is therefore inside
the execution of the chunk that follows the swap, not in the KV data.

**Decision for the next stage: stop compacting mid-prefill.** The workspace milestone does not need
it. An agent turn re-sends the transcript, so the engine's prefix match means only the new suffix is
prefilled, and the *boundary* compaction at the end of the turn — measured to work, including a
30-page restore — keeps the view inside the device pool. What that needs is a continuation published
from the compacted view instead of from the pre-prefill address, which is the same ownership problem
this plan already tracks. Mid-prefill paging stays in the tree behind `NINFER_KV_PREFILL_PAGES` as
the experiment it is, and a cold prompt larger than the pool keeps its explicit 400.

### 4.2.12 Two turns: the index reset was the cross-request bleed

A second turn used to report `boundary 20864 tokens` for a 10,416-token conversation: the recall
index is a program-level object and kept counting from the previous request. It now resets when a
fresh sequence starts (`text_kv_valid == 0`) and keeps counting for a continuation.

With that fixed the same two-turn run reports `boundary 10368 tokens` — the right timeline — and then
refuses the compaction with `KV compacted-view source page is not stable`, i.e. a page the fork wants
is not pinnable or not covered. Two candidates, both worth checking next:

- the fold takes `min(mapped, written)` pages, so the bank may end on a page the view mapped but never
  wrote (`committed_columns == 0`), and the recent pinning can select it;
- the view is the writer for the pages it shares with the bank, and `can_pin_source` refuses a page
  with a live writer once the source has been deactivated.

Prefix reuse is allowed again in paging mode: a continuation is published at the end of a turn from
whatever address exists then — the compacted view — so paging and reuse no longer fight over pages.
Whether the catalog matches such a continuation is the following question: its frontier counts
timeline tokens while its address maps far fewer pages.

### 4.2.13 Three turns, three right answers, pages back from the host

A three-turn conversation (10,416 → 10,437 → 10,458 tokens) against a 256-page pool:

| Turn | Compaction | Paged out | Restored | Answer |
|---|---|---:|---:|---|
| 1 | 4,096 tokens | 99 | 0 | `OK` |
| 2 | 4,032 tokens | 102 | 1 | `YES` |
| 3 | 4,032 tokens | 103 | 2 | `NO` |

Every turn finishes with HTTP 200 and the expected answer, and from the second turn on the compaction
brings pages **back from the host tier** before it publishes the view. This is the first end-to-end
multi-turn loop that pages, restores and still answers correctly.

What made it work was one store rule: the view's last selected page only has to cover the columns it
holds. A bank that has not folded the live tail yet still owns that page, and requiring a full page
made every second compaction fail with `source page N is not stable`. The error message now names the
page and the four conditions, which is what isolated it.

Two limits remain, both visible in this run:

- `cache 0 (0.0%)` on every turn: the continuation published from the compacted view is not matched,
  so each turn re-prefills the whole transcript. The loop still exercises paging and restore, but a
  256K workspace needs the suffix-only prefill.
- The prompt is repeated filler and the question sits in the recent window, so a correct answer here
  proves the plumbing, not the retrieval quality. Needle and verbatim-quote checks are still owed.

### 4.2.14 Reuse matches once the catalogs stay on

`cache 0 (0.0%)` was a configuration effect, not a paging one: the paging profile zeroed the shared
prefix catalog, which is exactly what matches a closed turn. In the default profile the same repeated
request reports `cache 33 (82.5%, turn closure)`. Paging now keeps every catalog at its default and
only forces the context cache on.

With the catalog on, a second turn **does** reuse the compacted continuation, and the prefill reuses
its rows:

```
kv recall: staged out 20 in 17 pages, pool allocated=163 ...
kv recall: applied view 4032 tokens, rope delta 6405, next sample 10437
```

`17` pages came back from the host on reuse. It then fails: several pages report
`could not be staged out`, which is the host arena refusing a page a catalogued continuation still
owns. That is the next issue: a demotion has to either retire the catalog entry or share the page
instead of moving it.

A retained prefix now records both of its numbers — the tokens it stands for
(`execution_frontier`) and the rows it maps (`text_kv_valid`) — and a request that reuses a compacted
prefix starts its rotation at `token frontier - rows`. With an uncompacted prefix the two are equal
and the path is unchanged.

### 4.2.15 Multi-turn reuse: 15.4 s to 272 ms on the same conversation

A 256-page pool, a 4,096-token recall budget, and an ordinary chat transcript:

| Turn | Prompt | Cache | TTFT | Answer | Paged out / restored |
|---|---:|---:|---|---|---|
| 1 | 10,416 | 0 % | 15.4 s | `OK` | 99 / 0 |
| 2 | 10,437 | **99.7 %** | **381 ms** | `YES` | 118 / 17 |
| 3 | 10,458 | **99.7 %** | **272 ms** | `NO` | 118 / 16 |

Only ~30 tokens are prefilled per follow-up turn; the KV comes from the compacted continuation,
with sixteen or seventeen pages restored from the host tier on the way in. The device pool never
grows past 66 of its 256 pages while the host tier holds 0.5 GB.

The staging rule that unlocked it: a page a catalogued continuation shares may already have a current
host replica, and then only its device copy has to go. Refusing to *prepare* a host extent for such a
page was what made reuse fail with `could not be staged out`.

**Turn 4 fails**, and the reason is precise: the reused prefix ends on a *short live tail page*
(48 columns) that the selection still lists, so the fork demands 64 columns and the later coverage
commit is not monotonic. A view's frontier has to agree with the columns its last page actually
holds; that is the next fix.

### 4.2.16 Four turns, and a refusal that keeps serving

With the swap reordered so nothing mutates before the selection is representable, the same
conversation runs four turns:

| Turn | Cache | TTFT | Answer | Compaction |
|---|---:|---:|---|---|
| 1 | 0 % | 14.2 s | `OK` | applied |
| 2 | 99.7 % | 242 ms | `YES` | applied |
| 3 | 99.7 % | 240 ms | `NO` | applied |
| 4 | 99.7 % | 237 ms | `DONE` | **refused**, request kept serving |

Turn 4 is the one that used to 500: the reused prefix ends on a short page that a later turn's
appends pushed into the middle of the view, and a view cannot have idle rows there. The swap now
refuses before it deactivates or folds anything, so the request just runs uncompacted and answers.

Two rules came out of it:

- **Nothing mutates before the selection is validated.** Deactivating the source first turned a
  representable-selection refusal into a dead sequence.
- **A view is a run of full pages plus at most one short page at its end.** A short page in the middle
  has no frontier that describes it, so it is refused with the page and its columns.

The next fix is to stop producing that shape at all: a continuation whose view ends mid-page should
not have new tokens appended after it without completing that page.

### 4.2.17 Full pages only, and where the remaining second goes

The bank now folds **only full pages**; a short tail page stays in the view until it completes. That
removes the shape turn 4 kept producing (a short page pushed into the middle by a later append), and
four turns now compact every time instead of refusing:

| Turn | Cache | TTFT | Answer |
|---|---:|---:|---|
| 1 | 0 % | 17.7 s | `OK` |
| 2 | 99.7 % | 1.2 s | `YES` |
| 3 | 99.7 % | 1.5 s | `NO` |
| 4 | 99.7 % | 1.5 s | `DONE` |

Staging is batched now (one host extent, one transfer and one synchronisation per 64 pages instead of
one per page), which did not move TTFT: the remaining ~1 s sits in the request's **queue** time, not
in prefill. So it is work the engine does *between* requests — the continuation publication,
`release_unreferenced` over the host extents, or the checkpoint protection rebuild `release()`
performs — and that is the next performance item, not a correctness one.

Functional state: four consecutive turns, 115-117 pages paged out and 16-17 restored per compaction,
the device pool holding 66-68 of 256 pages, every answer correct.

### 4.2.18 A planted fact survives compaction

`tools/bench/run_kvmem_session.py` grows one transcript and asks for a marker planted in the first
turn. Against a 256-page pool with a 4,096-token recall budget:

```
marker KEMU-150631
turn 1: prompt   3200 cache      0 ttft 5.12s decode 65.8/s
turn 2: prompt   4790 cache   3203 ttft 2.45s decode 59.9/s
turn 3: prompt   6379 cache   4781 ttft 2.54s decode 57.8/s
turn 4: prompt   7968 cache   6370 ttft 2.62s decode 60.6/s answer 'KEMU-150631' ok
```

The fact sits in the part of the history every compaction drops from the window; the fourth turn
answers it exactly. This is the first correctness evidence that the tiered path *retrieves*, not just
that it runs.

Batched staging was reverted: publishing one multi-page host extent failed with
`logical KV Host replica is not publishable` when a page in the batch changed owner between prepare
and publish, and that is a crash, not a slowdown. Per-page staging is back until the batched form has
a stricter admission.

### 4.2.19 A 3 GiB pool over a 256K timeline: four turns pass, turn five needs headroom

`--max-context 262144 --kv-capacity 49152` gives a 3 GiB device pool (768 pages) under a 4,096-page
timeline, and a 16,384-token recall budget:

```
turn 1: prompt  16748 cache      0 ttft 30.05s decode 65.5/s
turn 2: prompt  25121 cache  16739 ttft 14.87s decode 58.4/s
turn 3: prompt  33473 cache  25112 ttft 19.28s decode 34.5/s
turn 4: prompt  41848 cache  33464 ttft 19.71s decode 33.3/s answer 'KEMU-150631' ok
```

The planted fact is answered with 25-33 K of history paged out, so capacity is real. Two limits show
up immediately:

- **Turn five is refused deadlocked** (`isolated-feasible request is blocked in an idle Engine`). At
  that point three views exist at once — the continuation being forked, the request's own address and
  the view a compaction publishes — and 768 pages cannot hold them. The pool has to be sized for the
  working set *plus* those transients, or the compaction has to release the old view before it
  materializes the new one.
- **TTFT is 15-20 s**, and it is the per-page staging: ~600 pages copied with one synchronisation
  each. The batched form crashed on a multi-page publish, so the next performance step is a batched
  transfer with a per-page publish, not a revert to per-page copies.

Capping a paged request at half the pool was tried and rejected: the engine then cancels requests
whose prompt exceeds the cap, which is worse than the deadlock because it fails silently.

### 4.2.20 Where the seconds are not

Three staging shapes were measured at a 3 GiB pool, all with the same conversation:

| Shape | TTFT (turn 2-3) | Outcome |
|---|---:|---|
| per page: prepare, copy, wait, publish | 12.2-12.6 s | four turns pass |
| per page copy, one wait for the whole run | 13.3 s then crash | `terminate called without an active exception` |
| 32-page extent: prepare, copy, wait, publish | 12.1-12.4 s | four turns pass, same TTFT |

So the per-page synchronisation is **not** where the time goes: batching the transfers left TTFT
unchanged, and a run that removes the per-page wait crashed in the reservation destructor. Roughly
600 pages at 12 s is 20 ms per page, which points at `drop_device_replica` and the
`release_unreferenced` sweep it can trigger, not at the copies.

Two further findings, both needed before the long sessions:

- **A batched publish cannot skip a stale replica.** `prepare` tolerates a page whose host replica is
  out of date, while `publish` refuses to attach over one, so a batch that contains such a page fails
  as a whole. Fresh pages only are batched now.
- **Growing a compacted view costs device pages.** `resize_entitlement` from 256 to 320 pages threw
  `std::bad_alloc` in a full pool, so a view that keeps 16 K tokens has no room to decode past its
  own size. The growth reservation has to be taken *during* the swap, while pages are still free,
  not afterwards.

### 4.2.21 Ten turns on a 3 GiB pool, and the reuse ceiling at 21 K

`--max-context 262144 --kv-capacity 49152`, recall budget 8,192:

```
turn 1: prompt   8418 cache      0 ttft 11.57s
turn 5: prompt  25174 cache  20972 ttft  6.27s
turn 6: prompt  29362 cache  20972 ttft 12.70s
turn 10: prompt 46115 cache  20972 ttft 38.52s  answer 'KEMU-150631' ok
```

Ten turns, the prompt growing from 8.4 K to 46.1 K, and the fact planted in turn one still answered.
The growth room taken at swap time removed the `bad_alloc`, and a 16 K working set reached nine turns
where the same configuration used to deadlock at the fifth.

Two things this exposes:

- **Prefix reuse stops at 20,972 tokens** and never advances again, in this run and in the 16,384-token
  one, so every later turn re-prefills the whole suffix (TTFT 12.7 s → 38.5 s). Whatever bounds the
  reusable frontier is a fixed number, not the pool: 20,992 tokens is 328 pages of a 768-page pool.
- The ten-turn run only completes at 8,192; at 16,384 the tenth turn deadlocks, so the working set has
  to stay well under the pool while the reuse ceiling is unresolved.

### 4.2.22 The 21 K ceiling was the catalog, not the pool

`--max-shared-prefixes 16` makes reuse advance again, on the same 3 GiB pool and the same 8,192-token
working set:

```
turn 5: prompt 25174 cache  20972 ttft 6.32s
turn 6: prompt 29362 cache  25165 ttft 6.42s
turn 8: prompt 37747 cache  33534 ttft 6.80s   answer KEMU-150631 ok
```

Compare with the default catalog, where every turn from the sixth on matched 20,972 and re-prefilled
its whole suffix (TTFT 18.2 s and climbing). So the fixed ceiling was the **four-entry shared prefix
catalog filling up**: the first four closed turns become entries, no later one can be admitted, and
every later turn matches the fourth. Reuse itself was never bounded by the pool.

A trace confirms the shape: `NINFER_KV_TRACE_PUBLISH` prints every continuation publication, and in
this configuration **none happen at all** — `prompt.identity.reusable` is false for these chat
requests, so all reuse comes from the shared prefix catalog, which is why its capacity is the ceiling.
Raising `--max-shared-prefixes` is therefore the knob an operator needs, and its default is too small
for a long session.

### 4.2.23 Needles at 33 %, 67 % and 100 % depth come back

`tools/bench/run_kvmem_needles.py` plants codes at several depths of one long prompt and asks for all
of them. With a 3 GiB pool and a 16,384-token working set:

```
prompt 41699 tokens, total 70.1 s
depth  33.3%  JJPZ-549786  ok
depth  66.7%  BIFS-410856  ok
depth 100.0%  FFEY-952433  ok
3/3 recalled
```

The middle of that prompt is paged out by the compaction, so this is the first evidence about
*retrieval quality* rather than plumbing: the mean-K index picks blocks that actually contain the
answers.

Two limits measured at the same time:

- **A cold prompt above ~40 K deadlocks a 49 K pool.** 41,699 tokens is served; 44,000 is refused with
  `isolated-feasible request is blocked in an idle Engine`, so the ceiling is about 80 % of the pool for
  the first request of a session.
- **A deadlocked request takes the engine down.** The 503 that follows
  (`inference engine is unavailable`) means later requests are refused too, so the failure is not
  recoverable without a restart. That is a defect, not a sizing choice: a refused admission has to
  leave the engine serving.

### 4.2.24 An oversized request no longer takes the Engine down

`isolated-feasible request is blocked in an idle Engine` used to be thrown from the admission loop.
Nothing is running that could release room, so that condition can never resolve by waiting, and
throwing from there left every later request refused with `503 inference engine is unavailable` —
one oversized prompt cost the whole server.

It is now a request-level refusal (`context_length_exceeded`, with the pool, the working set and the
prompt as the three knobs named in the message), and the Engine keeps serving. Measured on the same
3 GiB pool:

```
oversized:  prompt 45891 tokens, served, answer starts QYCV-282183
next normal: 2/2 needles recalled
```

The oversized prompt is even admitted once the previous request released its pages, so the practical
ceiling for a cold prompt on a 49 K pool is around 45 K, not the 40 K that used to fail outright.

### 4.2.25 Two sessions at once, on the same 3 GiB pool

`--max-concurrency 2` with two drivers running at the same time (3 turns each, 3 K tokens per turn):

| Session | Turn 1 | Turn 2 | Turn 3 | Answer |
|---|---|---|---|---|
| A | 6,357 tok, cache 0 | 9,508 tok, cache 6,360 | 12,695 tok, cache 9,511 | `SGRL-589830` ok |
| B | 6,344 tok, cache 0 | 9,504 tok, cache 6,347 | 12,661 tok, cache 9,507 | `YMUP-529326` ok |

Both sessions keep their own reuse chain (each matches its own previous turn, not the other's) and both
recall their planted marker, so the bank, the index and the shared prefix catalog are per-sequence as
intended. Decode rate during the overlap drops to ~2 tok/s for both, which is the shared batch, not a
correctness effect.

### 4.2.26 Every KV dtype pages the same way

Six turns of the same session against a 49,152-token pool, changing only `--kv-dtype`:

| dtype | `text_kv_bytes` | bytes/token | turn 6 answer | TTFT (turns 2-6) |
|---|---:|---:|---|---|
| bf16 | 3,221,225,472 | 64.0 KiB | ok | 6.2-6.8 s |
| int8 | 1,660,944,384 | 33.0 KiB | ok | 7.9-9.0 s |
| rk4v4 | 855,638,016 | 17.0 KiB | ok | 5.8-6.4 s |

All three page, restore and recall the planted marker, so nothing in the tier path is tied to a
representation: the page is opaque bytes and the host extent copies whatever the pool wrote. The
practical consequence for a 16 GB card is that `rk4v4` KV fits about 185 K tokens in a 3 GiB pool,
which is most of a 256 K workspace before the host tier is needed at all.

### 4.2.27 Throughput curve: what a turn actually costs

Six turns of the same session on the H20-3e, bf16 KV, 4,000 new tokens appended per turn, a 262,144
timeline and a shared prefix catalog of eight:

| Device pool | Working set | Turn 1 TTFT | Turns 2-6 TTFT | Decode | Result |
|---|---:|---:|---|---:|---|
| 3 GiB (49,152) | 8,192 | 16.7 s | 7.2 → 10.7 s | 35-66 tok/s | 6/6 turns, marker ok |
| 3 GiB (49,152) | 16,384 | 12.1 s | **6.2 → 6.8 s** | 41-68 tok/s | 6/6 turns, marker ok |
| 3 GiB (49,152) | 32,768 | 15.3 s | 7.1 → 8.8 s | 42-68 tok/s | 6/6 turns, marker ok |
| 6 GiB (98,304) | 16,384 | 15.0 s | 7.1 → 10.4 s | 24-66 tok/s | 6/6 turns, marker ok |

Two conclusions an operator can act on:

- **A follow-up turn costs its suffix, not the pool.** About 6 s for 4,000 new tokens is 600-700 tok/s
  of prefill, which is the model's own rate; the compaction adds a few hundred milliseconds. Doubling
  the pool from 3 GiB to 6 GiB does not make a turn faster — it only changes the cold-prompt ceiling
  and the reuse headroom.
- **The working set is not a speed knob either**, within what the pool can hold: 8 K, 16 K and 32 K all
  land in the same 6-11 s band. It is a quality knob: how much of the history stays exact.

### 4.2.28 Long sessions: the state slots are the second reuse ceiling

Twenty-five turns against the same 3 GiB pool, working set 16,384:

| Configuration | Reuse at turn 10 | Where it stops |
|---|---|---|
| catalog 32, default state slots | 33,534 (turn 8's prefix) | reuse freezes at turn 8 |
| catalog 32, `--host-state-slots 32` | **41,908** (the previous turn) | prompt 50,193 exceeds the pool |

So the number of reusable prefixes is bounded by the **host state slots** as much as by the shared
prefix catalog: with the default eight, reuse stopped advancing at the eighth turn even though the
catalog had thirty-two places.

Both runs then stop at turn 11, and the message names the real ceiling:

```
HTTP 400 context_length_exceeded: request needs more device KV than the pool can give at this moment
```

A 50,193-token prompt is 785 pages against a 768-page pool, so the *prompt* is refused even though the
turn only prefills its 4 K suffix. Two things have to change for a session to keep growing:

- a paged request's entitlement should be the working set plus its suffix, not the whole prompt;
- when the head is blocked and nothing is running, the Engine should evict an idle catalogued prefix
  instead of refusing, because those pages are exactly what it is waiting for.

### 4.2.29 Where the prompt-sized reservation is decided

The two changes a growing session needs have exact addresses, which is what makes them tractable:

- **The reservation is built before the reuse choice.** `request_plan.cpp:262` sizes
  `text_kv_page_entitlement` from `reserved_context_tokens` (the whole prompt plus output), and
  `request_plan.cpp:291` copies it into `PhysicalDeviceResources::main_kv_pages`, which is what the
  admission feasibility compares against the pool. The reuse selection that would make the prompt
  cheap runs later (`request_plan.cpp:495-530`), so admission always assumes the whole prompt must fit
  on the device.
- **Nothing evicts an idle catalogued prefix.** The blocked path in `engine_core.h` asks
  `scheduler_.protect_blocked_head`, and when no request is active it now refuses. The pages it is
  waiting for are exactly the ones held by the previous turn's catalogued prefix, which
  `release_continuation` could return — so an idle-prefix eviction and one retry would let the session
  continue.

Either alone is not enough, and that is why turn eleven still refuses at a 50,193-token prompt on a
49,152-token pool: sizing alone would admit the request but leave no room for the prefix it wants to
reuse, and eviction alone would drop the prefix and force a cold prefill of 50 K tokens, which does
not fit either.

### 4.2.30 Why half the pool is not enough: catalogued prefixes keep their device view

Sizing a paged request's reservation at half the pool gets turn eleven past admission and then fails
inside the prefill:

```
HTTP 500 retained prefix exceeds its active KV entitlement
```

With a 384-page reservation and a 50 K-token prompt, the retained prefix the request forked from needs
more than 384 pages, so the reuse is what overruns — not the new suffix. The prefix a shared prefix
entry catalogues therefore still **maps its whole transcript** (about 720 pages for 46 K tokens), even
though most of those pages are host-resident and only ~17 are restored per turn.

That is the structural gap for sessions longer than the pool, and it has one proper fix: **compact the
address before it is catalogued**, so an entry's device footprint is the working set rather than the
transcript. Publishing the continuation from the compacted view is the same idea and already works for
the turn itself; the shared prefix path does not do it yet.

Reserving half the pool was reverted: it moved the failure from admission to the prefill without making
a long session possible, and a reservation that disagrees with what reuse needs is worse than an
explicit refusal.

### 4.2.31 Continuations are published — but not by a turn that compacted

`NINFER_KV_TRACE_PUBLISH` now prints the plan's decision as well as the publication:

```
plan allow_reuse=1 reusable=1 cache=1 publish=1 prompt=8418
publish continuation frontier=8421 rows=8421 mapped=132
plan ... prompt=12586
publish continuation frontier=12589 rows=12589 mapped=197
plan ... prompt=16784          <- no publication follows
```

So the earlier conclusion ("no continuation is ever published") was wrong in an instructive way:

- a turn that does **not** compact publishes a continuation whose address maps its whole transcript
  (`rows == frontier`);
- a turn that **does** compact publishes nothing, and the reuse that follows comes from the shared
  prefix catalog, whose entry keeps the full-length view that section 4.2.30 measured.

That is the concrete gap for sessions longer than the pool: the compacted turn has no continuation to
publish, so the only reusable object is a full-length prefix. The next step is to see why `finish()`
skips publication for that turn — the likely candidates are the fork/borrow invariant at the top of
`finish()` and the checkpoint requirement it sets on the address.

### 4.2.32 The publication blocker is the checkpoint requirement

Tracing every early return in `finish()` names the skip exactly:

```
kv recall: no publication, KV checkpoint requirement exceeds committed frontier
```

`set_checkpoint_requirement(address, execution_frontier)` compares a **timeline** frontier against the
address's **row** frontier, which a compacted view necessarily violates (16,787 tokens over 16,384
rows). Capping the requirement at the address's committed frontier is enough to make the compacted turn
publish — and the publication itself is right:

```
publish continuation frontier=16787 rows=16387 mapped=257
```

The next request then fails one check further on, `checkpoint KV requirement exceeds address
membership`, so the requirement has to be handled consistently in the two places that read it rather
than capped at one. Both edits are reverted; the measurement stands and the next attempt starts from
`finish()` and the membership check together.

Note the off-by-three in that line: `rows=16387` against a 16,384-token budget means the view's row
count is not exactly the compacted frontier, which is worth reconciling before the requirement is
trusted.

### 4.2.33 Publishing a compacted continuation is a four-site contract

Clamping the requirement at each place that compares a token frontier against mapped pages moved the
failure one level deeper every time, which is the shape of a units contract rather than a bug:

| After clamping | Failure |
|---|---|
| `finish()` requirement | publishes correctly: `frontier=16787 rows=16387 mapped=257` |
| `context.cpp:device_kv_prefix_pages` | `checkpoint KV requirement exceeds address membership` |
| `request_plan.cpp` missing-restore inventory and tail-page check | `Text KV restore inventory is inconsistent` |

So a compacted continuation needs the two numbers **carried**, not derived: the restore inventory has
to know both the token frontier (for matching) and the row frontier (for what to restore), and all four
sites have to agree. Clamping is wrong because it silently turns "the prefix is compacted" into "the
prefix is shorter than advertised".

All four edits are reverted. The next attempt should introduce the pair explicitly — the same
`execution_frontier` plus `text_kv_valid` pair the sequence already carries — into the checkpoint
summary and the restore inventory, instead of capping a single number at four places.

### 4.2.34 Carrying the row frontier in the checkpoint requirement

`TargetKVRequirement` already has the pair: `main_frontier` and `main_pages`. The projection derived
both from the **token** frontier, which a compacted view breaks. It now carries the address's own
committed frontier:

```cpp
const std::uint32_t required_main_frontier =
    checkpoint.frontier == sequence.execution_frontier && sequence.kv
        ? std::min(checkpoint.frontier, text_kv_addresses->committed_frontier(sequence.kv->text))
        : checkpoint.frontier;
```

with `ref.frontier` left as the token frontier that a prefix is matched by. That is the dual-number
contract applied where it belongs, and it removes three failures at once: the checkpoint requirement,
the prefix-page count and the restore inventory all read `required_kv`, so none of them recomputes from
tokens any more.

Measured: ten turns tracking their predecessor every turn
(`8,421 → 12,589 → … → 41,908`) with no crash, and turn eleven then stops on the reservation instead —
`context_length_exceeded`, which is at least the honest answer.

**Still open:** the aligned reservation (half the pool for a paged request) now gets past admission and
fails with `retained prefix exceeds its active KV entitlement`, because the *shared prefix* entry the
Engine picks over the equivalent continuation still maps its whole transcript. Reuse has to prefer the
compacted continuation, or shared prefixes have to be published compacted too. The reservation change is
reverted until one of those holds, because a clean refusal beats a 500.

### 4.2.35 What the row-frontier fix changed for an operator

Re-running the acceptance checks on the build from 4.2.34:

- eight turns, prompts 8,418 → 37,747, every turn matching its predecessor, marker `KEMU-150631`
  answered correctly, TTFT 8.7-11.5 s;
- a **cold** 36 K needle prompt on that same server is then refused with `context_length_exceeded`,
  where on a fresh server the same kind of prompt was served (4.2.23).

The difference is capacity, not correctness: compacted continuations are now actually catalogued, so
each closed turn keeps its view resident and a later cold prompt has less room. That is the trade the
catalog size makes, and it is why the playbook tells the operator to size
`--max-shared-prefixes` and `--host-state-slots` for the number of turns they intend to keep rather
than leaving them at the default.

### 4.2.36 The arithmetic that blocks a session longer than the pool

Two experiments pin the wall down to a single inequality.

**Reuse no longer needs shared prefixes.** With `--max-shared-prefixes 0` and continuations published
from the compacted view, six turns still track each other (`8,421 → 25,165`), so the full-length shared
prefix is no longer required for reuse at all.

**A working-set-sized reservation cannot prefill a long turn.** Reserving half the pool (384 pages)
gets turns one to nine through, then:

```
turn 9:  prompt 41917 cache 37720
turn 10: prompt 46097 cache 37720      <- turn 9's continuation is not reused
turn 11: HTTP 500 retained prefix exceeds its active KV entitlement
```

With a 16,384-token working set (256 pages) and an 8,377-token suffix (131 pages), the address has to
map **387 pages**, three more than the 384-page reservation. So:

- a reservation sized for the working set is too small whenever a turn's suffix has to be prefilled
  without a reuse hit (256 + 131 > 384);
- a pool-sized reservation blocks admission because the continuation's pages count against it
  separately (256 + 768 > 768), even though a prefix fork shares those pages rather than copying them.

Whichever way it is sized, one of the two arithmetic checks fails, which is why both edits are reverted
again. The next attempt has to make the admission account for the **sharing** a prefix fork implies,
instead of counting the continuation and the request as two full allocations.

### 4.2.37 A catalogued view keeps a device reservation

The pool trace explains the wall better than any single error message. With an 8,192-token working set
(eight pages of 64 tokens = 128 pages) the reservation climbs by about 65 pages per turn:

```
staged out 329 ... pool allocated=125 reserved=267 capacity=768
staged out 472 ... pool allocated=118 reserved=397 capacity=768
staged out 682 ... pool allocated=108 reserved=593 capacity=768
```

Each catalogued continuation keeps its own device **reservation** (the view plus its growth window,
~192 pages each), so with `private_continuations = 2` plus the current turn the Engine is holding
three reservations — about 576 of 768 pages — while almost none of those pages are device resident
(`allocated` stays near 120).

Two consequences, both worth acting on:

- the sizing rule an operator needs is `--kv-capacity ≥ (catalogued views + 1) × working set`;
  with the default catalogs that is four to five working sets, not one;
- setting `--max-private-continuations 1` to save reservation costs reuse instead: reuse stopped
  advancing at turn 8 because the single slot is taken by the turn in flight.

The proper fix is that a catalogued view should reserve almost nothing — its pages are host-resident
and materialize on reuse — which is the next change to make rather than another sizing experiment.

### 4.2.38 The reservation grows by one window per turn, and it is not the growth release

Two attempts to stop the per-turn reservation growth both left the numbers identical
(`267 → 332 → 397 → 462 → 528 → 593`), which is useful evidence rather than a dead end:

- moving `release_sequence_growth_entitlement` ahead of the failure paths in `finish()` changed nothing,
  and a trace inside it printed nothing, so the growth the counter shows is not that window;
- removing the `max(...)` when the fork takes its entitlement changed nothing either.

So about 65 pages per turn are reserved by something that survives the turn — most plausibly the
catalogued continuation's own reservation, since `allocated` stays near 120 while `reserved` climbs.
Finding the owner needs a trace on the pool's `reserve` call sites with the address identity, which is
the first task of the next round.

Everything else is green: eight to ten turns pass with every turn matching its predecessor and the
marker answered, and the only failure above 46 K tokens is the refusal, which is the honest answer
while a turn's reservation is sized by its prompt.

### 4.2.39 The pool trace: reservations climb by one working set a turn

`NINFER_KV_TRACE_POOL` prints every `resize_reservation` with the pool total:

```
total reserved  64 of 768
total reserved 135 of 768
total reserved 201 of 768
```

The pool's accounting itself is correct — `DeviceKVPageReservation::~` calls `release_reservation`, and
`release(address)` destroys the reservation, so every released address does give its pages back. What
the trace shows is that the total only ever climbs: one working set per turn survives the turn, while
`allocated` stays near 120 pages. So the owner is an **address that outlives its request**, and the
candidates are exactly the two catalogued continuations plus the per-sequence recall bank.

The next measurement is a trace on `release(KVAddressSpaceHandle)` with the address's page count, which
will show whether the evicted continuation is released at all; if it is, the survivor is the bank and
its reservation has to be released with the sequence instead.

### 4.2.40 The pool does release; three live addresses are simply the whole pool

Adding the release trace settles the question from 4.2.39:

```
release address 1 with 263 pages
release address 5 with 129 pages
release address 1 with 329 pages
```

Releases happen, the reservation falls back to 2 pages between turns, and the "593 reserved" that looked
like a leak is three live addresses at once: two catalogued continuations (129 pages each) plus the turn
in flight (329) — about 587 of 768. Nothing leaks; the pool is simply sized for one working set while
the Engine keeps three.

That also explains the persistent `retained prefix exceeds its active KV entitlement` once a
working-set-sized reservation is tried: with three live views the retained prefix is the *previous
turn's* view and the reservation no longer covers it. The reservation edit is reverted again.

The actionable rule is the one the playbook carries: a paged server needs
`--kv-capacity ≥ (catalogued views + 1) × working set`, i.e. three to five working sets, or a smaller
catalog and the reuse depth that comes with it.

### 4.2.41 176 K tokens on a 3.1 GiB pool

The largest run measured: `--max-context 262144 --kv-capacity 180000 --kv-dtype rk4v4`, a 16,384-token
working set, catalog eight, host state slots sixteen.

```
engine state_pools text_kv_bytes=3133997056 ... kv_capacity_tokens=180032
turn 1:  prompt   8418 cache      0 ttft 12.0s
turn 20: prompt  87,...  cache  83,... ttft 9.5s
turn 41: prompt 176009 cache 171833 ttft 9.71s
turn 42: HTTP 400 context_length_exceeded   (prompt 180193 vs pool 180032)
```

Forty-one turns, the prompt growing to **176,009 tokens**, every turn matching its predecessor
(97.6 % reuse) and prefill staying around 9.5 s because only the ~4 K suffix is ever prefilled. Every
compaction kept 16,384 tokens raw and paged the rest to the host tier, so at the end roughly 160 K
tokens of KV lived in host memory while the device pool mapped three 16 K views.

The ceiling is now purely the pool: the forty-second turn's prompt exceeds the pool by 161 tokens and is
refused. With `rk4v4` (17 KiB/token) a 256 K timeline needs a 4.55 GiB pool, which fits a 16 GB card
next to ~11 GB of weights — so "256 K" is a sizing question at that dtype, not a structural one.

### 4.2.42 A full 256 K session on a 4.56 GiB pool

`--max-context 262144 --kv-capacity 262144 --kv-dtype rk4v4`, a 16,384-token working set, catalog
eight, host state slots sixteen:

```
engine state_pools text_kv_bytes=4563402752 ... kv_capacity_tokens=262144, 4,096 pages
turn 1:  prompt   8418 cache      0 ttft 12.0s
turn 30: prompt 129894 cache 125677 ttft 8.97s
turn 45: prompt 192777 cache 188587 ttft 11.82s
turn 61: prompt 259861 cache 255670 ttft 13.10s
turn 62: HTTP 400 prepared prompt exceeds Engine max_context 262144
```

Sixty-one turns, the prompt growing to **259,861 tokens** — a full 256 K workspace — in a 4.56 GiB
device pool, with 98.4 % reuse on every turn and a follow-up turn costing about 11 s because only the
4 K suffix is prefilled. Roughly 240 K tokens of KV live in host memory while the device maps three
16 K views. The sixty-second turn is refused by the configured context, which is the intended limit.

One fix was needed to get there: the recall index held `capacity / block_tokens` = 2,048 blocks of 128
tokens, and a turn that is captured in more than one chunk advances the cursor once per chunk, so the
running block count passed the capacity at 200 K tokens (`2055 blocks do not fit a capacity of 2048`).
The capacity now carries two blocks per timeline block. The over-count itself is worth reconciling, but
it does not affect the answers measured here.

### 4.2.43 A fact from turn one is answered at every turn up to 248 K

Asking for the planted marker on **every** turn, with the same 4.56 GiB pool, rk4v4 KV and a
16,384-token working set:

```
turn 45: prompt 197*.* cache ...  answer 'KEMU-150631' ok
turn 52: prompt 223390 cache 219181 ttft 12.69s answer 'KEMU-150631' ok
turn 58: prompt 248699 cache 244448 ttft 13.71s answer 'KEMU-150631' ok
all marker answers were correct
```

Fifty-eight consecutive correct answers, the last at **248,699 tokens** of context, with a working set
that never holds more than 16 K of them raw. Every answer came from the tiered path: the fact sits at
the very start of the transcript, is paged out at the first compaction, and is brought back by the
mean-K selection on every turn.

This is the retrieval claim the plan needed: not just that a 256 K timeline runs, but that a fact from
its beginning survives 58 compactions and restores.

### 4.2.44 A second model: Ternary-Bonsai-2.5-27B

The tiered path is model-agnostic, which is worth one measurement. Converting
`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` with the repository recipe takes 934.7 s and produces a 714-object
artifact; served with `--max-context 262144 --kv-capacity 180000 --kv-dtype rk4v4` (3.13 GiB pool) and
a 16,384-token working set:

```
turn 1: prompt   8418 cache      0 ttft 6.03s decode 122.2/s
turn 6: prompt  29380 cache  25165 ttft 3.19s decode 115.0/s answer 'KEMU-150631' ok
```

Six turns, 84-97 % reuse, the marker answered, and 115 tok/s decode — the ternary model is roughly
twice as fast as the GSQ one on this box. Nothing in the tier path needed a model-specific change: it
works on pages of opaque bytes, and the only model knowledge it uses is the attention layer count for
the mean-K capture.

The remaining models in the plan (a `qwen3.8-int8` artifact and `bonsai` 2.0) have no local `.ninfer`
build; their recipes are present, so measuring them is a conversion run, not a code change.

### 4.2.45 Bonsai-2.5 at a full 256 K, answering on every turn

The second model, same 4.56 GiB pool (`--kv-capacity 262144 --kv-dtype rk4v4`), working set 16,384,
marker asked on every turn:

```
turn 30: prompt 129*.* cache ...  answer 'KEMU-150631' ok
turn 56: prompt 240249 cache 236037 ttft  9.93s decode 50.6/s answer ok
turn 60: prompt 257101 cache 252908 ttft 11.09s decode 46.8s answer ok
all marker answers were correct
```

Sixty turns to a **257,101-token prompt**, every turn answering the fact planted in turn one, ~10-11 s
and ~47 tok/s per turn. The artifact is 5.54 GiB of weights, so **weights plus the 4.56 GiB pool is
about 10.1 GiB** — a 16 GB card has room for this configuration to run a full 256 K workspace with the
tiered KV.

That is the concrete answer for a 5060 Ti: `Ternary-Bonsai-2.5-27B-PTQ1` at `rk4v4` KV,
`--kv-capacity 262144`, is the configuration to try first, and Qwen3.8 GSQ fits the same pool with
~13 GiB of weights if the larger model is worth the last few gigabytes.

### 4.2.46 A third model: Ternary-Bonsai-2-27B

Converted with the same recipe (669.7 s, 714 objects, 5.94 GB artifact) and served with the 3.13 GiB
rk4v4 pool:

```
turn 1: prompt   8418 cache      0 ttft 8.74s decode 123.1/s
turn 6: prompt  29380 cache  25165 ttft 5.41s decode 109.9/s answer 'KEMU-150631' ok
```

Six turns, 84-97 % reuse, marker answered, ~110 tok/s decode. Three architectures now page the same
way: Qwen3.8-27B GSQ-RCO, Bonsai-2.5 PTQ1 and Bonsai-2 PTQ1.

The last model in the plan, a `qwen3.8-int8` weight build, has no local checkpoint: only GSQ GGUF
sources are on this box, so measuring it needs a download plus a conversion, not a code change.

### 4.2.47 int8 KV carries a full 256 K as well

`--kv-capacity 262144 --kv-dtype int8` on the Qwen3.8 GSQ artifact — an 8.25 GiB pool, working set
16,384, marker asked every turn:

```
engine state_pools text_kv_bytes=8,690,... (about 8.1 GiB)
turn 55: prompt 236028 cache 231821 ttft 13.76s decode 30.8/s answer ok
turn 60: prompt 257101 cache 252908 ttft 13.97s decode 33.4/s answer ok
all marker answers were correct
```

Sixty turns to 257,101 tokens with every answer correct. Together with 4.2.44 and 4.2.45 the tier path
now has three full-256 K runs at two dtypes and two models, so the capacity claim does not depend on a
particular representation or architecture.

On the model list in the plan: `qwen3.8-int8` is covered here as *int8 KV on the Qwen3.8 artifact*.
An int8 **weight** build is not on this machine — only GSQ GGUF sources are — so measuring one needs a
download and a conversion, not a code change.

### 4.2.48 Known limits at this point

Everything in section 0 is measured; these are the edges a user can still hit, each with its cause:

- **A request's own pages must fit the pool.** A cold prompt above ~90 % of the pool is refused, and a
  session stops growing once its prompt reaches the pool. Sizing is in the playbook.
- **Each kept turn reserves its view** (`~working set + growth`), so the pool has to hold
  `(catalogued views + 1) × working set`. That is why the recommended pool is four to five working sets.
- **No mid-prefill compaction.** A prompt larger than the pool must arrive in a session that grows into
  it; the experiment exists (`NINFER_KV_PREFILL_PAGES`) but changes the answer once a page is dropped,
  and it is off by default.
- **The recall index over-counts** blocks when a turn is captured in several chunks; the capacity now
  carries two blocks per timeline block to absorb it. The index's block numbering should be reconciled
  with the timeline before it is trusted above 256 K.
- **Diagnostics are environment variables**, not options: `NINFER_KV_TRACE_K`, `NINFER_KV_TRACE_POOL`,
  `NINFER_KV_TRACE_PUBLISH`, `NINFER_KV_TRACE_TIME`, `NINFER_KV_SWAP_NOOP`, `NINFER_KV_PREFILL_PAGES`.

### 4.3 Index lifetime

Block ids follow bank order, so folding does not invalidate the index. It is rebuilt when the
block-to-page mapping changes: after a compaction, on a session switch, and on prefix-reuse or
checkpoint restore. The cursor carries a `bank_generation` and resets on mismatch.

What the current code does instead is reset the cursor and start counting from the new view, so
after one compaction a block id no longer names a timeline span. Two consequences the wiring has
to settle before a second compaction means anything:

1. Block ids and `orig_pos_start` are timeline quantities: `block_tokens * id` in the bank, not in
   the view. `report_recall_boundary` currently derives its history from `text_kv_valid`, which is
   the view's length, so it shrinks with every compaction.
2. The cursor only sees keys while prefill streams them. A bank block that was already folded has
   no cursor column, so the index has to be rebuilt from the stored K of the bank pages (a block
   mean over page contents) rather than by replaying prefill.

Decision: rebuild from stored K. The op already exists in spirit (`kv_block_pool` accumulates a
mean while keys stream); the rebuild reads a page range instead, and the same kernel can serve
both by taking a strided page list.

### 4.4 Concurrency

Each lane owns a bank and a view, so the address capacity grows from one to two addresses per
lane. Host KV is a shared budget: lanes compete, so eviction is per lane by last use, and a
`Paged` block of one lane never displaces the resident view of another.

## 5. Stages

| Stage | Deliverable |
|---|---|
| P1 | Pool/timeline decoupling: `--kv-capacity` below `--max-context`, planner floor from the policy, admission refusal with page counts |
| P2 | Bank: dropped pages demote to host instead of being released |
| P3 | Recall: stage-in and stage-out through the materialization transaction |
| P4 | Lifetime: index rebuild, session switch, prefix reuse, 2 addresses per lane |
| P5 | Acceptance: three-turn recall, 256K session under a 3 GB device budget, budget/throughput curves |

## 6. Acceptance

Measured on RTX 5060 Ti when hardware is available; correctness and throughput curves on the
H20-3e (96 GB, sm_90) with the device budget forced down to 3 GB.

1. **Recall works twice**: after a compaction, a block that was only in the host tier is answered
   correctly at the next turn; the same block dropped again is answered incorrectly (negative
   control).
2. **Capacity**: a 256K multi-turn session runs with a 3 GB device budget and peak device use
   below the budget.
3. **Quality**: needle at 5/35/65/95 % depth and a verbatim quote per 32K, against a full-context
   reference on the same history.
4. **No regression**: with paging disabled the short-context suite stays bit-identical, prefill
   stays within 3 %, and decode within 5 %.
