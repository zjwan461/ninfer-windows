# GSQ-RCO GGUF support: open issues

The GGUF block support (branch `feat/gsq-rco`, merged for 0.8.0) adds `QuantLayout::GgufBlocks` and the `qwen3_8_27b_gguf` recipe, so a
[GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) converts without
repacking: every quantized tensor keeps its stored ggml blocks, the engine multiplies them in place,
and the vision tower comes from the release's `mmproj`. The items below are what is **not**
finished, ordered by impact. Format, kernel and conversion references are in
[GGUF block formats](gguf-blocks.md).

## Status

Shipped on the branch and verified on an RTX 5060 Ti 16 GB (36-SM `sm_120a` build):

| Area | State |
|---|---|
| Formats and kernels | ten ggml block formats plus `Q6_K` for the draft head; llama.cpp's MMQ stack vendored under `third_party/ggml-quants`, qualified against a numpy oracle at 1-64 columns (relative error ~6e-3, the q8_1 activation's own error) |
| Conversion | `qwen3_8_27b_gguf` with `text`, `vision` and `mtp`: 867 objects for the trunk, 879 with the draft head, 1214 with the tower, ~190 s on CPU |
| Artifacts | `zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer` on Hugging Face - one full-featured file per quantization (text, vision tower, MTP head and indexed proposal head): IQ3_S 12.73 GiB, IQ3_XXS 11.24 GiB, IQ2_S 10.86 GiB, with model card and conversion reports |
| Generation | correct answers (Paris, 391, Au), Chinese prompts, and the vision path checked on `examples/cli/media/natural_scene.png` |
| Serving | two concurrent lanes verified; `--max-concurrency 2` with `--spec mtp` starts at 49 152 tokens on the 16 GB card |
| Speed | prefill 545 tok/s; decode 31.8 tok/s, 51.4 tok/s with `--spec mtp --draft-tokens 2` |
| Launcher | three catalog entries, a preset per card, `start-gsqrco-rtx{4080s,4090,5060ti}.bat`, and the script-versus-preset tests |

`--ngram chain` (host n-gram drafts after the MTP proposal, `--spec mtp` required) measured on the
IQ3_S artifact on the sm_90 verification machine, two runs each: a verbatim-copy task went 148.8 ->
178.2 tok/s (+20 %; 28 ngram tokens accepted, acceptance length 2.76 -> 3.54 tokens per round),
while ordinary prose moved by less than the run-to-run noise and accepted no ngram token at all. It
costs no weights, so it is worth trying per workload rather than enabling globally.

`IQ3_XXS` and `IQ2_S` convert through the same recipe: their source GGUFs also use `IQ1_S` (now a
registered block format with a dense integer tensor-core kernel) and lone `IQ1_M` matrices (imported
as they stand; only an MLP gate/up pair is still requantized to share a fused parent).

Not verified: the 4080s and 4090 launcher presets are derived from VRAM, not measured on those
cards (see item 7). Item 5, the indexed proposal head, needs no code and buys nothing on this
artifact - it is recorded so nobody spends a day rediscovering that.

## 1. `--spec mtp` does not emit the same tokens as plain decode

**What** With the draft head enabled the emitted token sequence can differ from the same prompt run
without it. The difference is deterministic — three identical runs agree token for token — and it
appears late rather than immediately: on a 48-token greedy answer it showed up at token 32, where a
verification batch selected one token that single-token decode did not.

**Impact** A run that must reproduce plain decode exactly (golden output, benchmark comparison) has
to leave `--spec mtp` off. Quality per token is unaffected, and speculative decode is self-consistent:
one sequence alone, the same sequence on a two-lane engine, and two sequences sharing a round all
produce the same tokens. `tests/models/qwen3_5/test_engine_verify_batch_real.cpp` asserts that for
plain decode and, under `NINFER_TEST_DRAFT`, for the MTP draft widths as well.

**Evidence it is the engine, not these weights** The official Bonsai artifact — a fused-parent model
built by this engine — diverges the same way on 2 of 5 prompts at 41 % and 67 % acceptance, and
llama.cpp's `--spec-type draft-mtp` behaves likewise. Zeroing this artifact's draft `fc` to force
0 % acceptance does not remove the divergence, so the draft weights are not the cause: verification
batches compute slightly different logits than single-token decode.

**Fix** Make the verify batch's target logits match decode numerics (aligned reduction order in the
attention/GDN kernels, or verify with the decode-width kernels one step at a time), then assert
token-for-token equality in a test.

**Also** `--lm-head-draft` is unavailable on a converted GGUF artifact - see item 5.

## 2. Long context: about two points of perplexity behind llama.cpp at 1-16 k

**What** The full 262144-token context runs: `--max-context 262144 --kv-capacity 262144 --kv-dtype
rk8v4` pins 6.7 GiB of text KV, an 8004-token prompt prefills at ~2.05 k tok/s and returns a
passphrase placed at the top exactly, and two 78 062-token requests sent together on a
`--max-concurrency 2` server each returned their own passphrase (`7391-KAPPA`, `8264-SIGMA`) on
their own lane after ~41 s of prefill apiece. On a 32 GB RTX 4080 SUPER the documentation corpus
scored 4.2498 at 8 k, 3.8323 at 32 k and 5.1591 at 64 k over 116-179 k tokens, at 1.5-2.0 k tok/s.

The drift comparison against llama.cpp `b11104` on the RTX 5060 Ti 16 GB: same GGUF, corpora
normalized to LF, spans matched window for window, and the token stream checked to be identical
(llama's tokenizer and the artifact's both give 64 445 tokens for the documentation corpus, id for
id). Two corpora, one of them the same documents with inline code, flags, paths and numbers stripped:

| context | docs, NInfer | docs, llama.cpp | prose, NInfer | prose, llama.cpp |
|---|---:|---:|---:|---:|
| 512 | 18.39 | 14.28 | - | - |
| 1 k | 14.65 | 12.40 | - | - |
| 2 k | 12.15 | 9.89 | - | - |
| 4 k | 10.28 | 8.72 | 20.11 | 18.42 |
| 8 k | 8.85 | 7.28 | - | - |
| 16 k | 8.16 | 6.09 | 16.09 | 14.83 |
| 32 k | 7.69 | out of memory | - | - |

The gap is 1.3 to 2.3 points from 1 k to 16 k and larger at 512, and it survives on prose alone, so
it is not the code-like tokens. Three controls rule out the obvious explanations: KV precision
changes the result by 0.08 (16 k: bf16 10.249, fp8 10.324, nvfp4 10.441), the token streams are
identical, and the window sets are matched. On the small 1 168-token natural-English corpus the gap
is only +0.23, so it grows with the number of tokens the engine has processed rather than with a
single pathological region.

**Impact** On this card llama.cpp cannot evaluate 64 k at all - 11 GiB of weights plus 64 k of KV
exceeds 16 GB - so NInfer is the only engine that reaches that depth here. Quality past 64 k is
still unmeasured, and prefills run one at a time, so a long prompt needs `--pending-timeout-ms`
above the expected prefill time before a queued request is admitted (the default is 30 s and a 78 k
prefill takes ~41 s).

**Next step** Diff per-token NLL against llama.cpp on one 4 k window. Neither tool dumps logits
today, so this needs a small change to the perplexity harness first; the per-token profile will say
whether the loss accumulates uniformly (activation precision, most likely bf16 against llama.cpp's
f32 in the residual stream) or jumps at particular positions (state or attention).

**Harness note** An earlier run of this comparison used corpora written with CRLF line endings. The
GGUF tokenizer keeps the carriage returns while the artifact's tokenizer folds them into the
newline, so the two engines scored different token streams and the numbers were not comparable.
Write corpora with LF and check that both tokenizers agree before trusting a drift number.

## 3. The MoE architecture path is unexercised

**What** `weight_input.cpp` gained a GGUF branch for the shared expert of
`Qwen3_5MoeForCausalLM`, but no MoE GGUF has been converted or run.

**Impact** A MoE GSQ-RCO release (e.g. a 35B-A3B quant) may need kernel shapes the trunk never
exercised. The dense path is the verified one.

**Next step** Convert a small MoE GGUF and run the recipe end to end; the mixed-format parts mapping
for the shared expert is the only new code.

## 4. Three tensors are requantized, so the artifact is not byte-identical everywhere

**What** The conversion keeps every block-quantized tensor byte for byte except the token table
(`q6_g64_fp16`), the GDN output projection (`q5_g64_fp16`, because its input columns are reordered)
and the single `IQ1_M` gate, which is folded into its `up` partner as `q4_g64_fp16`.
`gguf_iq1_m` is registered but no single-matrix kernel exists for `[17408, 5120]`.

**Impact** The artifact is ~0.2 GiB larger than the GGUF and those three tensors no longer carry the
source's exact values. Raising the embedding to `q8` changed perplexity by 0.02, so the loss is not
measurable at this scale.

**Next step** Add a dense `IQ1_M` MMQ shape for `K = 5120`, after which the gate can stay in place and
the pair no longer needs folding.

## 5. Proposal head: shipped, and it does not pay at this size

**What** Every published artifact carries the indexed proposal head, so `--lm-head-draft` runs. The
recipe assigns the `proposal/` component, `proposal/head` is a `q4_g64_fp16` shortlist of 131 072
vocabulary rows and `proposal/token_ids` is its row map; the target still verifies against the full
248 320-row head. `--proposal` needed no GGUF-specific code - it gathers the shortlist from
`text/output_head`'s source and re-encodes it (about 0.35 GiB).

**Measured, and why it is off by default** 96 tokens of prose, 2 k context, two runs each:

| artifact | setting | full-vocabulary draft | `--lm-head-draft` |
|---|---|---:|---:|
| this trunk, 12 GiB | 1 draft | 45.8 / 45.8 tok/s | 46.1 / 46.2 tok/s |
| this trunk, 12 GiB | 2 drafts | 52.3 / 52.2 tok/s | 54.7 / 52.9 tok/s |
| `bonsai25-MTP`, 6.3 GiB | 1 draft | 80.0 tok/s | **93.8 tok/s** |

On the 12 GiB trunk the difference is inside the run-to-run noise: the draft step is a small share
of a bandwidth-bound round. On the 6.3 GiB artifact it is +17 %, and the optimum moves from two
drafts to one - a cheap head makes wide drafts pointless. The launcher preset therefore leaves
`--lm-head-draft` off and spends the 0.33 GiB on context instead; `IQ2_S` (10.86 GiB) is the file
where enabling it is worth measuring again.

**If this is revisited** Store `proposal/head` in a gguf block format so the shortlist takes the
same MMQ path as the full head instead of the native `q4_g64` kernels - that is the only version
where the 131 072 rows could plausibly pay for themselves, and it only matters at batch widths where
the shortlist product takes the matrix kernel rather than the vector one.

## 6. The converter keeps four bisection switches

**What** `PrismCheckpoint.VALUE_HEAD_ORDER`, `VECTOR_HEAD_ORDER`, `CONV_ORDER`,
`official_recipes.COLUMN_ORDER` and `PrismCheckpoint.NORM_OFFSET` select each permutation's
direction, with the measured-best value as the default.

**Impact** None at runtime; a wrong value silently costs orders of magnitude of perplexity, which is
exactly why they exist — a new exporter convention has to be bisected, not guessed.

**Next step** Keep them while GSQ-RCO releases keep arriving; collapse them into constants once a
second, differently-exported GGUF confirms the directions are stable.

## 7. Verification gaps on this machine

**C++ suite does not run clean here.** Four of the model tests were built and run against this
branch on the RTX 5060 Ti build:

| test | result |
|---|---|
| `ninfer_qwen3_5_verify_batch_real_test` with `NINFER_TEST_ARTIFACT` set to the GGUF artifact | passes |
| `ninfer_gdn_replay_records_test` | passes |
| `ninfer_qwen3_5_loading_test` | fails: `create_directory: Access is denied` on the temporary artifact directory, in both `D:\TEMP` and a freshly created directory on `F:` |
| `ninfer_qwen3_5_frontend_test` | exits `0xC0000409` (fail fast) with no message |

The first two are evidence the parts path and the batched verify route work; the last two are not
diagnosed. The loading failure looks environmental (a directory the process cannot create although
the shell can), and the frontend crash may be a real defect - both need one session to separate.

**Launcher presets for other cards are unverified.** The 5060 Ti preset is measured (49 152 tokens
with `--spec mtp`, two lanes, script end to end); the 4080s and 4090 contexts are derived from VRAM
and should be checked the first time those machines run the branch.

**Nothing above 32 k has a second opinion.** 64 k scores 8.32 nvfp4 on the long corpus, and
llama.cpp cannot reach that depth on a 16 GB card, so 64-262 k quality rests on this engine alone.

## Harness notes

Two traps that cost time here and will cost it again:

- **Write corpora with LF.** A CRLF corpus makes the GGUF tokenizer keep the carriage returns while
  the artifact's folds them into the newline, so the two engines score different token streams. Check
  that both tokenizers agree (id for id) before trusting a drift number.
- **`ninfer-perplexity` exposes no `--prefill-chunk` and no per-token NLL**, and only accepts
  `bf16`, `int8`, `fp8`, `nvfp4` or `k8v4` for `--kv-dtype` - the 4-bit `rk*` family that serving
  uses cannot be measured with it. Reaching 64 k on a 16 GB card needs `nvfp4`; `fp8` runs out of
  runtime reservation at that depth.
