# GSQ-RCO GGUF support: open issues

The `feat/gsq-rco` branch adds `QuantLayout::GgufBlocks` and the `qwen3_8_27b_gguf` recipe, so a
[GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) converts without
repacking and runs at llama.cpp parity (perplexity 4.01 against 4.14 on the same file). The items
below are what is **not** finished, ordered by impact. Format, kernel and conversion references are
in [GGUF block formats](gguf-blocks.md).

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

**Also** `--lm-head-draft` fails on a converted GGUF artifact with
`selected proposal head is absent from artifact`: the GGUF recipe emits the draft layers but no
indexed proposal head, so only the full-vocabulary draft (`--spec mtp --draft-tokens N`) applies.

## 2. Long context: parity at 512 tokens, about one point of perplexity behind at 16-32 k

**What** The full 262144-token context runs: `--max-context 262144 --kv-capacity 262144 --kv-dtype
rk8v4` pins 6.7 GiB of text KV, an 8004-token prompt prefills at ~2.05 k tok/s and returns a
passphrase placed at the top exactly, and two 78 062-token requests sent together on a
`--max-concurrency 2` server each returned their own passphrase (`7391-KAPPA`, `8264-SIGMA`) on
their own lane after ~41 s of prefill apiece. On a 32 GB RTX 4080 SUPER the documentation corpus
scored 4.2498 at 8 k, 3.8323 at 32 k and 5.1591 at 64 k over 116-179 k tokens, at 1.5-2.0 k tok/s
(those three window sets differ, so they show depth does not collapse the stack rather than forming
one curve).

The drift comparison against llama.cpp `b11104` on the RTX 5060 Ti 16 GB, same GGUF, same 535 KB
documentation corpus (154 209 tokens of prose, code fences and tables stripped) and the same window
sizes:

| context | NInfer | llama.cpp | gap |
|---|---:|---:|---:|
| 512 (the repository-docs corpus) | 4.01 | 4.14 | -0.13 |
| 16 k, `--kv-dtype bf16` | 10.25 | 9.14 | +1.11 |
| 32 k, `--kv-dtype fp8` | 9.40 | 8.55 | +0.85 |
| 64 k, `--kv-dtype nvfp4` | 8.32 | out of memory | - |

Two controls narrow it. KV precision is not the cause: at 16 k the same run gives 10.249 with bf16,
10.324 with fp8 and 10.441 with nvfp4 - a 0.08 spread against a 1.1 gap. And it is not uniform depth
drift: at 16 k two windows score *better* than llama.cpp (10.58 against 11.90, 6.56 against 7.53)
while five score worse, the worst 13.82 against 8.58. The worse windows sit in dense technical prose,
and scoring that region on its own at 8 k reproduces the gap (14.03 against 12.08), so it follows the
content rather than the depth or the window carry.

**Impact** On this card llama.cpp cannot evaluate 64 k at all - 11 GiB of weights plus 64 k of KV
exceeds 16 GB - so NInfer is the only engine that reaches that depth here. Quality past 64 k is
still unmeasured, and prefills run one at a time, so a long prompt needs `--pending-timeout-ms`
above the expected prefill time before a queued request is admitted (the default is 30 s and a 78 k
prefill takes ~41 s).

**Next step** Identify which property of the divergent regions drives the gap - score a homogeneous
English corpus at the same depths and diff per-token NLL against llama.cpp's logits - then decide
whether it is a kernel, RoPE or state issue rather than a conversion one.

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

## 5. The converter keeps four bisection switches

**What** `PrismCheckpoint.VALUE_HEAD_ORDER`, `VECTOR_HEAD_ORDER`, `CONV_ORDER`,
`official_recipes.COLUMN_ORDER` and `PrismCheckpoint.NORM_OFFSET` select each permutation's
direction, with the measured-best value as the default.

**Impact** None at runtime; a wrong value silently costs orders of magnitude of perplexity, which is
exactly why they exist — a new exporter convention has to be bisected, not guessed.

**Next step** Keep them while GSQ-RCO releases keep arriving; collapse them into constants once a
second, differently-exported GGUF confirms the directions are stable.
