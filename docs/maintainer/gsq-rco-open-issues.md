# GSQ-RCO GGUF support: open issues

The `feat/gsq-rco` branch adds `QuantLayout::GgufBlocks` and the `qwen3_8_27b_gguf` recipe, so a
[GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) converts without
repacking and runs at llama.cpp parity (perplexity 4.01 against 4.14 on the same file). The items
below are what is **not** finished, ordered by impact. Format, kernel and conversion references are
in [GGUF block formats](gguf-blocks.md).

## 1. A GGUF artifact runs one sequence at a time — blocks concurrent serving

**What** A model whose fused projections are split into parts (every GGUF block artifact) cannot
take a batched verify: `TextContext::gdn_mix` falls into the multi-sequence branch, whose conv
snapshot Op requires one fused parent, and throws
`GDN conv snapshot needs one fused parent; mixed-format (GGUF) parts are not wired here yet`.

**Impact** `--max-concurrency` above 1 fails on the first batched step. Single-request CLI use, the
perplexity tool and speculative decoding all work. Official fused-parent artifacts (a8, Bonsai) are
unaffected — they never take the parts path.

**Reproduce** `ninfer-serve.exe Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer ... --max-concurrency 2` and send
two overlapping requests.

**Fix** In the multi-sequence verify branch, when the projection is `PartProjectionWeights`, loop the
sequences: project each one with the parts path, then convolve each sequence's column slice through
`causal_conv1d_silu_split` with its own state slot. Needs (a) the per-sequence slot indices on the
host — today `active_linear_state_source_slots_` is a device `int32` tensor, so the loop needs one
small D2H copy or a host copy maintained by the caller — and (b) honoring `active_valid_columns_`
for the padded tail of a partial batch. Add a two-request serving test as the acceptance check.

## 2. `--spec mtp` is not bit-identical to plain decode

**What** With the draft head enabled the emitted token sequence can differ from the same prompt run
without it, diverging after a few tokens, usually where a draft is rejected.

**Impact** A run that must reproduce exactly (regression, golden output, benchmark) has to pass
`--spec mtp` off. Ordinary generation is unaffected in quality.

**Evidence it is the engine, not these weights** The official Bonsai artifact — a fused-parent model
built by this engine — diverges the same way on 2 of 5 prompts at 41 % and 67 % acceptance, and
llama.cpp's `--spec-type draft-mtp` behaves likewise. Zeroing this artifact's draft `fc` to force
0 % acceptance does not remove the divergence, so the draft weights are not the cause: verification
batches compute slightly different logits than single-token decode.

**Fix** Make the verify batch's target logits match decode numerics (aligned reduction order in the
attention/GDN kernels, or verify with the decode-width kernels one step at a time), then assert
token-for-token equality in a test.

## 3. A non-ASCII prompt fails before inference

**What** A prompt containing CJK or any multi-byte text aborts with
`artifact:chat_template.jinja: ... Error: invalid UTF-8 in Jinja string: Invalid UTF-8 string` at the
template's `|trim` filter.

**Impact** Chinese prompts are unusable with the shipped chat templates. Unrelated to the GGUF path.

**Evidence** Reproduces with the official Bonsai artifact and the same engine build, so it is the
Jinja layer (llama.cpp's `minja` port), not the conversion: template rendering, not weights.

**Fix** Fix byte handling in the Jinja string/filter implementation (the `trim`/slice path that
splits on a byte boundary), then add a template-rendering test with a CJK message.

## 4. Long context is unmeasured

**What** Everything here was measured at 512 to 2 048 tokens. The model's 262 144-token context fits
the card only at a compressed KV dtype (`rk8v4` gives roughly 24 KiB/token, so ~125 k tokens in the
2.4 GiB left after weights).

**Impact** Unknown quality and speed beyond a few thousand tokens; no prefill or decode numbers, no
perplexity curve, and the GDN state path is untested at depth.

**Next step** Run the perplexity corpus at 8 k / 32 k / 64 k with `--kv-dtype rk8v4`, record
tokens-per-second and perplexity drift, and compare the same windows against llama.cpp.

## 5. The MoE architecture path is unexercised

**What** `weight_input.cpp` gained a GGUF branch for the shared expert of
`Qwen3_5MoeForCausalLM`, but no MoE GGUF has been converted or run.

**Impact** A MoE GSQ-RCO release (e.g. a 35B-A3B quant) may need kernel shapes the trunk never
exercised. The dense path is the verified one.

**Next step** Convert a small MoE GGUF and run the recipe end to end; the mixed-format parts mapping
for the shared expert is the only new code.

## 6. Three tensors are requantized, so the artifact is not byte-identical everywhere

**What** The conversion keeps every block-quantized tensor byte for byte except the token table
(`q6_g64_fp16`), the GDN output projection (`q5_g64_fp16`, because its input columns are reordered)
and the single `IQ1_M` gate, which is folded into its `up` partner as `q4_g64_fp16`.
`gguf_iq1_m` is registered but no single-matrix kernel exists for `[17408, 5120]`.

**Impact** The artifact is ~0.2 GiB larger than the GGUF and those three tensors no longer carry the
source's exact values. Raising the embedding to `q8` changed perplexity by 0.02, so the loss is not
measurable at this scale.

**Next step** Add a dense `IQ1_M` MMQ shape for `K = 5120`, after which the gate can stay in place and
the pair no longer needs folding.

## 7. The converter keeps four bisection switches

**What** `PrismCheckpoint.VALUE_HEAD_ORDER`, `VECTOR_HEAD_ORDER`, `CONV_ORDER`,
`official_recipes.COLUMN_ORDER` and `PrismCheckpoint.NORM_OFFSET` select each permutation's
direction, with the measured-best value as the default.

**Impact** None at runtime; a wrong value silently costs orders of magnitude of perplexity, which is
exactly why they exist — a new exporter convention has to be bisected, not guessed.

**Next step** Keep them while GSQ-RCO releases keep arriving; collapse them into constants once a
second, differently-exported GGUF confirms the directions are stable.