# GGUF block formats

NInfer reads a GGUF that gives every tensor its own ggml quantization type →ISTA-DASLab's
[GSQ-RCO releases](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) are the motivating
one →without converting those weights to another format. The converter copies each quantized
tensor's blocks unchanged, and the runtime multiplies them in place.

## Formats

`QuantLayout::GgufBlocks` (`gguf_blocks_v1`) stores a row-major `[N,K]` matrix whose rows are the
GGUF's own blocks: `row_bytes = (K / block values) * block bytes`, no padding, no plane split and no
added scales. A converted tensor's payload is therefore the GGUF tensor data byte for byte.

The registered formats are the ones a Qwen3.8-27B GSQ-RCO allocation uses:

| format | ggml type | block | bits/value |
|---|---|---:|---:|
| `gguf_q8_0` | 8 | 32 × 34 B | 8.50 |
| `gguf_q2_k` | 10 | 256 × 84 B | 2.63 |
| `gguf_q4_k` | 12 | 256 × 144 B | 4.50 |
| `gguf_iq1_s` | 19 | 256 × 50 B | 1.56 |
| `gguf_iq1_m` | 29 | 256 × 56 B | 1.75 |
| `gguf_iq2_xxs` | 16 | 256 × 66 B | 2.06 |
| `gguf_iq2_xs` | 17 | 256 × 74 B | 2.31 |
| `gguf_iq2_s` | 22 | 256 × 82 B | 2.56 |
| `gguf_iq3_xxs` | 18 | 256 × 98 B | 3.06 |
| `gguf_iq3_s` | 21 | 256 × 110 B | 3.44 |
| `gguf_iq4_xs` | 23 | 256 × 136 B | 4.25 |

`tools/convert/quantization/ggml.py` decodes all of them in numpy (validated bit for bit against
gguf-py) and is the oracle for the CUDA path.

## Kernels

`third_party/ggml-quants` vendors llama.cpp's MMQ stack (`a25c9865`, MIT, see its
`README.ninfer.md`). `src/ops/linear/gguf/` bridges it: a vector kernel for up to eight columns and
the integer tensor-core kernel above, both quantizing the activation to ggml's `q8_1` exactly as
llama.cpp does and accumulating in FP32. Products that need cuBLAS in the upstream tree (dense
`IQ1_M`) are refused here; the converter requantizes such a tensor instead. `IQ1_S` needs no such
treatment: its dense and routed products both have an integer tensor-core kernel, so the converter
imports it like any other block type.

`tests`-independent qualification: a standalone harness multiplies real GGUF tensors through
`ops::linear` and compares against the numpy oracle →relative error ~6e-3 at 1, 4, 16 and 64 columns,
which is the q8_1 activation quantization's own error.

## Conversion

`python -m tools.convert --recipe qwen3_8_27b_gguf --source gguf=MODEL.gguf --model BASE_DIR` writes
an artifact whose projections keep their own block type. Two exceptions: the token table is decoded
and requantized to `q6_g64_fp16` (the embedding gather reads native grouped codes), and **every**
tensor the source filled with `IQ1_M` is requantized to `q4_g64_fp16`. `IQ1_M` has no integer
tensor-core kernel, so a wide product dequantizes the slab and runs the engine's own SIMT GEMM
(`dequantized_product`), which is slower than a tensor-core kernel but always correct - there is no
cuBLAS to call. Requantizing the tensors Q4 covers (the gate/up pair included, which also needs one
stored format for its fused parent) keeps them on the fast path and costs about 30 MiB per artifact;
a shape outside Q4's table (the MTP head's 2048x5120) keeps its blocks and runs the fallback. `IQ1_S` does have an integer kernel and is imported
like any other block type. The smaller GSQ-RCO releases use both.

Every other fused projection (attention Q/Gate, GDN Q/K/V/Z, FFN gate/up) is projected part by part
(`PartProjectionWeights`): GGUF block formats give each tensor its own type, so a fused parent has no
single stored format to multiply.

### Mapping conventions

llama.cpp's exporter rewrites three things relative to HF, and the recipe undoes them:

- **norms** are stored as `1 + w` by the runtime convention (`rmsnorm(..., unit_offset=true)`), so
  every RMSNorm except the GDN gated norm is stored as `w - 1`;
- **value heads** are stored tiled (`grouped h` sits at tiled `h % per_key * key_heads + h // per_key`);
- **`ssm_out` columns** are stored in that tiled order too, so the weight's columns are reordered to
  the grouped activation the engine feeds.

`PrismCheckpoint.VALUE_HEAD_ORDER`, `VECTOR_HEAD_ORDER`, `CONV_ORDER` and
`official_recipes.COLUMN_ORDER` exist so a wrong direction can be bisected against a reference
perplexity rather than guessed; their defaults are the directions measured best on the RTX 5060 Ti.

## Status

`Qwen3.8-27B-GSQ-RCO-IQ3_S` converts in ~160 s to an 11.8 GiB artifact that loads on a 16 GiB card
(2.4 GiB left after startup) and answers correctly: "The capital of France is" →*Paris**, 17 × 23 →*391**, gold →*Au**.

Perplexity against llama.cpp on the same file, same windowing (RTX 5060 Ti, `--kv-dtype fp8`):

| corpus | NInfer | llama.cpp |
|---|---:|---:|
| plain English, 512-token context | **3.84** | 3.60 |
| repository documentation, 512-token context | **4.01** | 4.14 |

Speed on the 16 GiB card, 550-token prompt, 8 new tokens: prefill **546 tok/s**, decode **19.3
tok/s**, against llama.cpp's 385 and 16.1 on the same file, card and prompt. CUDA Graphs are what
make the prefill competitive: the same run with `--no-cuda-graph` gives 164 tok/s, because the parts
path launches several small products per layer where the graph removes their launch overhead.

### Batched serving and speculation

Every GDN input projection of these artifacts is split into parts, so a fused projection+conv+
snapshot Op cannot consume it. `src/ops/wrapper/gdn_input_proj.cpp` composes the same mathematics
from parts instead, at the same seam the fused forms use: `gdn_input_proj_conv_snapshot(... ,
const PartProjectionWeights&, ...)` materialises `project_parts` over all `width * batch` columns
into the private packed plane and hands it to the registered `gdn_projected_conv_snapshot` schedule,
and `gdn_input_proj_conv_record(... , const PartProjectionWeights&, ...)` does the same through
`compose_record` for the replay-record round a speculative verify needs.

The model side follows the same rule: `TextContext::gdn_mix` routes *every* verify step through the
device-side slot selectors, single-sequence included, and keeps the host-slot form for prefill only.
That is what makes the capture valid — a captured graph holds the selector tensors, not the pointer
of the slot one sequence happened to own — and it is also what made speculation and cached-prefix
reuse agree with a cold run.

Verified on the RTX 4080 SUPER with the IQ3_S artifact: two lanes reach the batched verify at
`width=1, batch=2` on every decode step, and the same greedy prompt yields the same tokens alone,
alone on a two-lane engine, and sharing a round with a second request; prefix reuse (92 % of the
prompt restored) returns the identical 41-token answer, and `--spec mtp --draft-tokens 2` runs at
~90 tok/s against 48 tok/s plain with 72 % acceptance over two lanes. Perplexity is unchanged
(8.53237 on the same sample). `tests/models/qwen3_5/test_engine_verify_batch_real.cpp` asserts the
equivalence for plain decode and, under `NINFER_TEST_DRAFT`, for the MTP draft widths.

### Mapping directions, and how they were found

The permutations above are not guesses. A wrong direction costs two to three orders of magnitude of
perplexity, so each combination was measured against llama.cpp's perplexity on the same corpus. The
winning configuration is the *forward* direction for all four (`tiled -> grouped` rows, `w - 1` norms,
grouped columns for `ssm_out`, value-ordered conv channels): 3.84 against 4.14, while any single
inverted axis costs at least 3× (inverse columns alone: 13.9 PPL). The knobs stay in the converter so
a future release with a different exporter convention can be bisected the same way.

### Draft head (MTP)

ISTA-DASLab also ship `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, the same stack plus one NextN block that
llama.cpp stores as `blk.64.*`. Its projections are `Q6_K` (`gguf_q6_k`, 256 × 210 B), which this
fork registers alongside the other block formats; the draft block's `nextn.eh_proj`,
`enorm`/`hnorm`/`shared_head_norm` and its attention/FFN map onto the `mtp/` parameters the builder
already expects. The converter halves are `_map`'s nextn section (`block_count - nextn` layers, draft
block immediately after) and the recipe's `mtp/` loop, which assigns each draft tensor its own stored
block type like the main stack:

```bat
python -m tools.convert --model BASE --recipe qwen3_8_27b_gguf --components text,mtp ^
  --source gguf=Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --proposal ^
  --out Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer
```

`--proposal` adds the indexed proposal head that `--lm-head-draft` needs; the published artifacts
carry it, so one file holds every component. With `text,mtp` alone the result is 879 objects /
12.13 GiB and its main stack scores the same perplexity as the trunk-only artifact (3.83 against
3.84), so the draft head does not disturb the target.

Decode speed on the RTX 5060 Ti, 2048-token context, 96 new tokens of prose, greedy, two runs per
setting (both runs agreed to 0.1 tok/s):

| setting | NInfer decode | llama.cpp decode |
|---|---:|---:|
| draft head off | 31.8 tok/s | 18.6 tok/s |
| `1` draft | 43.5 tok/s | 39.0 tok/s |
| `2` drafts | **47.4 tok/s** | **46.7 tok/s** |
| `3` drafts | 46.5 tok/s | 34.0 tok/s |
| `4` drafts | 35.1 tok/s | 31.3 tok/s |

(llama.cpp measured with `--spec-type draft-mtp --spec-draft-n-max N` on the same GGUF, prompt and
token count.) Both peaks land at two drafts and within a tok/s of each other; plain decode is 1.7×
faster here, so the draft head buys llama.cpp 2.5× and NInfer 1.5×. `--draft-tokens 2` is the best
setting for prose; text with a predictable continuation (counting, lists) accepts far more and keeps
gaining at 3→drafts, so the setting follows the workload.

**Note on equivalence:** `--spec mtp` can emit a different token sequence than the plain path (it
diverges after a handful of tokens, most visibly at rejections). This is a property of the engine's
batched verify route rather than of these weights: the official Bonsai artifact diverges on 2 of 5
prompts at 41 % and 67 % acceptance, and zeroing this artifact's draft `fc` (acceptance forced to
0 %) does not remove the divergence. The target stack itself is unaffected →its perplexity is
identical with and without the draft head.

On the RTX 4080 SUPER, with the same artifact and `--kv-dtype bf16`, the draft head keeps the profile
`start-qwen38-rtx4080s.bat` uses: `--spec mtp --draft-tokens 2` decodes at ~90 tok/s against 48 tok/s
plain at 72 % acceptance, and it also works with `--max-concurrency 2`: two lanes verify together
through the parts record route and each returns its own sequence. The divergence above is a difference
from *plain* decode only -- a two-lane speculative round matches a one-lane speculative round token for
token.

### Vision tower

The release keeps the Vision tower in its own file, `mmproj-Qwen3.8-27B-BF16.gguf` (llama.cpp's
`qwen3vl_merger` mmproj: 27 blocks, hidden 1152, patch 16, temporal 2, merge 2, 2304 position
embeddings). It is the same tower the HF checkpoint describes in `vision_config`, so an artifact
becomes multimodal by selecting the component and pointing the recipe at that file:

```bat
python -m tools.convert --model BASE --recipe qwen3_8_27b_gguf --components text,mtp,vision ^
  --source gguf=Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf ^
  --source mmproj=mmproj-Qwen3.8-27B-BF16.gguf --proposal ^
  --out Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer
```

`_mmproj_vision` answers every `vision/*` operand from the mmproj while `_optional` keeps the
Q4/Q5/Q6/Q8 formats a Qwen3.5 Vision artifact uses; the mmproj's `clip.vision.*` metadata must agree
with the model's `vision_config`, which `MmprojCheckpoint` checks while opening it. The result is
1216 objects and 12.4 GiB of weights (the tower adds 0.27 GiB, the proposal head another 0.33 GiB),
and `--vision --messages` runs it:
the tower took 18 ms and 291 prompt tokens for a 448x448 image, and the answer followed the
pixels — the same question about a recoloured copy returned the new arrangement, at 48 tok/s decode.

## Open issues

The unfinished items — speculative equivalence, non-ASCII prompts, long-context quality,
MoE, the three requantized tensors and the bisection switches — are tracked in
[GSQ-RCO open issues](gsq-rco-open-issues.md).

## Known issues

- **Decode** is memory-bound and sits at 19.3 tok/s: the artifact reads 11.8 GiB per token, so the
  5060 Ti's bandwidth is the limit, not the format.
- A **Chinese prompt** (or any non-ASCII message) fails before inference with
  `error: artifact:chat_template.jinja: ... invalid UTF-8 in Jinja string`. It reproduces on the
  official Bonsai artifact too, so it is the engine's Jinja layer, not this conversion.
