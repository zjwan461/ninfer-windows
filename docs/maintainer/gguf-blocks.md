# GGUF block formats

NInfer reads a GGUF that gives every tensor its own ggml quantization type 鈥?ISTA-DASLab's
[GSQ-RCO releases](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) are the motivating
one 鈥?without converting those weights to another format. The converter copies each quantized
tensor's blocks unchanged, and the runtime multiplies them in place.

## Formats

`QuantLayout::GgufBlocks` (`gguf_blocks_v1`) stores a row-major `[N,K]` matrix whose rows are the
GGUF's own blocks: `row_bytes = (K / block values) * block bytes`, no padding, no plane split and no
added scales. A converted tensor's payload is therefore the GGUF tensor data byte for byte.

The registered formats are the ones a Qwen3.8-27B GSQ-RCO allocation uses:

| format | ggml type | block | bits/value |
|---|---|---:|---:|
| `gguf_q8_0` | 8 | 32 脳 34 B | 8.50 |
| `gguf_q2_k` | 10 | 256 脳 84 B | 2.63 |
| `gguf_q4_k` | 12 | 256 脳 144 B | 4.50 |
| `gguf_iq1_m` | 29 | 256 脳 56 B | 1.75 |
| `gguf_iq2_xxs` | 16 | 256 脳 66 B | 2.06 |
| `gguf_iq2_xs` | 17 | 256 脳 74 B | 2.31 |
| `gguf_iq2_s` | 22 | 256 脳 82 B | 2.56 |
| `gguf_iq3_xxs` | 18 | 256 脳 98 B | 3.06 |
| `gguf_iq3_s` | 21 | 256 脳 110 B | 3.44 |
| `gguf_iq4_xs` | 23 | 256 脳 136 B | 4.25 |

`tools/convert/quantization/ggml.py` decodes all of them in numpy (validated bit for bit against
gguf-py) and is the oracle for the CUDA path.

## Kernels

`third_party/ggml-quants` vendors llama.cpp's MMQ stack (`a25c9865`, MIT, see its
`README.ninfer.md`). `src/ops/linear/gguf/` bridges it: a vector kernel for up to eight columns and
the integer tensor-core kernel above, both quantizing the activation to ggml's `q8_1` exactly as
llama.cpp does and accumulating in FP32. Products that need cuBLAS in the upstream tree (dense
`IQ1_M`) are refused here; the converter requantizes such a tensor instead.

`tests`-independent qualification: a standalone harness multiplies real GGUF tensors through
`ops::linear` and compares against the numpy oracle 鈥?relative error ~6e-3 at 1, 4, 16 and 64 columns,
which is the q8_1 activation quantization's own error.

## Conversion

`python -m tools.convert --recipe qwen3_8_27b_gguf --source gguf=MODEL.gguf --model BASE_DIR` writes
an artifact whose projections keep their own block type. Two exceptions: the token table is decoded
and requantized to `q6_g64_fp16` (the embedding gather reads native grouped codes), and the single
`IQ1_M` gate is requantized to `q4_g64_fp16` together with its `up` partner, because this engine has
no single-matrix kernel for `[17408, 5120]` and the pair shares the fused `[34816, 5120]` kernel.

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
(2.4 GiB left after startup) and answers correctly: "The capital of France is" 鈫?**Paris**, 17 脳 23 鈫?**391**, gold 鈫?**Au**.

Perplexity against llama.cpp on the same file, same windowing (RTX 5060 Ti, `--kv-dtype fp8`):

| corpus | NInfer | llama.cpp |
|---|---:|---:|
| plain English, 512-token context | **3.84** | 3.60 |
| repository documentation, 512-token context | **4.01** | 4.14 |

Speed on the 16 GiB card, 550-token prompt, 8 new tokens: prefill **546 tok/s**, decode **19.3
tok/s**, against llama.cpp's 385 and 16.1 on the same file, card and prompt. CUDA Graphs are what
make the prefill competitive: the same run with `--no-cuda-graph` gives 164 tok/s, because the parts
path launches several small products per layer where the graph removes their launch overhead.

### Mapping directions, and how they were found

The permutations above are not guesses. A wrong direction costs two to three orders of magnitude of
perplexity, so each combination was measured against llama.cpp's perplexity on the same corpus. The
winning configuration is the *forward* direction for all four (`tiled -> grouped` rows, `w - 1` norms,
grouped columns for `ssm_out`, value-ordered conv channels): 3.84 against 4.14, while any single
inverted axis costs at least 3脳 (inverse columns alone: 13.9 PPL). The knobs stay in the converter so
a future release with a different exporter convention can be bisected the same way.

### Draft head (MTP)

ISTA-DASLab also ship `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf`, the same stack plus one NextN block that
llama.cpp stores as `blk.64.*`. Its projections are `Q6_K` (`gguf_q6_k`, 256 脳 210 B), which this
fork registers alongside the other block formats; the draft block's `nextn.eh_proj`,
`enorm`/`hnorm`/`shared_head_norm` and its attention/FFN map onto the `mtp/` parameters the builder
already expects. The converter halves are `_map`'s nextn section (`block_count - nextn` layers, draft
block immediately after) and the recipe's `mtp/` loop, which assigns each draft tensor its own stored
block type like the main stack:

```bat
python -m tools.convert --model BASE --recipe qwen3_8_27b_gguf --components text,mtp ^
  --source gguf=Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --out Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.ninfer
```

The result is 879 objects / 12.13 GiB and its main stack scores the same perplexity as the trunk-only
artifact (3.83 against 3.84), so the draft head does not disturb the target.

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
token count.) Both peaks land at two drafts and within a tok/s of each other; plain decode is 1.7脳
faster here, so the draft head buys llama.cpp 2.5脳 and NInfer 1.5脳. `--draft-tokens 2` is the best
setting for prose; text with a predictable continuation (counting, lists) accepts far more and keeps
gaining at 3鈥? drafts, so the setting follows the workload.

**Note on equivalence:** `--spec mtp` can emit a different token sequence than the plain path (it
diverges after a handful of tokens, most visibly at rejections). This is a property of the engine's
batched verify route rather than of these weights: the official Bonsai artifact diverges on 2 of 5
prompts at 41 % and 67 % acceptance, and zeroing this artifact's draft `fc` (acceptance forced to
0 %) does not remove the divergence. The target stack itself is unaffected 鈥?its perplexity is
identical with and without the draft head.

## Open issues

The unfinished items — concurrent serving, speculative equivalence, non-ASCII prompts, long context,
MoE, the three requantized tensors and the bisection switches — are tracked in
[GSQ-RCO open issues](gsq-rco-open-issues.md).

## Known issues

- **Decode** is memory-bound and sits at 19.3 tok/s: the artifact reads 11.8 GiB per token, so the
  5060 Ti's bandwidth is the limit, not the format.
- A **Chinese prompt** (or any non-ASCII message) fails before inference with
  `error: artifact:chat_template.jinja: ... invalid UTF-8 in Jinja string`. It reproduces on the
  official Bonsai artifact too, so it is the engine's Jinja layer, not this conversion.
