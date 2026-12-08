# Qwen4-35B-A3B 兼容性分析

状态：`analysis/qwen4-35b-a3b` 分支。**§1–§10 是适配前的可行性分析（保留作背景）；实现、当前状态与验收证据以 §12 为准。** 中间几节（§11.x）是当时的过程记录，其中若干条已被后续提交推翻，阅读时以 §12 的表格为权威。
分析对象：ModelScope `Qwen/Qwen4-35B-A3B` 的实际 checkpoint（`config.json`、`model.safetensors.index.json`、分片头、tokenizer 资源），以及公开的参考实现 `transformers` 主线的 `modeling_qwen4_moe.py`。

结论先说：**能适配，但不是"加个 recipe"级别的适配，而是一次架构扩展。** 语言主干有 78% 的计算块与现有 Qwen3.5-35B-A3B 同构（GDN + MoE 逐层复用），但多了三个必须实现的新部件——QSA 块稀疏注意力（含 indexer）、Hyper-Connection 四流残差、N-gram/PLE 残差——以及一处语义变更（RMSNorm 的 `1+w` 与 GDN 输出门的 sigmoid）。前端（tokenizer 与 chat template）反而是最省事的一块，本文已用实际资源验证过。

在 RTX 4080 SUPER 32GB（sm_89）上，合理目标是 q4 主干 + 主机驻留 PLE + ≤262k 上下文；1M 上下文需要 FP8/INT8 KV 且仍偏紧。16GB 的 5060 Ti 装不下 q4 主干，不支持该模型。

---

## 1. 规格核对（来自实际 checkpoint）

| 项目 | 值 | 来源 |
|---|---|---|
| 架构 | `Qwen4MoeForConditionalGeneration` / `qwen4_moe`（文本 `qwen4_moe_text`，视觉 `qwen4_moe_vision`） | `out/qwen4-35b-a3b/config.json` |
| 总参数 | 56.82B（BF16 113.65GB / 33 分片，每片 3.84GB） | `model.safetensors.index.json` `metadata.total_size=113646523896` |
| 激活参数 | ~3B | 256 专家 top-8 + 1 共享 |
| 层数 | 40 = 10 组 ×（3× GDN + 1× QSA） | `layer_types` 逐层显式给出 |
| 隐藏维 / 残差宽 | 2048 / **8192**（`hc_count=4` 四流残差） | `hidden_size`, `hc_count`, `hc_lowrank=256` |
| QSA | 16 Q / 2 KV，`head_dim 256`，partial-rotary 0.25，mRoPE `[11,11,10]` | config |
| indexer | 4 Q / 1 KV，`indexer_head_dim 128`，按 4 token 一组打分，选 512 组（2048 token） | config + 参考实现 |
| GDN | 16 key / 32 value head，`head_dim 128`，conv kernel 4 | config |
| MoE | 256 路由专家 top-8 + 1 共享，`moe_intermediate 512` | config |
| PLE | 20.48B 参数，128 个 ngram 分片，`ple_layer_ids [2]`（权重在 `layers.1.ple`），`ple_embed_dim 2048` | config + 分片头实测 |
| 词表 / 位置 | 248320 / 1048576 | config |
| 视觉塔 | depth 27、hidden 1152、inter 4304、16 heads、patch 16、merge 2×2 | config，与 Qwen3.5 视觉塔几何一致 |
| MTP | 1 层，独立 `fc_embedding`/`fc_hidden`，自带 QSA + HC，3 draft | config + 张量表 |

参数预算（用于显存规划）：

| 组成 | 参数量 | BF16 | q8 | q5 | q4 |
|---|---|---|---|---|---|
| 主干（40 层 + embed + head） | 36.34B | 72.7GB | 38.6GB | 23.9GB | 19.3GB |
| PLE | 20.48B | 41.0GB | 21.8GB | 13.4GB | 10.9GB |
| MTP | ~0.8B | 1.6GB | 0.9GB | 0.5GB | 0.4GB |
| 视觉塔 | ~0.44B | 0.9GB | 0.5GB | 0.3GB | 0.2GB |

逐层参数（约 8.52 亿/层）：路由 0.52M + 专家 805.3M + 共享专家 3.15M + 共享门 2K + GDN 33.7M 或 QSA 37.0M + 两个 Hyper-Connection 各 4.3M。

---

## 2. 与现有 Qwen3.5 路径的关系

现有引擎实现 `Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM`，其 35B-A3B 实例的几何与 Qwen4 主干几乎一致（`docs/maintainer/qwen3_5-model.md:26-72`）：hidden 2048、40 层、10 全注意力/30 GDN、256 专家 top-8、路由+共享宽 512、词表 248320、视觉塔同几何。**逐层的 GDN 与 MoE 数学可以原样复用**，包括：

- GDN 的 `in_proj_qkv/z/a/b`、depthwise `conv1d`、`A_log`/`dt_bias`、chunked-prefill + recurrent-decode 的拆分与状态布局（`src/ops/linear_attention/gated_delta_net`，`docs/maintainer/qwen3_5-model.md:180-222`）；
- MoE 的 softmax 路由、top-8 归一化、共享专家与 `sigmoid(shared_gate)`（`src/ops/sparse_moe/*`）；
- embedding / lm_head / 视觉塔 / prefill-decode 框架 / 分页 KV / CUDA Graph / 事务与压力淘汰。

真正不同的是四件事，按对"能否跑起来"的影响排序：

| # | 差异 | 影响 | 现状证据 |
|---|---|---|---|
| G1 | 新架构名与 config 键 | 加载阶段直接拒绝 | `src/models/qwen3_5/config.cpp:40-46,162-163`；`src/models/registry.cpp:8-27` |
| G2 | 四流残差（Hyper-Connection） | 每层都要，缺了数值全错 | `src/models/qwen3_5/execution/text.cpp:1089-1132` 只做 2048 宽 `residual_add` |
| G3 | PLE（20.5B 行表 + 门控卷积） | 第 2 层残差，缺了数值全错 | 仓库无 `ple_`/`ngram` 权重角色，无主机驻留权重路径 |
| G4 | QSA + indexer 块稀疏注意力 | 10 层注意力语义不同 | `include/ninfer/ops/softmax_attention.h:118-124` 只接受 `[0, position]` 连续可见列 |
| G5 | RMSNorm `(1+w)`、GDN 门 sigmoid | 逐元素语义偏差 | `include/ninfer/ops/gated_rmsnorm.h`（仅 SiLU、无单位偏移）；`src/ops/rmsnorm/*` 无偏移变体 |
| G6 | MTP 结构（两个独立投影 + QSA + HC） | 投机解码整段不可用 | `src/models/qwen3_5/load/mtp.cpp:8-12`；`execution/text.cpp:283-559` |
| G7 | 1M 上下文 | 产品能力边界 | `include/ninfer/types.h:196` 默认 2048；`startup.cpp:814-825` 受 artifact 位置容量约束 |
| G8 | 转换器张量映射 | 无法产出 `.ninfer` | `tools/convert/qwen3_5.py:20-25,74-82,1131-1132`（前缀与架构白名单硬编码） |
| G9 | tokenizer 资源形态 | 已基本解决，见 §3 | `src/models/qwen3_5/frontend/tokenizer.cpp:30-73` |

---

## 3. 前端：已经验证，只剩三个小动作

这部分是本次分析里唯一做了实测比对的地方，结论可直接用于实现。

**tokenizer 数据一致。** 仓库随模型提供 `tokenizer-compat/tokenizer.json`（BPE，vocab 248044，merges 247587，33 个 added tokens）。用 `tiktoken` 参考实现（`encoding_qwen4.py` 的 `tokenize_segment`，`tiktoken.model` + `pretokenize_regex`）对比，在 31 条覆盖英文、中文、代码、数字、空白、表情、全角的样本，以及模型 README 与仓库 README 各 20KB 文本上，**token id 完全一致**（`ignore_merges` 真/假都一样）。也就是说 `README-tokenizer.md` 那句"compat tokenizer 不能复现相同 token id"并不适用于纯文本编码，差异只出现在模板层。

**chat template 文本一致（工具调用除外）。** 把 `tokenizer-compat/chat_template.jinja` 渲染结果与 `Qwen4ChatEncoder.render_tokens` 对比：简单对话、system、多轮、带 reasoning_content、工具调用结果五种场景，文本与 token id **完全相同**；唯一的差异是工具定义 JSON 的键序（模板用 `sort_keys=True` 输出，参考实现按 `type, function{name, description, parameters}` 的规范顺序输出），文本与 token 数相同但 id 序列不同（`out/qwen4-35b-a3b/chatcmp.py` 的输出：`tools` 场景首差在 token 51）。

三个落地动作：

1. **tokenizer.json 需要把 `model.ignore_merges` 改成 `false`**——引擎显式拒绝 `true`（`tokenizer.cpp:72`），而这个标志不影响编码结果（已实测）。在转换器写资源时改一位即可，同时保留 248044 的 vocab 与 33 个 added tokens，满足 `frontend.cpp:185-194` 对 `pad_token`/`added_tokens_decoder` 的要求。
2. **模板要去掉 `{% generation %}` / `{% endgeneration %}`**（`compat_chat_template.jinja:207,213`，HF 专用标签，引擎的 Jinja 解析器会报 `unknown tag`）。这两个标签只标记可训练区间，删除不改变渲染文本。
3. **工具定义由服务端规范化后再进模板**，按 `type, function{name, description, parameters}` 顺序输出，与参考编码器逐字节对齐；否则工具场景的 prompt 与训练分布存在键序偏差。

另外注意 `reasoning_effort` 的取值集变了：Qwen4 只接受 `off/low/high/xhigh`（模板 `:99-100`，编码器 `SUPPORTED_REASONING_EFFORTS`），而引擎目前校验 `none/minimal/low/medium/high/xhigh/max` 并在 `none` 时强制关思考（`src/models/qwen3_5/frontend/chat_template.cpp:65-96`）。这是对外参数契约的收缩，需要在产品层决定映射（例如 `none→off`、`minimal/medium→low|high`、`max→xhigh`）。

---

## 4. 缺口逐项分析

### G1 架构注册与配置解析（小）

- `config.cpp` 要求 `architectures` 单元素且只认 `Qwen3_5*`，按 `full_attention`/`linear_attention` 解释 `layer_types`，`VisionConfig` 只认 `qwen3_5_vision`/`qwen3_5_moe_vision`，MTP 架构名必须等于目标（`config.cpp:231-240,433-437`）。
- Qwen4 的 `layer_types` 同样是这两个字符串，MoE/视觉字段同名，所以**主体解析逻辑可复用**；需要新增的是：`qwen4_moe` 分支、`hc_count`/`hc_lowrank`、`indexer_*`/`index_group_size`（= `indexer_compress_ratio`）、PLE 的 7 个键（含 `ple_layer_ids` 的 1-based→0-based 转换与"只允许出现在 linear 层"的校验）、`output_gate_type`、`rmsnorm_unit_offset` 这类派生标志。
- 同时要加 `ModelArchitecture` 枚举值、`architecture_name`、CMake 源清单、`src/artifact/schema.cpp:250,278` 的组件校验（文本组件必需、只有文本可声明 `proposal`）。

规模的判断依据：现有 `Qwen3_5MoeForCausalLM` 已覆盖 35B-A3B 的全部几何，这一项是"复制一份模型目录 + 改配置解释"，不是新模型框架。

### G2 四流残差（Hyper-Connection）（中偏大，但数学很轻）

参考实现（`modeling_qwen4_moe.py:1491-1519,1537-1572`）：

```
hyper_normed = rmsnorm_grouped(x, hc_norm, group=2048)          # 8192 宽
in_w  = sigmoid(up(silu(down(hyper_normed) / 4)))               # 8192→256→8192
mixed = mean(in_w.view(4,2048) * hyper_normed.view(4,2048))      # 2048 宽
inj_w = 2 * sigmoid(block_inject_weight(hyper_normed) / 4)       # 每 token 4 个标量
... 子层输出 out (2048) ...
x = x + (out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)    # 2048 → 8192
```

要点：数学上只是两次 2048→4096 的门控 + 一次外积注入，**没有新的矩阵乘法难点**；难点在于残差宽度从 2048 变成 8192，牵动规划器、workspace 尺寸与所有形状断言：

- `execution/workspace.h:40,155-162`（`packed_input` = 2·hidden）、`startup.cpp:159,249,260,438-763` 用 `dimension(config.hidden_size)` 规划；`execution/text.cpp:440,563,603,733,810`、`decode.cpp:162`、`prefill.cpp:145` 都有 `require_tensor_shape(hidden, {dim, T})` 断言；
- 两个硬编码 5120 宽：`include/ninfer/ops/dspine.h:23`、`include/ninfer/ops/context_kv_materialize.h:38`；
- `StateImage` 的 `hidden` 槽只有 1 token 宽（`state_image.h:26-30`），不需要扩（HC 状态是每 token 的，不进 StateImage）。

建议实现方式：把"流"当成 8192 宽的普通张量，在层内视图上做 4×(2048) 的 reshape；注意力/MoE 吃 `mixed`（2048），输出后立刻外积注入回 8192。这样新增的 kernel 只有：分组 RMSNorm（group=2048，带 `(1+w)`）、`8192→256` 的下投影、`silu`、`256→8192` 的上投影 + sigmoid、`(4,2048)` 加权平均、外积注入+加。全部是现有 `linear`/`rmsnorm`/`silu_mul` 的组合，可以复用大部分 op，新增约 4 个算子。

### G3 PLE（中偏大）

参考实现（`modeling_qwen4_moe.py:796-990`）已核对：

- `ngram_heads = (ngram_size-1)*heads_per_ngram = 16`，每头宽 `ple_embed_dim/16 = 128`；
- 每个头的词表大小是 `ngram_vocab_size_base-1` 之后的连续素数，`ngram_heads_offsets` 为累积偏移，总量向上取整到 `make_ngram_vocab_size_divisible_by`；
- 哈希：对阶数 `n∈{2,3}`，`mixed = XOR_p (shifted_token[p] * layer_multipliers[p])`，`ids = mixed % head_vocab + head_offset`，同一阶的 8 个头拼成 16 个 id，再从 `ngram_embedding` 取 16×128 拼成 2048；
- `shifted_token` 遇 eos 归零、序列边界重置，需要 2 个 token 的历史状态（conv 状态槽 2）；
- 层内：`key=norm_key(key_proj(emb))`、`query=norm_query(hidden)`，按 4 组求内积/sqrt(2048)，`gate=sqrt(|g|)*sign(g)`，`gated=sigmoid(gate)*value`，再叠一层 depthwise `conv1d(kernel 4, dilation 3)`（状态长 9）。

落地难点不在数学，而在**数据规模**：20.48B 行、41GB BF16。32GB 卡放不进显存（q4 主干 19.3GB + PLE q4 10.9GB + KV/workspace 已超），所以 PLE 必须走"主机驻留 + 每 token gather"：

- 引擎已有主机驻留的管线但**从未用于权重**：`artifact::Residency::Host`（`src/artifact/binder.h:13`，`binder.cpp:35-63`，`views.cpp:14-16`），目前只有 `proposal/indexed` 的 INT32 映射用过（`load/text.cpp:196-207`）；没有从主机表按 id 取行的 kernel。
- 需要新增：主机驻留大参数 + 每 token 32 个 id 的 gather（16 行 × 128 × 2B = 4KB/token，PCIe 带宽可忽略）+ 哈希（可在主机算，prefill 每块 2048 token × 32 次整数运算也很便宜）+ conv 状态 + 配置。

这块的工程量主要在转换器（128 个分片、要支持按行流式写入与 q4/q8 打包）与资源生命周期，不在 kernel。

### G4 QSA + indexer（大，但有一条很好的捷径）

参考实现的注意力（`modeling_qwen4_moe.py:1399-1488`）：`q_proj` 输出 `16×256×2`，chunk 成 query 与 gate，`q_norm/k_norm` 作用于 256 维，RoPE 之后写入普通 KV 缓存；indexer 另算压缩键（4 token 一组取均值，再 `k_layernorm` + 组首 RoPE）并累计打分，`select_compression_indices` 选出 512 组 → 展开为 2048 个 token 位置 + 当前组的尾巴，最后用这个掩码对**原始 K/V** 做注意力。也就是说：

- KV 缓存仍是"每 token 每层 K/V 各 256 维"，只是只有 10 层有；额外的 indexer 状态是每 4 token 一个 128 维压缩键（≈128-256B/token）。
- 稀疏收益来自"只扫 2048 个 key"，不来自换存储格式，所以**不需要新的分页布局**，只要一个"按 token 掩码的注意力"变体 + 一个 indexer 平面。

关键捷径（已从参考实现核对）：当序列长度 ≤ 2048 时，所有完整组都会被选中、尾巴补齐当前组，**块稀疏注意力恰好等于普通因果注意力**（`select_compression_indices` 的 `complete_groups = query_counts // 4`、`group_budget = 2048/4 = 512`）。因此：

1. 第一阶段可以只实现"QSA = 2 KV head、head_dim 256 的普通因果注意力"，上下文限制在 2048，数值与真模型完全一致；可以直接拿现有 dense 因果 kernel 对照验证。
2. 第二阶段再做 indexer 打分 + top-k + 掩码注意力，把上下文放开到 128k/262k。

这大幅降低了"先跑起来"的风险，也让验证有了独立的数学 oracle（≤2048 时两套实现必须逐位一致）。

需要新增的能力：indexer 的 `linear_topk`（引擎已有路由器用的 top-k，可改造或复用）、压缩键平面（按组存储、带组内均值与组首 RoPE）、掩码注意力变体、以及 planner 对"每层 2048 key 上限"的容量估计。现有 `include/ninfer/ops/softmax_attention.h:118-131` 只接受连续 `[0, position]` 可见列，这是明确要改的接口。

### G5 RMSNorm 语义与 GDN 门（小）

- 文本侧所有 `Qwen4MoeTextRMSNorm` 权重零初始化、前向 `x*(1+w)`（`modeling_qwen4_moe.py:76-96`）；引擎的 `rmsnorm`/`rmsnorm_rope` 只做 `w*x`。两种做法：kernel 加单位偏移（精确、不改存储），或转换时把 `1+w` 折进权重（省 kernel，但 bf16 有 1ulp 精度损失）。建议前者，成本是一个模板参数。
- GDN 的输出归一化是 `Qwen4MoeTextRMSNormGated`：权重为 ones、无单位偏移，门控激活取自 `output_gate_type`，Qwen4 为 **sigmoid**（Qwen3.5 是 SiLU）。引擎 `include/ninfer/ops/gated_rmsnorm.h` 只有 SiLU 版本，需要加一个激活模式（或第二个 op），并让 artifact 记录该选择。

### G6 MTP（中）

Qwen4 的 MTP 与引擎现有实现结构不同（`load/mtp.cpp:8-12` vs 参考实现）：两个独立投影 `fc_embedding [2048,2048]`、`fc_hidden [2048,2048]`，两个 pre-norm，一个带 indexer 的 QSA 层（`mtp.layers.0.self_attn.indexer.*` 在 checkpoint 里存在），自带 HC mixer，输出 3 个 draft。落地顺序应放在 QSA/HC 之后，因为 MTP 层本身就是 QSA+MoE+HC 的组合。

### G7 1M 上下文（中，产品决策）

引擎当前容量由 artifact 的 `max_position_embeddings` 与 KV 页数共同决定（`startup.cpp:814-852`），已交付 262144。Qwen4 要 1M，需要：

- KV 预算：10 层 × 2 KV head × 256 维 = 1024 值/token/layer；BF16 20.5KB/token（1M=20.5GB）、FP8-row256 10.3KB（10.3GB）、INT8-G64 10.6KB。32GB 卡在 1M 时只剩 ~2GB 余量（q4 主干 19.3GB + PLE 0（主机）+ workspace 3GB），**必须 FP8/INT8 且偏紧**；sm_89 不支持 NVFP4（`src/ops/nvfp4_sm86_stubs.cpp:18,22` 直接抛 `requires an sm_120a GPU`）。
- QSA 稀疏 gather 的 KV 存储支持（`src/ops/kernel/sparse_attention_quant.cuh`、`sparse_attention_rot64.cuh`、`ops/wrapper/sparse_attention.cpp`）：**九档在 4080 SUPER 上全部接线**，其中 bf16、fp8、int8、rk8v4、rk4v4、rk4v4-e8、rk2v4-e8 已端到端核对（见下行）；nvfp4、k8v4 代码完整但受 sm_120a 门槛限制，`--kv-dtype` 会明确拒绝。旋转家族的根因已修：**V 必须在 H64 域内累加**——缓存行的 V 保持在旋转域（不再逐行反旋转），chunk 内的 V 先旋转再累加，结果在写回前统一旋转一次；早期版本把缓存行反旋转、chunk 行保持自然，导致两个域混加，>2048 token 时输出错误（2401 token：rk8v4/rk4v4 曾为 109780、E8 为 16）。
- 4080 SUPER（sm_89）端到端核对（同一提示词、贪心、`--no-cuda-graph`）：2401 token → 七档首 token 全为 **561**；3001 token → 全部 **561 3841**；6002 token（跨 6 个 prefill chunk，decode 走稀疏 gather）→ 七档完整 8-token 序列一致 `561 3841 13477 37550 33075 888 279 15217`；4082 token 与 2581 token 的 4-token 序列也完全一致。2041 token（纯稠密路径）只有 rk8v4 的前两个 token 出现近似并列翻转（16 13 → 随后回到 561 3841 …），int8/fp8/rk4v4/rk4v4-e8/rk2v4-e8 与 bf16 完全一致；这与 P3 记录的 bf16/fp32 近似并列翻转同类，属量化噪声而非接线错误。KV payload 随档位下降（bf16 20 KB/token → int8/fp8 10.3 KB → rk8v4 8 KB → rk4v4 5.4 KB → rk2v4-e8 4.2 KB），GQA 12/2 头配置下 6k token 约 160 MiB → 82.5 MiB。`rk4v4-e8`/`rk2v4-e8` 的 E8 圆柱码本参考 `UDPSendToFailed/ninfer-4090` 的 `feat/rtx-4090-sm89-native`（`e8_root_codec.cuh`），解码已接入 `sparse_attention_rot64.cuh`。
- 因此建议先交付 128k/262k，把 1M 作为后续项，并且需要"KV 溢出到主机"（已有 `HostKVExtentStore`，`program/storage/host_kv_store.h`，但 PCIe 带宽会主导长上下文解码）。

### G8 转换器（中）

- 源码名映射：`model.language_model.*`、`mtp.*`、`model.visual.*`（视觉同名可直接复用）；MoE 是 3D 融合张量 `[256,1024,2048]`/`[256,2048,512]`，转换器已有按元素偏移切分的先例（`qwen3_5.py:750-762`），但输出布局要拆成引擎的 per-expert 形式（`load/text.cpp:60-81`）。
- 新增角色：`ple/*`（128 个分片 + `layer_multipliers`/`offsets`/`vocab_sizes` 这几个 I64 小张量）、`hyper/*`（每层两个 HC 的 4 个张量 + 全局 mixer + MTP mixer）、`indexer/*`（`index_qk_proj`、两个 layernorm、压缩键相关）。
- 资源侧：写 `tokenizer.json`（改 `ignore_merges`）、`chat_template.jinja`（去 generation 标签）、`generation_config.json`、`preprocessor_config.json`。
- 上游 113GB 的流式读取没有问题（`tools/convert/sources/safetensors.py:115-155` 精确 range 读取、4 fd LRU、页缓存丢弃；`rows_per_chunk` 默认 512；写出超过 32GB 自动分卷 `writer.py:28,50-75`）。

### G9 tokenizer / 模板

见 §3。这一项工作量最小（半天到一天），但必须在第一版转换里就做对，否则所有 prompt 都偏。

---

## 5. 显存与上下文预算（32GB / 16GB）

| 组合 | 权重 | KV（1M / 262k / 128k） | workspace+激活 | 合计（1M / 262k） | 结论 |
|---|---|---|---|---|---|
| q4 主干 + PLE 主机 q4 + FP8 KV | 19.3GB | 10.3 / 2.7 / 1.3GB | ~3GB | 32.6 / 25.0GB | 1M 刚好越界，262k 舒适 |
| q4 主干 + PLE 主机 q8 + FP8 KV | 19.3GB | 10.3 | 3GB | 32.6 | 同上，主机侧 21.8GB |
| q5 主干 + PLE 主机 q5 + FP8 KV | 23.9GB | 10.3 | 3GB | 37.2 | 1M 不可行，128k 可行 |
| q8 主干 + PLE 主机 q8 + FP8 KV | 38.6GB | 10.3 | 3GB | 52 | 超出 32GB，不可行 |
| 16GB 卡 + q4 主干 | 19.3GB | — | — | 22.6 | 装不下，不支持 |

主机侧：PLE 41GB BF16 在 63.8GB 内存上偏紧（还要页缓存/系统），q8 21.8GB 或 q4 10.9GB 更现实；转换时 113GB BF16 源文件靠流式读取，不需要全量驻留。

---

## 6. 验证策略

没有 113GB 的显存/内存做 BF16 端到端对照，这是本模型最现实的验证约束。可行的分层：

1. **Op 级**：每个新算子（分组 RMSNorm、HC 混合/注入、PLE 哈希与 gather、indexer 打分、掩码注意力）用 naive FP32/FP64 oracle 对照，形状取真实值（2048/8192/256/128/4）。
2. **合成 checkpoint**：用参考实现随机初始化一个极小配置（如 4 层、hidden 64、4 专家、hc_count 4、ngram_size 3、小 PLE 词表），导出为同布局的张量，逐层比对隐藏态。这能覆盖 HC 流、PLE 哈希、QSA 选择逻辑，是唯一能"逐位"验证选路/掩码语义的办法。
3. **≤2048 dense 等价**：真实 checkpoint 在 ≤2048 上下文下，QSA 稀疏实现必须与 dense 因果实现逐位一致（见 G4 的捷径），直接用现成 kernel 做交叉验证。
4. **端到端定性**：q4 主干 + PLE 的真实权重，跑固定 prompt 集（中英、代码、工具调用、多轮思考），检查贪心解码的重复/语言混杂/工具 JSON 合法性；与同尺寸公开模型的输出做人工对照，不做数值断言。
5. **前端契约**：tokenizer/模板的 token id 对照测试应固化成本仓库的测试夹具（本次的 `tokcmp.py` / `chatcmp.py` 可作为起点，但要改成对固定期望 id 序列断言，避免依赖 Python 侧库）。

---

## 7. 分阶段建议

| 阶段 | 内容 | 产出 | 估算 |
|---|---|---|---|
| P0 骨架 | 架构注册、配置解析、转换器源码映射（先只导主干+视觉+MTP，不含 PLE）、tokenizer/模板资源 | 能加载、能做形状校验的 `.ninfer` | 3–5 人日 |
| P1 主干数值 | HC 四流残差、归一化 `(1+w)`、GDN 门 sigmoid、workspace/planner 宽度 | 40 层能前向，logits 形状正确 | 5–8 人日 |
| P2 PLE | 主机驻留表、哈希、gather、conv 状态、转换器分片 | 与参考实现逐层一致（合成 ckpt），真实权重能出连贯文本 | 6–10 人日 |
| P3 QSA（dense） | 2 KV/256 维因果注意力、indexer 张量就位但不用 | ≤2048 上下文数值与 dense 等价，可对话 | 4–6 人日 |
| P4 QSA（稀疏） | 压缩键平面、打分、top-k、掩码注意力、2048 key 预算 | 128k/262k 上下文 | 8–12 人日 |
| P5 MTP | 新结构、3 draft、与投机解码集成 | 投机加速可用 | 3–5 人日 |
| P6 1M | FP8/INT8 KV、主机溢出、容量规划 | 1M 能力（产品决策） | 3–5 人日 |

总计约 32–51 人日（单人；不含性能调优与回归维护）。P0–P2 是不可拆的最小可用链（缺任一项数值都错），P3 可并行。

---

## 8. 风险与需要拍板的点

1. **工程量集中在三个新部件，而不是"加一个模型"**。建议按 P0–P2 先做"能跑对 2k 上下文"，再决定是否投入 P4（长上下文）与 P5（投机）。
2. **sm_89 的 KV 格式受限**：FP8-row256 / INT8-G64 可用，NVFP4 与 K8V4 在 4080S 上直接抛错。1M 上下文在 32GB 上不可承诺。
3. **PLE 是否必须全量**：20.5B 表中有大量低频 trigram，理论上可以裁剪（按词频/按层），但这是模型语义变更，需要产品确认；不裁剪时主机带宽与内存是主要约束。
4. **`reasoning_effort` 参数集收缩**（`off/low/high/xhigh`）是对外契约变化，需要在 serving 文档与 schema 测试里同步。
5. **视觉塔**：张量名与几何都与 Qwen3.5 一致，预期零改动，但需用真实图像做一次 prefill 对照。
6. **Qwen4 的 `mtp`、`indexer_*`、`hc_*` 在 config 里都有默认值**，但 checkpoint 的取值与上游默认不同（例如 `hc_lowrank 256` vs 320、`ngram_vocab_size_base 10M` vs 20M），实现必须以 checkpoint 为准，不要以默认值做形状假设。

---

## 附录 A：config 与 Qwen3.5 的差异键

新增/不同：`architectures/model_type`（`qwen4_moe*`）、`hc_count/hc_lowrank`、`indexer_budget/indexer_compress_ratio/indexer_head_dim/indexer_kv_heads/indexer_n_heads`、`ple_*` 7 项、`output_gate_type`、`mtp.{hybrid,layer_types,num_hidden_layers,rope_theta,mtp_use_hidden_state_from_layer}`、`layer_types` 显式 40 项、`max_position_embeddings 1048576`、`tie_word_embeddings false`。
相同：`hidden_size 2048`、`num_attention_heads 16`、`num_key_value_heads 2`、`head_dim 256`、`partial_rotary_factor 0.25`、`mrope_section [11,11,10]`、`num_experts 256`、`num_experts_per_tok 8`、`moe_intermediate_size 512`、`vocab_size 248320`、GDN 五元组、视觉塔几何。

## 附录 B：本次分析产出的脚本与物料

- `out/qwen4-35b-a3b/`：`config.json`、`model.safetensors.index.json`、`generation_config.json`、tokenizer 资源、`tiktoken.model`、`compat_*`（tokenizer.json / chat_template.jinja / tokenizer_config.json）。
- `out/qwen4-35b-a3b/inspect_names.py`：按层归类 index 中的张量名；`read_header.py`：range 读取分片头；`probe_shapes.py`：抽查关键张量形状；`tokcmp.py`：tiktoken 与 compat tokenizer 的 id 对照；`chatcmp.py`：参考编码器与 Jinja 模板的文本/id 对照；`download.ps1`：ModelScope 分片下载。
- `D:\models\Qwen4-35B-A3B`：33 个 BF16 分片（下载中，约 113GB）。
- 参考实现：`D:\TMP\qwen4_modeling.py`、`D:\TMP\qwen4_cfg.py`、`D:\TMP\ts_masking.py`（`transformers` 主线的 `modeling_qwen4_moe.py` / `configuration_qwen4_moe.py` / `masking_utils.py`）。

## 9. P0 实施清单（骨架 + 位置容量语义）

### 9.1 位置容量与运行容量解耦

artifact 的 `max_position_embeddings` 是**模型的位置编码容量**（Qwen4 为 1048576），不是运行时的上下文预算；后者由 `EngineOptions::max_context`（serve 默认 8192，`--max-context` 覆盖）和 KV 容量规划决定。

P0 需要保证的不变量：

1. 转换器保留源模型的 `max_position_embeddings = 1048576`，不得按运行目标夹到 262144。
2. 启动检查只要求 `max_context ≤ max_position_embeddings`，并且 `kv_capacity ≥ max_context`；两者都不再引入别的耦合。
3. 服务端把实际生效的 `max_context` 如实报告为 `n_ctx`。

P0 动作：

- 转换器断言（`tools/convert/qwen4_moe.py` 已实现）。
- 启动测试：`ceiling=1048576` 的配置 + `max_context=262144` 能正常规划并报告 `n_ctx=262144`。
- 文档：`docs/cli.md`、`docs/serving.md`、`README.md` 说明"artifact 位置容量"与"运行时上下文"的区别。

禁止事项：

- 不把 262144 写死进 Qwen4 的 config 或 artifact。
- 不用位置容量分配 KV；KV 容量只看 `max_context`、并发与显存。

### 9.2 引擎落地文件

| 层 | 文件 | 改动 |
|---|---|---|
| 注册 | `src/models/registry.h:7`、`registry.cpp:8-27` | `Architecture::Qwen4Moe`；`Qwen4MoeForConditionalGeneration` / `qwen4_moe_text` → Qwen4 |
| 构建 | `src/models/CMakeLists.txt` | 引入 `qwen4_moe/{loading,frontend,execution,program}_sources.cmake` |
| 模型树 | `src/models/qwen4_moe/**` | 机械复制 `qwen3_5` 后改名，按 Qwen4 config 扩展 |
| config | `src/models/qwen4_moe/config.{h,cpp}` | 新键：`hc_count/hc_lowrank`、`indexer_*`（`index_group_size = indexer_compress_ratio`）、`ple.*`（1-based `ple_layer_ids` → 0-based，仅 linear 层）、`output_gate_type`、`mtp`；派生 `rmsnorm_unit_offset = true`、GDN 门 sigmoid；显式 40 项 `layer_types`；`max_position_embeddings = 1048576` |
| load | `load/{text,mtp}.cpp` | 绑定 `text/hyper/*`、每层 `attn_hyper/*`、`mlp_hyper/*`、`attention/indexer/*`、`ple/*`（128 个 host 分片 + 配置里的哈希表）、Qwen4 形态的 `mtp/*`；`input_norm/post_attention_norm/final_norm` 按存在性可选 |
| state/program | `program/**` | StateImage 继续只存 GDN conv/recurrent + continuation hidden；KV 页只给 10 个 full-attention 层 |
| 引擎实例 | `src/runtime/engine/model_instance.{h,cpp}`、`engine.cpp`、`engine_core.h` | `EngineCore<Instance>` 已泛型；新增 Qwen4 instance 与 generation/scoring 臂；`RetainedSessionSnapshot` 等会话类型经 `ModelContract` 暴露 |

新增张量命名（artifact 侧，已与转换器对齐）：

| 角色 | 名称 |
|---|---|
| 超连接（每层两处） | `text/layers/N/attn_hyper/{norm [8192], in_down [256,8192], in_up [8192,256], inject [4,8192]}`、`mlp_hyper/...` |
| 全局混合器 | `text/hyper/mixer/{norm [8192], in_down [256,8192], in_up [8192,256]}`（无 inject） |
| 索引器（10 个 full 层） | `text/layers/N/attention/indexer/{query [512,2048], key [128,2048], query_norm [128], key_norm [128]}` |
| PLE | `text/layers/N/ple/{key [8192,2048], value [2048,2048], norm_key [8192], norm_query [8192], norm_conv [8192], convolution [4,8192]}`、`text/layers/N/ple/embedding/shard_K`（128 个 `[1250028,128]`） |
| PLE 哈希表 | artifact config 的 `ple.hashing = {multipliers, offsets, vocab_sizes}`（artifact 无 64 位张量格式） |
| MTP | `mtp/fc_embedding [2048,2048]`、`mtp/fc_hidden [2048,2048]`、`mtp/embedding_norm [2048]`、`mtp/hidden_norm [8192]`、`mtp/hyper/mixer/*`、`mtp/layers/0/*`（QSA + MoE + 超连接，无 layer norm、无最终 norm） |

P0 进度：

- 已完成：`src/models/qwen4_moe/` 机械复制（109 个文件改动）并随 `build-4080s` 编译；架构注册；引擎双实例接线（`RuntimeTypes` 经 `ModelContract` 暴露会话类型、`construct_model` 按 artifact 架构分派、`Engine::Impl` 的 Qwen4 generation/scoring 臂、`PreparedPrompt` 双类型 variant）；Qwen4 配置解析（HC/indexer/PLE/门控字段与几何校验）；转换器 `tools/convert/qwen4_moe.py` 与 `builders.py` 分派；前端资源落盘（`ignore_merges=false`、去 `{% generation %}`）；`tools/convert/test_qwen4_moe.py` 3 例通过；对真实 113GB 检查点做元数据级校验：33060 个角色全部按名/形状命中；`ninfer_qwen4_config_test` 通过（含 `max_position_embeddings=1048576` 不被夹断的断言）；超连接接线（宽残差 8192、入口 `repeat_streams`、每层 attn→inject→mlp→inject、末尾一次 `text/hyper/mixer` 收敛到 2048）与 5 个新 op 的 FP64 oracle 测试通过。
- 进行中：真实产物加载冒烟（`out/qwen4_35b_a3b_q4e_q8.ninfer` 已生成（单文件）；前两轮暴露的 `text config` 未知成员 `mtp`、以及"直接绑定的 1 维张量被配方量化成 q8"两个问题已修复）；PLE 的 128 个 host 分片与 host gather（P2b）。

### 9.3 转换器

- 新模块 `tools/convert/qwen4_moe.py`（`builders.py` 按 `architectures[0]` 分派），与 `qwen3_5.py` 共享 `_Builder` 的 `add`/`matrix_source`/前缀重映射。
- `text_config()` 归一化：MRoPE 校验、HC/indexer/MoE 几何、`ple_layer_ids` 1-based→0-based、`output_gate_type`。
- 融合专家按元素偏移切分（与 `qwen3_5.py:750-762` 同一手法）；PLE 128 分片用 `add(..., direct="bf16")` 直写，超出 32GB 由 writer 自动分 part。
- 配方 `qwen4_35b_a3b`（`official_recipes.py`）：路由专家 q4（34/38/39 层 down 用 q6，其余 q5）、稠密/indexer/shared q8、PLE 表 q8、head q6、embedding q8、超连接与 PLE 投影 bf16。
- 测试：`tests/convert/test_qwen4_moe.py` 用合成小检查点覆盖 config 归一化、非法 PLE 层、角色映射/形状、卷积转置、哈希表解码。

### 9.4 前端

- `tokenizer.json`：由 `tokenizer-compat/tokenizer.json` 改写 `ignore_merges=false`；正文分词与 `tiktoken.model` 逐 token 一致（31 条语料 + 两份 README 实测 0 差异）。
- `chat_template.jinja`：删掉 `{% generation %}`/`{% endgeneration %}` 两行；工具 JSON 顺序差异只影响 `tools` 场景的 token id（P4 一起处理）。
- `reasoning_effort`：模板取值 `{xhigh,high,low,off}`，C++ 侧把 `none→off`、`minimal/medium→low`、`xhigh/max→xhigh`。
- 资源：`generation_config.json`、`preprocessor_config.json`、`video_preprocessor_config.json` 原样复制。

### 9.5 验收

- `cmake --build build-4080s -j`：通过。
- `pytest tests/convert/test_qwen4_moe.py`：3 passed。
- `build-dev` 的 `ninfer_qwen4_config_test`：打印 `ok`、退出码 0（沙箱内运行需把 `TEMP`/`TMP` 指到工作区）。
- 真实产物加载冒烟：`ninfer.exe out/qwen4_35b_a3b_q4e_q8.ninfer --prompt hello --max-context 256 --max-new 1 --greedy` 应越过权重加载与前端初始化，进入尚未实现的数值路径时给出明确错误，而不是形状/绑定错误。
- 位置容量测试：`max_context=262144` 与 artifact 的 1048576 并存。

## 10. 参考 llama.cpp：只把注意力放显存的做法

### 10.1 它实际怎么做

llama.cpp 没有名为"只放注意力"的开关；它由 `common/fit.cpp` 的自动放置阶梯实现（`--fit` 默认开，`common/arg.cpp:2876`）：

- `LAYER_FRACTION_ATTN`：只剩注意力（`ffn_*` 全部下沉），是最后手段；
- `LAYER_FRACTION_UP`：注意力 + up；
- `LAYER_FRACTION_GATE`：注意力 + up + gate；
- `LAYER_FRACTION_MOE`：除稀疏专家外全放 GPU（`blk\.\d+\.ffn_(up|down|gate_up|gate)_(ch|)exps`）。

自动放置先缩 `n_ctx`，再从后往前逐层放稠密部分；第一个放不下的层用它自己的 fraction 溢出，之后统一按 MOE 溢出（`fit.cpp:615-682`），最后阶段用 UP→GATE→ATTN 尝试把更多层拉回 GPU（`fit.cpp:922-949`）。显式开关是另一条路：`-ot/--override-tensor`、`-cmoe/--cpu-moe`（所有专家在 CPU）、`-ncmoe/--n-cpu-moe N`（前 N 层专家在 CPU）、`-ncffn`，以及 `--moe-cache-mib` 的专家热缓存。Qwen4 的张量名与这些正则匹配（专家 `ffn_*_exps`，共享专家 `ffn_*_shexp`），所以 `-cmoe` 会恰好只下沉 256 专家。

### 10.2 为什么"只放注意力"能工作

关键不是"注意力层小"，而是**主机上的权重由 CPU 直接计算**：llama.cpp 的 CPU backend 就地读系统内存做 `mul_mat`，每 token 只按路由读 1.0B 参数（q4 ≈ 534MB），DDR5-6000 双通道约 10ms/token。GPU 侧只保留注意力、KV、共享专家和路由，所以 262k 上下文也放得下。

NInfer 是单 GPU 引擎，没有 CPU 计算后端。等价的省显存手段只能是**主机驻留 + 每 token 上传需要的切片**：同样 534MB/token，PCIe 4.0 x16 ≈ 21ms/token，约 45 tok/s 上限，比 llama.cpp 慢一倍，但仍可用。

注意 llama.cpp 的另一个事实：KV 可以留在 GPU 而权重在 CPU，因为注意力在 GPU 上执行；这正是 NInfer 可以照搬的边界——**KV 与注意力常驻，专家按需**。

### 10.3 热专家缓存（PR #27861 的实测）

`--moe-cache-mib` 为 CPU 驻留的专家保留一块 GPU 缓存（按层分组、每 GPU 一份），用 CRF/ClassLRU 策略管理（`src/llama-moe-cache.cpp`）。命中直接走缓存张量；未命中由 CPU 算、GPU 侧用零权重哑槽参与 `mul_mat_id`，worker 线程异步上传。

Qwen3.8-Flash-Next（512 专家、10 路由/层、28 层专家在主机、2×3090 + 双 Xeon）实测：

- 静态倾斜很小：top-32 热表只覆盖留出集 10%（均匀是 6.2%）；
- 时间局部性很强：每层 LRU-64 命中 67%、LRU-128 命中 81%；
- 48 槽/层（≈4.1GiB）时 decode 从 18.4 提到 24.2 tok/s（+31%），每步约 2 次上传/层；异步上传是收益成立的前提。

对 NInfer 的换算：534MB/token 的扫描降到 ~160MB/token（70% 命中）时约 7ms，接近 llama.cpp 的 CPU 计算水平；128 槽时 <5ms。

### 10.4 可借鉴与不可照搬

可借鉴：

- 预算优先级：KV/状态 > 注意力+共享 > 专家。
- 主机驻留的通用设施：`Residency::Host`（`src/artifact/binder.h:13`、`binder.cpp:35-63`）+ `src/core/host_kv_arena.h` 的页式主机内存，PLE 的 128 分片（§4 G3）与专家可以共用。
- 每层固定槽位 + 每 token 切片的 H2D + 异步双缓冲 + 槽表，验收指标是命中率、上传字节、decode tok/s。

不可照搬：

- CPU 计算、mmap、磁盘流式（那是另一个产品的取舍）。
- 就地计算：NInfer 只能上传，45 tok/s 的 PCIe 上限要写进预期。
- 把"注意力层"当独立可搬单元：注意力与 KV 必须同设备（llama.cpp 自己也如此，`llama-model.cpp:550`）。

### 10.5 最小设计

1. host 权重 arena（大块分配、页对齐、按需 `Upload` 切片），专家与 PLE 共用。
2. 每层 `K_slots` 个专家槽的设备 slab；每 token 由路由器 top-8 生成 (expert, slot) 表，未命中把 1.67MB 的 q4 三矩阵切片异步拷入；`mul_mat_id` 读槽表。
3. 槽表用 int32（artifact 支持 int32 直接参数）。
4. 验收：命中率、上传字节、decode tok/s；只在 16GB 目标启用。

### 10.6 对本项目 32GB / 16GB 的意义

| 放置 | 权重 | KV（1M / 262k / 128k） | 工作区 | 合计 | 适用 |
|---|---|---|---|---|---|
| 全 q4 主干 + PLE 主机 | 18.6GB | 10.3 / 2.7 / 1.3GB | ~3GB | 31.9 / 24.3 / 22.9GB | 32GB 1M 很紧，262k 舒适 |
| q4 专家主机 + q8 稠密 + 48 槽 | 3.5GB | 10.3 / 2.7 / 1.3GB | ~3GB + 3.2GB | 20.0 / 12.4 / 11.0GB | 24GB 可 1M；16GB 可 262k |

主机内存：专家 q4 需 ~28.4GB，PLE q4 再 ~10.9GB，本机 63.8GB 够用。结论不变：P7 是 16GB 产品线的能力，不是 32GB 上跑 Qwen4 的前提；32GB 默认不启用。

### 10.7 建议

- 不在引擎里引入 CPU 计算、mmap 或磁盘流式。
- P0 先建 host arena + gather 设施（PLE 先落地），接口按"专家热缓存可复用"设计。
- 顺序照 llama.cpp：先定上下文与 KV（§9.1），再定专家放置。
- 是否把"专家 host 驻留 + 热缓存"做成 P7 产品能力：已确认列入路线图，面向 16GB 产品线；当前**暂停**，实施计划与探索记录见 §10.8。

### 10.8 P7 实施计划与探索记录（2026-12-06，暂停待做）

按用户要求暂停，但把可行性评估、已确认的事实、分阶段计划和验证口径全部记录在此，后续可直接接续（§10.5 的最小设计仍然有效）。

**结论**：机制可行——"专家常驻主机 + 设备槽 + 按需上传"在现有 `Residency::Host` 通路上就能搭起来；真正难的是 MoE 内核按常驻权重特化，以及 PCIe 传输预算。粗估 MVP（16GB 卡、单请求解码）1–2 天，可用版（预取 + 热缓存 + 预填充流式）再 2–4 天，收尾 2–3 天。

**已确认的事实（本次适配过程中验证过）**

- 主机驻留通路已跑通，不是纸面设计：`artifact::Residency::Host`（`src/artifact/binder.h:13`、`binder.cpp:35-63`）→ `MaterializedArtifact::host_parent` → `native_weight`（`src/core/weight_view.cpp:271`）；PLE 的 21.76 GB 表就是这样常驻主机的，每个 token 在主机上解码 q8 行再 H2D（`src/models/qwen4_moe/execution/ple_gather.cpp`），设备端只放 `[2048, T]` 的 embedding。
- 专家在制品里的存储形态：转换器按层把 256 个专家打包成**每层两个对象**——`gate_up` 为 `[262144, 2048]`（256 × 2×512 行）q4_g64，`down` 为 `[131072, 2048]` q5_g64（layer 34/38/39 的 down 是 q6）；每层约 461 MB，40 层合计约 **18.4 GB**；单个专家约 **1.8 MB**（gate_up 1.12 MB + down 0.69 MB）。
- 融合 bank 的特化点决定了不能直接复用：`src/ops/weight_input.cpp:269-285` 对专家 q8/q4 只接受固定 geometry（n=1024/2048/4096…、专家 `<256, 2×512, 2048>` 等），`:296-301` 固定 `router bf16 + shared q8 + down q8 + (gate q4 & down q5/q6)` 组合；`src/ops/linear/q8/q8_dispatch.cpp` 与 `bf16_dispatch.cpp` 的 schedule 表按 `(n, k)` 静态选择。槽位权重每层/每 token 变化，这些 bank 用不上。
- 用户决策：不做 2-bit 低比特替代方案，坚持"专家 host 驻留 + 设备热缓存"（原方案）。

**难点分解**

1. **动态权重**：专家指针随时变化；单专家矩阵很瘦（`1×2048×512`），通用 `ops::linear` 的效率会明显低于融合 bank。MVP 先走 general 路径，后续再考虑"每槽固定形状的小 bank"。
2. **传输预算**（本机 PCIe 4.0 x16，保守按 12 GB/s 估）：
   - 解码 batch=1：每层最多 8 个不同专家 ≈ 14.5 MB → 40 层 ≈ **580 MB/token** → ≈48 ms/token（约 20 tok/s），此时几乎全被拷贝时间占据；若有 8–10 GB 热缓存、命中率 70 %，则 ≈174 MB/token ≈ 14.5 ms（40+ tok/s）。
   - 预填充：1k-token chunk 基本命中全部 256 专家，每层 461 MB、整块 ≈ **18.4 GB** → ≈1.5 s/chunk，prefill 会从 2.8k 降到 **约 650–700 tok/s**。
3. **调度与共存**：路由 → 选槽 → 异步 H2D（双缓冲）→ 计算；预填充与 8 路并发解码的专家集合不同（最坏 64 专家/层）；还要与 PLE staging、QSA 稀疏注意力、投机解码共存（PLE 已因此禁用 CUDA Graph）。
4. **显存预算**：16 GB 卡上 KV 262k（bf16）也要约 2.7 GB（§10.6 表），要和专家槽共享；槽 48 个/层 ≈87 MB。

**分阶段计划**

| 阶段 | 内容 | 估计 | 验收 |
|---|---|---|---|
| P7.0 探针 | 独立小程序：pinned host→device 实测带宽；单层"top-8 专家 → 上传 14.5 MB → generic GEMM"耗时拆解 | 0.5 天 | 数字可复现（±10 %），产出表格 |
| P7.1 MVP | decode batch=1 逐层流式；`--expert-host`（等价 llama.cpp 的 `-cmoe`）；dense/共享专家常驻，只流式 routed experts；48 槽/层 slab | 1–2 天 | 16 GB 卡能跑 35B；贪心输出与常驻路径逐 token 一致；tok/s 入文档 |
| P7.2 可用 | 双缓冲预取（层间重叠）、专家热缓存（LRU/LFU，`--expert-cache-mb`）、预填充整层流式 + chunk 分块、launcher 16 GB 预设 | 2–4 天 | 命中率/上传字节/吞吐三张表；1k prompt 端到端可用 |
| P7.3 收尾 | QSA/PLE/投机解码交互、8 路并发（专家并集）、27B 四产物 + Qwen4 常驻回归、文档与性能页 | 2–3 天 | 回归全绿；§10.6 预算表换成实测 |

**设计草案（MVP）**

- 主机 arena：复用 PLE 的 host 绑定机制，但专家需要"可上传切片"而非只读整表——在 `WeightView` 的 host 指针上直接 `cudaMemcpyAsync` 到设备槽（页对齐）。
- 设备槽：每层 `K_slots` 个 q4/q5 slab（按格式分池），槽表 int32（expert → slot），未命中先上传；淘汰用 clock/LRU。槽描述符按槽固定 `(n, k)`，避免每次重建 kernel 参数。
- MoE 计算：`moe_ffn_dynamic(hidden, slot_table, …)`：gate_up 用 generic q4 GEMM（按槽指针 + int32 槽表），SiLU×gate，down 用 generic q5；router 与 shared expert 常驻不变。
- 预取：在计算第 L 层 FFN 之前对 L+1 层发 `cudaMemcpyAsync` 到第二组槽；事件/流同步；解码每轮一次。
- 预填充走"整层上传 + 现有 bank"更划算（每层 461 MB），decode 走槽表；两者共用 slab。
- 开关：`--expert-host` / `--expert-cache-mb`；默认关闭，只在 16 GB 档 launcher 预设开启。

**验证口径**

- 正确性：同一贪心 prompt，P7 与常驻路径 token 序列一致（≤2048 稠密与 >2048 稀疏各抽样 32/128 token）。
- 性能：host→device 实测带宽、每层上传字节、热缓存命中率、decode/prefill tok/s；与 §10.6 预算表对照。
- 回归：27B 四个产物（`qwen3_8_27b_a8`、`dflash2`、`dspine`、`GSQ-RCO`）+ Qwen4 常驻路径；P7 关闭时不得改变现有行为；`ninfer_*_test` 全绿。
- 边界：host 内存不足、槽不足（强制淘汰）、batch>1、投机解码同时开启。

**风险与开放问题**

- 本机 PCIe 实测带宽若低于 8 GB/s，解码会掉到 10 tok/s 量级，需要重新评估产品价值。
- Windows pinned memory / WDDM 的拷贝开销；大块 `cudaHostRegister` 还是逐层 pinned。
- 通用 q4/q5 单专家 GEMM 可能只有 bank 的 1/3–1/2；"每槽固定形状 bank"是后续优化点。
- 8 路并发时专家并集膨胀（最多 64 专家/层），预算要按最坏情况算。
- 16 GB 上 KV 262k 需 2.7 GB；是否要 KV 量化腾出槽空间，属独立议题。
- 与 PLE（已 eager）、QSA 稀疏（>2048）同时启用时的显存/时序需要一起测。

## 11. 实施进展（P0 / P2 / P2b / P3）

本节记录当前分支已落地的事实，作为 §9 清单的实际状态补充。

### 11.1 P0：加载与容量语义（已完成）

- `out/qwen4_35b_a3b_q4e_q8.ninfer`（单文件 44.58 GB，1318 个对象）可加载：20.0 GiB 权重 4.5s（~4.5 GiB/s），前 27 token 在 ~100ms 内完成。
- `tests/models/qwen4_moe/test_config.cpp`（`ninfer_qwen4_config_test`）覆盖 `max_position_embeddings=1048576` 不被运行容量裁剪、HC/QSA/PLE 拓扑、sigmoid gate、PLE 哈希表与负例。
- 修复的 P0 缺陷：null normalizer；`text_config.mtp` 宽松成员；`Use` 缺失（`text/hyper/mixer/in_down` 等）；Qwen4 无 `text/final_norm` 时 collapse 走拷贝；Qwen4 特殊 token `` 导致 thinking control 自检失败（改为只要求开头标记精确）；q8/bf16 dispatch 无匹配形状时的通用回退；GDN sigmoid 输出 gate（`gated_rmsnorm` + `GatedSigmoid` 尾处理）。
- P0 加载失败信息的定位方法：给 `src/models/qwen4_moe/model.cpp` 的 Use 报错加上参数名与 uses 计数。

### 11.2 P2/P2b：HyperConnection 与 PLE（已完成）

- 新算子：`mul_scalar`、`scaled_sigmoid`、`hyper_mix`、`hyper_inject`、`repeat_streams`、`ple_gate`、`ple_scale`、`ple_conv`、`ple_conv_state_update`；全部有 FP64/FP32 oracle 测试（`ninfer_hyper_test` 输出 `OK hyper`，`ninfer_ple_math_test` 输出 `OK ple`）。
- PLE 语义（对齐 HF）：`gate = (Σ key·query)/sqrt(hidden)`，`|gate|.clamp_min(1e-6).sqrt() * sign(gate)`；`gated = sigmoid(gate)*value`；`out = gated + silu(conv(norm_conv(gated), dilation=3, kernel=4))`；conv state 长度 9。
- PLE 表常驻主机：`plex` 的 128 个 q8 分片（`[1250028,128]`，q8_g32_fp16/row_split_k128_v1）通过 `Residency::Host` 绑定，`row = head_offsets[band] + hash`、`shard = row / shard_rows`、`row_in_shard = row % shard_rows`，主机解码 q8 组后 H2D 到 `[2048,T]`。
- 接线：`run_layers` 的 hyper 分支在层首调用 `ple_inject`（PLE 作用在 8192 宽 residual 上）；`norm_key/norm_query/norm_conv` 按 2048 一组做分组 RMSNorm。
- PLE 需要逐轮 host 计算，无法放进 CUDA Graph：`planning/startup.cpp` 对 PLE 模型禁用图（`allowance 0 B`），decode 走 eager；`batch > 1` 的 decode 显式报错（待批量 staging）。
- 已知待办：decode 的 round-input staging 仍由 Program 在每轮前完成（当前单请求可用），批量路径未实现；PLE 的 conv state 由执行层私有 `PleRuntime` 持有。

### 11.3 P3：数值等价性（tiny 夹具已闭环）

- 建立 tiny2 差分夹具：`out/qwen4-35b-a3b/tiny2` 用真实 config 但随机权重、hidden 2048、2 层（GDN + full）、256 专家 top-8、PLE 落 layer 0，字典保持 248320 以复用真实 tokenizer；参考实现为 transformers 5.26 的 `Qwen4MoeForConditionalGeneration`（fp32 CPU，`use_kernels=False`）。
- 对比口径：同一 prompt（raw 模板，5 个 token）最后一个位置的 logits，去均值余弦；逐层残差对比用 `model.language_model.layers[i]` 输出。
- 定位并修复的三处接线错误（均属 PLE/布局层）：
  1. `ple_gather_host` 把 staged 缓冲区写成 band 主序，而 `PlePlan::embedding` 是 token 主序（`t*width + d`）；
  2. `ple_scale` 的 `value` 下标仍按 channel 主序（`d*tokens + t`），改为 token 主序；
  3. `ple_conv` 的抽头方向：参考 `causal_conv1d_fn(padding=(K-1)*dilation)` 在因果裁剪后等价于 `x[t-(K-1-k)*dilation]`，且 conv 权重按 `[kernel, channels]` 存储（artifact `[4,8192]`）。
- 当前一致性（q8 产物 vs fp32 参考）：`ple/key|keyn|queryn|value|gated|normed|out` 余弦 1.0000，layer0/layer1 残差余弦 0.9999–1.0000，最终 logits 余弦 **0.9998**、标准差 0.4469 vs 0.4449；greedy 首 token 与参考一致（190906）。
- 第二个 token 起出现分歧的原因已确认是 bf16 logits 量化并列：参考 fp32 的 top1/top2 间距仅 0.0083，小于 bf16 在 1.9 处的 ulp（0.0078），引擎 logits 两者同值，argmax 取较小 id——属数值精度而非接线错误。
- 长上下文（跨 prefill chunk、≤2048 仍走 dense 因果注意力）：1110 token 的 prompt（1024 + 86 两个 chunk）对参考 fp32 的最终 logits 余弦 **0.99982**、标准差 0.44641 vs 0.44645、top-5 完全相同、argmax 一致（198202）。跨 chunk 的 rope 位置、KV 追加、PLE conv 状态与历史哈希均正确。
- 该长 prompt 首次运行暴露真实缺陷：`qwen4_moe` 的 workspace 规划从未为 HyperConnection/PLE 预留 scratch（`execution/text.cpp` 的 `hyper_scratch`、`wide_a/wide_b/sublayer`、`ple_inject` 的 8 块中间量），运行时从 arena 现分配，T≥640 即 `bad allocation`。已在 `program/planning/startup.cpp` 的 `target_body` 中按运行时顺序规划（`workspace::hyper_roots` 常驻、`workspace::ple_scratch` 逐层 scope）。
- 仍待做：>2048 触发 QSA/indexer 的稀疏等价性、真实 35B 产物与参考输出的对话抽样对比。

### 11.4 当前验证状态

- `build-4080s`、`build-dev` 全绿；`ninfer_ple_math_test`（`OK ple`）、`ninfer_hyper_test`（`OK hyper`）、`ninfer_qwen4_config_test`（`ok`）、`ninfer_indexer_ops_test`（`OK indexer`）、`ninfer_qwen3_5_frontend_test`、`ninfer_decode_graph_test` 全部 exit 0。
- 差分用的临时 dump/开关（`NINFER_DUMP_LAYERS`/`NINFER_DUMP_LOGITS`/`NINFER_DUMP_DECODE`/`NINFER_TRACE_*`/`NINFER_SKIP_PLE`/`NINFER_PLE_DEBUG`）已从源码移除；P4 调试期间又重新加回了 `NINFER_DUMP_LOGITS`，P4 收尾时必须再次删除。

### 11.5 P4：QSA/indexer（已完成）

参考 `D:\TMP\qwen4_modeling.py` 与 `transformers.masking_utils`：

- indexer 输入是**归一化前**的 hidden；`index_qk_proj`（`[640,2048]`）拆成 q（`indexer_n_heads=4` × 128）与 k（`indexer_kv_heads=1` × 128）。
- q：`q_layernorm`（unit-offset RMSNorm，head_dim）后做 rope；cos/sin 取 group 起始位置的（`apply_rotary_pos_emb(..., unsqueeze_dim=2)`）。
- k 压缩：pool 为 `indexer_compress_ratio=4` 个 token；每 pool 取 `k`、`cos`、`sin` 的**均值** → `k_layernorm` → 用 pool 起始 token 的 cos/sin 做 rope。不足 4 的尾部由 cache 的 tail 跨步保留（编码增量与 decode 一致）。
- 打分：`scores = relu(q·kᵀ).sum(heads) / sqrt(128)`，即每 pool 一个分数。
- 选择：`group_budget = budget/group_size = 2048/4 = 512`，只从**完整** pool 里取 top-512，展平成 2048 个逻辑 token index，再补上未完成的 tail（`group_size-1` 个，超出预算），其余用 `-1` 填充；mask 只保留这些物理 KV 位置（casuality 已由索引保证，不再叠加 dense causal mask）。
- ≤2048 时 `complete_groups ≤ 512 == group_budget`，选择退化为全选，因此 P3 用 dense causal 已验证的结论与参考一致；>2048 必须实现上面的稀疏路径。
- 引擎侧缺口：没有稀疏选择注意力算子（`include/ninfer/ops/softmax_attention.h` 只有 dense causal / cached / context）；需要新增（a）pool padding+mean 与 group-skip 的压缩态（bf16 kv + fp32 状态）、(b) 每 query 的 top-k（k ≤ 512，全 1M 上下文下候选 262144 个 pool）、(c) 以 index 列表为输入的 gather-attention。indexer 的 `query/key` 权重已绑定。

算子层已落地（`include/ninfer/ops/indexer.h`，`src/ops/{kernel,launcher,wrapper}/indexer*`，`tests/ops/test_indexer.cpp`）：

- `indexer_cos_sin(positions, theta, rotary, cos, sin)`：`cos/sin` 为 `[rotary, T]` FP32、两半重复。
- `indexer_copy_columns`、`indexer_group_mean`（pool 均值）、`indexer_rope_apply`（partial rotary，非旋转位拷贝）。
- `indexer_scores(q, k, scores, heads, head_dim, scale)`：`relu(Σ_heads q·k)·scale`，`[groups, T]` FP32。
- `indexer_topk(scores, k, selection)`：每 query 取 top-k pool（`k ≤ 1024`，插入排序，稳定 tie-break），`[k, T]` I32。
- `indexer_group_mean_f32`：cos/sin 表的 FP32 pool 均值。
- `indexer_norm_rope(x, weight, cos, sin, heads, rotary, eps, out)`：逐 head 的 unit-offset RMSNorm + partial rope（indexer 的 q/k 都用它）。
- `indexer_topk_masked(scores, positions, ratio, k, selection)`：只在实际位置已完成（`p*ratio+ratio-1 ≤ position`）的 pool 里选 top-k，`-1` 填充，对应参考的 `complete_groups` 语义。
- 全部按 **token-major**（`token*channels+channel`）布局；`ninfer_indexer_ops_test` 以 FP64 oracle 覆盖 9 个算子并通过（`OK indexer`）。

模型接线待做，按以下顺序：

1. `SequenceState::indexer` 持有压缩 key 缓存（`[head_dim, T/ratio]` bf16）与跨 chunk 的 tail（≤3 token 的 `(k, cos, sin)`），prefill 每 chunk 增量压缩；`indexer_copy_columns` 负责把 chunk 内 key 拷进缓存并保留 tail。
2. 每个 full-attention 层：`linear` 得到 `qk`（`[640,T]`），拆 q/k → `q_layernorm`/`k_layernorm`（unit offset）→ `indexer_rope_apply` → `indexer_scores` → `indexer_topk` → 展平成物理 token 索引（tail 追加 + `-1` 填充）。
3. 稀疏注意力：新增 gather 版本（按 `selection[rank,t]` 取 K/V 行做 score/softmax/reduce；`-1` 行权重为 0），先在 4096-token tiny2 上对 HF 参考验证，再切 35B。
4. ~~移除 P4 期间临时加回的 `NINFER_DUMP_LOGITS`。~~（已于 P4 收尾完成：`NINFER_DUMP_*`/`NINFER_FORCE_*`/`NINFER_PROBE_SPARSE` 与 `sparse_probe.h` 全部删除，清理后 4096-token 稀疏仍是 cosine 0.9998、argmax 172564。）
- **selection 接线（2026-12-06）**：`execution/indexer.{h,cpp}`（`linear` + `indexer_cos_sin`/`indexer_norm_rope`/`indexer_group_mean`/`indexer_group_first`/`indexer_scores`/`indexer_topk_masked`/`indexer_selection`）在 prefill 的每个 full-attention 层调用；`SequenceState::indexer`、`PrefillContext::indexer`、`TextContext::set_indexer_sequence` 串起跨 chunk 的压缩键 cache 与 tail。dense attention 仍用于 ≤2048；gather 稀疏注意力待数值对齐后接入。
- **数值差异定位（48-token，tiny2）**：engine `cos` 表与参考逐元素一致（cos=1.0000001）；k 范数一致（11.316 vs 11.314）但 cos≈0.83；**Q 投影（`linear(mixed, attention/indexer/query)`）完全对不上**（std 0.030 vs 参考 0.370，cos≈0）；同一 q8 权重从 artifact 反量化后与 HF fp32 cos=1.000。`attention/key`（n=128,k=2048,t=48）基本正确而 `attention/query`（n=512,k=2048,t=48）失败，**怀疑 q8 GEMM 在 n=512/k=2048/t=48 有形状覆盖缺口**；下一步给 `tests/ops` 增加该形状的独立 oracle 用例。
- 临时调试（P4 收尾前删除）：`execution/indexer.cpp` 的 `NINFER_DUMP_SCORES` 下 `q_raw.bin`/`mixed_in.bin`/`wdbg.bin`；`text.cpp` 的 `NINFER_DUMP_SELECTION`。
- **2026-12-06 复核**：`tests/ops/linear/test_q8_a16.cpp` 增加 `n=512,k=2048` 几何并全绿（`OK Q8_A16 Linear`），排除 q8 GEMM 形状缺口；此前 indexer 的 Q 投影异常实为调试代码漏掉了 `ops::linear` 调用（已修复）。engine 的 indexer rope 公式经逐元素复核为 `rotate_half` 前 32 对（`out[:32]=x[:32]·cos−x[32:64]·sin`），与 engine 输出 cos=1.0000。当前剩余差异：engine 的 pre-norm Q 方向与参考 pre-rope Q 仅 0.68、范数 4.2 vs 11.3，说明 **engine 传给 indexer 的 hidden 与参考的 mixer 输出不一致**（或参考记录的是归一化后的 q）；下一步给参考脚本加 indexer 输入的捕获并与 engine 的 `mixed_in` 逐元素比较。

- **selection 端到端验证（2026-12-06）**：1024-token 单 chunk 与 1110-token 跨 chunk（1024+86）的 indexer `scores`/`selection` 与 HF 参考逐元素一致（scores cosine 0.99988 / 0.99989；selection 1024/1024、86/86 行全等，含 tail 规则与 `-1` 填充）。此前 0.867 的偏差来自 dump 缺少 `cudaDeviceSynchronize()` 的竞态读数（读到了 scores 写入前的旧缓冲区），不是算法问题；`mixed_in`、`query`、压缩 `key` 均已单独对齐（cos 0.9999–1.0）。剩余 P4 工作：把 `selection` 接入 gather 式稀疏注意力（>2048 token 时替换 dense causal），并在 4096-token tiny2 上做最终等价验证。

- **P4 完成（2026-12-06）**：gather 稀疏注意力算子 `ops::sparse_attention` + `ops::kv_cache_append`（`include/ninfer/ops/sparse_attention.h`、`src/ops/{kernel,launcher,wrapper}/sparse_attention*`、`tests/ops/test_sparse_attention.cpp`）接入 `attn_mix`：`groups > budget/ratio` 时按 indexer 选出的绝对 KV 位置做 softmax 聚合并跳过 `-1`，≤2048 仍走 dense。tiny2 与 HF 参考的最终等价：
  - 2052 token（第三 chunk 4 token，首次触发稀疏）：logits cosine **0.99984**，argmax 234888 一致；
  - 3072 token（第三 chunk 1024 token）：**0.9998**，argmax 234888 一致；
  - 4096 token：**0.9998**，argmax **172564** 与参考一致。
- **关键根因（V 平面精度）**：`KvCacheStorage::BFloat16` 下 KV cache 的 K 平面是 **bf16**、V 平面是 **fp16**（`src/core/paged_kv_storage.h:66-70` 的 `{BF16, …, {FP16, …}}`）。稀疏路径最初把 V 也按 bf16 读写，导致 dense chunk 写入的 V 行被以 bf16 解释（值域/尾数为 fp16 的位型），稀疏注意力输出退化为近似均匀平均（|a|≈1 vs dense ≈10），dense/稀疏混合时 cosine 掉到 0.27–0.71；把 append 改为 `__float2half_rn`、读取改为 `__half2float` 并让 wrapper 校验 `k_pages=BF16 / v_pages=FP16` 后全部通过。全稀疏（`NINFER_FORCE_SPARSE`）路径此前正常，正是因为读写两侧同为 bf16 误用而互相自洽。


## 11.6 P5（MTP）现状

MTP 已在 35B 制品上打通：`--spec mtp` 能加载 `mtp/*` 绑定、规划 stem 工作区、在验证批次上跑 Qwen4 stem（`hidden_norm(8192) → hyper mixer → fc_hidden` + `embedding_norm → fc_embedding`）、在草稿批次上跑 MTP 层（自己的 attn/mlp hyper 连接 + QSA + MoE，末尾 `mtp/hyper/mixer` collapse、无 final norm），并为验证批次做 PLE staging（batch=1）。

现状：**草稿接受率为 0**（k=1 与 k=4 都是 0/14、0/18），而生成文本与非投机一致——说明验证路径本身不改变目标采样，但 MTP 头给出的草稿 token 与目标下一个 token 不一致。已排除：stem 的宽残差路径（用 collapse 后的 hidden 直接过 `fc_hidden` 的变体同样 0%）、MTP 投影（四行路径）、输入嵌入、验证/PLE staging。剩余可疑点集中在 MTP 层的注意力掩码/位置、MoE 路由或 proposal 头。参考实现（`D:\TMP\qwen4_modeling.py`）不含 MTP，本地没有 MTP 数值 oracle，因此该项留待后续用真实 MTP 权重做行为验证。

调试期临时打印（`[dbg] stem/…`、`mtp-core enter`）仍在树中，下一次改动前删除。


## 11.7 P6（1M 容量）现状

P6 的运行时证据（tiny2 制品，单请求、eager decode）：

- **1M 规划**：把 tiny2 的 `max_position_embeddings` 设为 1048576 并重新转换（`tiny2m.ninfer`）后，`--max-context 1048576` 正常规划并分配 KV：`KV capacity 1048576`、`KV capacity headroom 0 B`，5-token prompt 生成 4 token、退出码 0，没有越界或溢出。
- **30k 提示**：30000 prompt tokens / 4 generated，prefill 3.23k tok/s，decode 407 tok/s，`KV capacity 32768`。
- **100k 提示**：100000 prompt tokens / 4 generated，prefill 2.56k tok/s（约 39 s，98 个 1024-token 分块，第 3 块起走 QSA 稀疏选择），decode 330 tok/s，退出码 0，`KV capacity 131072`。

这说明分块 prefill、跨块 KV/PLE/索引器状态、1M 位置容量在运行时是自洽的。2026-12-06 已把 `indexer_topk_masked` 的逐行插入式 top-k（`O(rows · capacity · k)`）换成 radix-select + bitonic 收尾：4-bit 位宽分 8 趟选阈值（每趟每行只扫一遍候选池），再按“分数降序、索引升序”排序输出，保持引擎既有的 rank 顺序契约（`tests/ops/test_indexer.cpp` 覆盖 mask/ratio/排序）。100k prompt 的 prefill 从 2.56k tok/s 提升到 2.83k tok/s（+10%），4096 token 稀疏输出仍与参考一致（` presta`，参考 argmax 172564），30k/100k 的正确性与容量不受影响；若 1M 全量仍是热点，下一步是把评分分块合并后再做一次选择。

> 注：`tiny2`/`tiny2_fused` 的 `max_position_embeddings` 已改为 1048576 仅用于容量验证；真实 35B 制品的原生窗口本来就是 1048576。


### 11.8 P5 草稿接受率（2026-12-06）

- 参考实现：vLLM `vllm/models/qwen4_exp/nvidia/mtp.py` 与 `hyperconnection.py`。MTP 的 `hidden_states` 是主干**宽残差**（`T, hc*H`）；`pre_fc_norm_hidden` 是 8192 的整段 RMSNorm，之后按 HC 分支分别过共享的 `fc_hidden`；embedding 分支为 `pre_fc_norm_embedding -> fc_embedding -> prev_block_output`；两者以 `hidden + block_output` 组合进入 attn/mlp 的 hyper 连接；最后由 `hyper_connection_mixer` 单独 mix 出 LM head 的采样列，下一轮草稿使用 mixer 之前的宽残差。
- 落地：`mtp_forward_stem`、`mtp_forward_hyper`、`mtp_prefill_chunk` 已按上述语义重写，`workspace::mtp_hyper_roots` 提供宽残差/采样列缓冲；主干在 `run_layers` 末尾保留最终 mixer 之前的宽残差。
- 证据：35B 上 `--spec mtp --draft-tokens 4` 的接受率为 45%（`6,1,1,1`），`--draft-tokens 1` 连续多轮 100%；`--draft-tokens 1` 的 16-token 复跑与不投机**逐字节一致**（含 75% 接受率的 prompt）。
- 已知边界：`The capital of France is` 的第 7 个 token 在参考下 top-2 仅差 0.125（bf16 ulp 约 0.0078），投机路径可能选中次优 token——这是精度平局，不是状态错误。
- 调试钩子已全部删除（`NINFER_DUMP_*`、`[plecv]` / `[plerec]`），构建与 `ninfer_*_test` 全绿。
- **proposal 头（`--lm-head-draft`）**：制品原本没有 `text.proposal`，引擎规划时报 `selected proposal head is absent from artifact`。转换器 `tools/convert/proposal.py` 的 `add_proposal` 能按 `(token,count)` 频率表生成 indexed 短名单头；本次用 `--proposal --proposal-rows 131072`（`q4_g64_fp16` 头 + `proposal/token_ids` int32）重新转换，制品由 44 434 484 736 B 变为 44 577 615 360 B（新增 2 个 tensor）。`--spec mtp --lm-head-draft --draft-tokens 4` 实测 20 drafted / 9 accepted（45%，与完整 LM head 持平）；launcher 的 `ArtifactInfo.proposal` 自动识别并启用该选项。
- **`--ngram chain`**：引擎侧 Qwen4 与 Qwen3.8 共用实现（`ngram_pool` / `ngram_policy`，decode 每轮 observe + chain）。默认 `--ngram-n 8` 在短 prompt 上没有命中，所以早期显示 0；用重复句（`The capital of France is Paris. The capital of France is`）配 `--ngram-n 2 --ngram-min 1` 实测 `ngram drafted 10 / accepted 6`（同轮 MTP 46.9%）。chain 的语义是「MTP 草稿 + 历史 n-gram 续写」，只有草稿/历史里出现重复片段后才会产生扩展，这是设计行为而非 Qwen4 缺陷。
- 制品与发布：proposal 版已合并为单文件并替换 `out/qwen4_35b_a3b_q4e_q8.ninfer`，SHA-256 `5dc5b396b0d2f9e7f9a5217454b556f80c00375ab05bbf1505e758ed4241cf2e`；README（组件/格式/用法/实测）、`SHA256SUMS`、launcher 档案与 `docs/launcher.md` 同步更新，提交 `0d7c9e16`。
- **视觉组件模型标签修正**：Qwen4 转换器复用了 Qwen3.5 的 vision 构建器，制品 `vision.config.model_type` 被写成 `qwen3_5_moe_vision`，导致 `--vision` 启动报 `Qwen4 config: unknown Vision model_type`。已在 `tools/convert/qwen4_moe.py` 里把该字段改写为 `qwen4_moe_vision`（视觉塔的数学与 Qwen3.5 共用，仅标签不同），并对已发布制品就地修正目录 JSON（4 KB 之外只差 2 字节，权重不变），新 SHA-256 即上行的 `5dc5b396…`。同时 `src/models/qwen4_moe/program/planning/startup.cpp` 增加校验：Qwen4 的 KV 只接受 `--kv-dtype bf16`（稀疏 attention 的缓存是 bf16 K + fp16 V），其他档位在启动期报 `Qwen4 sparse attention stores K as bf16 and V as fp16; use --kv-dtype bf16`。

### 11.9 阶段状态汇总（2026-12-06）

| 阶段 | 状态 | 证据 |
|---|---|---|
| P0 架构/config/骨架/转换器/前端/1M 解耦 | 完成 | `ninfer_qwen4_config_test` `ok`；`max_position_embeddings` 1048576 保留且与运行时上下文解耦 |
| P1 制品与加载 | 完成 | 单文件 44.58 GB（1318 对象）；设备权重 20.0 GiB，加载 4.5 s（~4.4 GiB/s）；text/vision/mtp 组件齐全 |
| P2 / P2b 超连接与 PLE | 完成 | tiny2 逐层对照 cosine≈1.0；PV 层 token-major 三算子 `OK ple`/`OK hyper`；PLE host 表 staging 跨块一致 |
| P3 稠密 QSA 等价 | 完成 | tiny2 1110-token 跨块 logits cosine 0.99982；2048 稠密 0.99979 |
| P4 稀疏 QSA/索引器 | 完成 | 2052/3072/4096-token cosine 0.9998（argmax 与 HF 一致）；选择表 1024/1024、86/86 行逐元素一致 |
| P5 MTP | 完成 | `--spec mtp` 端到端无损；接受率 75%-100%（draft=1）/45%（draft=4）；仅剩 bf16 平局导致的尾部 token 差异（§11.8） |
| P6 1M 容量 | 容量验证完成 | `--max-context 1048576` 规划成功；100k prompt prefill 2.83k tok/s、decode 330 tok/s；top-k 已换 radix-select（1M 全量吞吐仍待实测） |
| P7 专家 host 驻留 | 暂停 | 按用户要求暂停；可行性、难点、传输/显存预算、分阶段计划与验证口径见 §10.8 |

复现命令（PowerShell，`ninfer.exe` 不是 `infer.exe`）：

```powershell
$env:TEMP='E:\workspaces\ai\ninfer-sm89-windows\out\qwen4-35b-a3b\tmp'; $env:TMP=$env:TEMP
& ".\build-4080s\apps\ninfer.exe" out\qwen4_35b_a3b_q4e_q8.ninfer --prompt 'The capital of France is' `
    --max-context 256 --kv-dtype bf16 --max-new 8 --greedy --spec mtp --lm-head-draft --draft-tokens 4
& ".\build-4080s\apps\ninfer.exe" out\qwen4_35b_a3b_q4e_q8.ninfer --prompt 'The capital of France is Paris. The capital of France is' `
    --max-context 256 --kv-dtype bf16 --max-new 16 --greedy --spec mtp --lm-head-draft --ngram chain --ngram-n 2 --ngram-min 1
```

构建与测试：`cmd /c out\qwen4-35b-a3b\build_stage.cmd`（引擎）、`build_dev.cmd`（测试树），
测试二进制为 `build-dev\tests\ninfer_ple_math_test.exe` 等。

---

## 12. 当前实现状态（2026-12-07 收尾，取代 §11.x 的过程记录）

### 12.1 阶段状态

| 阶段 | 状态 | 主要证据 |
|---|---|---|
| P0 架构/配置/转换器/前端/位置容量解耦 | 完成 | `ninfer_qwen4_config_test`；`max_position_embeddings=1048576` 不被夹断 |
| P1 制品与加载 | 完成 | 44 577 615 360 B 单文件，SHA-256 `5dc5b396…c1cf2e`；20.0 GiB 设备权重 |
| P2 超连接 + PLE | 完成 | `ninfer_hyper_test`、`ninfer_ple_math_test`；主机表 21.76 GB 常驻 |
| P3 稠密 QSA 等价 | 完成 | ≤2048 与参考同一数学（选择退化为全选） |
| P4 稀疏 QSA/索引器 | 完成 | prefill 2052/3072/4096 token 与 HF cosine 0.9998；1080/86 行选择表逐元素一致 |
| P5 MTP | 完成 | `--spec mtp` 端到端无损；接受率 47 %（draft=3） |
| P6 1M 容量 | 容量可用，性能未实测 | `--max-context 1048576` 可规划；1M 仍需 FP8/INT8 KV |
| P7 专家 host 驻留 | 暂停 | §10.8 |

### 12.2 本轮修复（都有实测复现）

| 问题 | 根因 | 修法 |
|---|---|---|
| **前缀复用结果与冷启动不一致** | ① `IndexerSequence`（压缩键/尾部）与 `PleRuntime`（conv 历史）不随 checkpoint 走：回收的 lane 继承上一个请求、fork 时丢失；② PLE conv state 是 **channel-major**（`state[channel*9+slot]`），按 token-major 回写等于转置 | 两份状态各加一个 32 列 rewind ring（`indexer.cpp`/`ple_stage.cpp`）；`start_sequence` 按 Root/私有 fork/consume 三种情况复位、拷贝、回卷；回卷失败一律降级稠密而不是用错的池子 |
| **decode 不跑索引器** | 索引器只在 prefill 分支调用，decode/verify 落到稠密注意力 | `run_layers` 每轮（含 verify）都压缩本轮列并产出 selection；`attn_mix` 在 batch=1 时走 `sparse_attention`；每轮开头把索引器回卷到本轮起点，丢弃上一轮被拒的草稿 |
| **`reasoning_effort` 契约不匹配** | 前端是 qwen3.5 的逐字副本，仍接受 `none/minimal/medium/max` 并原样传给只认四档的模板 | `none→off`、`minimal→low`、`medium→high`、`max→xhigh`，`off` 直通（`template_contract.h`） |
| **工具定义键序** | 模板 `tojson` 输出客户端键序 | 按 `type, function{name, description, parameters}` 规范化后再渲染，其余成员保序 |
| **MTP + 复用 500** | Qwen4 的 MTP stem 要主干 **宽残差**（8192），而 continuation checkpoint 只存了采样用的 2048 隐状态 | 复用时不再调用 MTP bridge（保留继承的 MTP frontier）：草稿只影响接受率，抽样 token 不变 |
| **shared prefix 静默改结果** | 共享项只保留 StateImage + KV，Qwen4 的 PLE 历史/索引器池子是每序列的 | Qwen4 不再产生 shared 候选，复用只走私有 continuation |
| launcher 预设 | 4080S 档 `max_concurrency=2`（PLE 只支持单请求）且 KV 按 bf16 放不下 | 两档并发固定 1；4080S 262k、4090 65k |
| 缺失的测试 | `test_ple_hash.cpp` 未注册；量化 KV 的稀疏 gather 无 oracle | 注册 PLE 哈希；新增 `ninfer_qwen4_template_contract_test`、`ninfer_qwen4_persistent_state_test` |

### 12.3 新开关：`--qsa-dense`

Qwen4 的稀疏选择是模型语义的一部分，但要为它每层每步跑索引器。两者都自洽，**混用**才不一致（原实现是 prefill 稀疏 + decode 稠密）：

| 模式 | 语义 | 6k 上下文解码（H20 MIG 7g 切片，仅参考） |
|---|---|---|
| 默认（稀疏选择） | 与 checkpoint 一致 | 22.2 tok/s |
| `--qsa-dense` | 读全部因果掩码，快，但不是模型的选路 | 79.6 tok/s |

≤2048 token 时两者完全相同（选择退化为全选）。长上下文只有稀疏可行（1M 时稠密每 token 要读 ~20 GB KV），且 1M 还需要 FP8/INT8 KV 才装得下。

### 12.4 已知边界

- **并发固定 1**：PLE 的主机侧 n-gram staging 只实现单请求（`batched decode input staging is not implemented`）。
- **无 CUDA Graph**：PLE 每轮要主机侧哈希/取行，Qwen4 全程 eager。
- **shared prefix 复用关闭**（见 12.2）：同一前缀的多次请求仍能命中私有 continuation（turn closure / long anchor）。
- **MTP + 复用**不重建 draft 窗口的 MTP KV，接受率会低于冷启动（实测冷启动 47 %）。
- 稀疏 gather 的九档 KV 存储只在真实制品上做过端到端对照，仓库内只有 bf16 的 op 级 oracle。
- 段落 §11.5/§11.6 的部分结论已被本轮推翻（例如"decode 走稀疏 gather"当时并不成立）。

### 12.5 验收命令

```bash
# 模型层与前端契约
ctest --test-dir build-verify -R 'qwen4' --output-on-failure

# 端到端：同一 prompt 连发两次，第二次应命中 turn closure 且输出逐字节相同
ninfer-serve out/qwen4_35b_a3b_q4e_q8.ninfer --max-context 16384 --port 8099 --kv-dtype bf16
curl -s localhost:8099/v1/messages -H 'Content-Type: application/json' \
     -d @request.json | jq -r '.content[0].thinking'
```

### 12.6 CUDA Graph 为什么对 Qwen4 关闭，以及打开它需要什么

`startup.cpp` 里 `use_cuda_graph = inputs.use_cuda_graph && !text.ple`：Qwen4 的每一轮 body 里有两处
**主机侧位置**，捕获后会被固化，重放时用的就是错的偏移：

1. **PLE rewind ring 的写偏移**：`record_ple_history` 用 `start_position % 32` 算 slot，再 `cudaMemcpyAsync`
   到 `history + slot * channels`。位置随轮次变化，捕获后就固定了。
2. **索引器的追加偏移**：`indexer_prefill` 用 `cache.groups`（主机计数）决定 `keys` 的写入列、打分范围与
   top-k 的 `top_groups`；`selection` 的行数也随它变化。

第 1 条只要一个"由 device 上的 position 算 slot"的小算子即可（`ops::scatter` 已能按 device 索引写列，
缺的只是 `pos % 32` 这一步）。

第 2 条是结构性的：要和 llama.cpp 一样，把池化键放进**带固定容量的设备缓冲**，用 device 计数追加
（`new_pool_rep`/`scatter_pooled`），打分与 top-k 都对整个容量做、再用 mask 屏蔽未使用的池子，
这样图与 frontier 无关。llama.cpp 的 `llama-memory-hybrid-idx` 就是这套（池化键存在 KV 的额外行里，
`kpool_row = 2: raw key | pooled key`），并且把 **PLE conv 历史放进 recurrent cache 的一行**，
于是 checkpoint/移位/换出全都自动正确。

改造进度（2026-12-07）：

- 已完成：`ops::ple_history_record` 用 device 上的 position 算 ring slot（`test_ple.cpp` 有回绕用例）；
  `rewind_indexer_sequence` 与 `advance_ple_history` 从 round body 挪到 Program；
  `--qsa-dense` 的开关终于从 `SequencePlanningInputs` 传进了 `SequencePlanImpl`（之前是空转）。
- **已开图（部分）**：`use_cuda_graph` 不再一律排斥 PLE，改成"索引器不参与时才开"——即 `--qsa-dense`
  或 `max_context <= 预算(2048)`。实测（27 token prompt，128 新 token，同一窗口）：
  **开图 90.2 tok/s / eager 50.9 tok/s（1.77×）**，`CUDA graphs ready | 9.7s`；同一 prompt 开图与
  eager 的 32 个 token 完全一致，1k 上下文复用 3/3 输出相同。
- 试开图暴露了第一个真实阻塞：capture 的探针 round 没有 PlePlan，`text/layers/1 verify columns=1`
  直接报 `the round has no staged n-gram embedding`。图的 body 会固化 PLE staging 的**地址**，所以
  这些缓冲必须在启动期一次性分配、后续所有轮次复用同一地址（现在它们是 `PleRuntime` 里的
  `DeviceBuffer`，按轮次懒分配）。
- 仍待做：PLE staging 预分配 + 以"借用"方式交给序列；索引器改设备计数/固定容量/mask；然后才能开图。

具体设计（下一步直接照做）：

1. `ProgramImpl` 持有一份 `PleScratch`（`embedding[embed_dim, max_round]`、`state[R, conv]`、
   `snapshot[R, conv]`、`record[R, max_round]`、`history[R, 32]`），在持久布局里一次性分配，
   地址在整个 Program 生命周期内不变。
2. `PleRuntime` 把这五个缓冲改成**非拥有视图**（`void* + bytes`），`stage_ple` 里的
   `fill`/`copy_from_host` 换成 `cudaMemsetAsync`/`cudaMemcpyAsync`；序列创建时 `bind` 到
   `PleScratch`。这样图里固化的地址与每轮实际写入的地址一致。
3. `prepare_graphs()` 里给 capture 用的 `state` 装一份**合成 PlePlan**：tensor 指向 PleScratch、
   `valid=true`、`runtime` 指向一个合成的 `PleRuntime`（`state_ready=true`，`history` 已绑定），
   这样探针 round 能过，并且捕获下来的 body 里会包含 ring 写入（否则复用在图下会丢环）。
4. 之后再处理索引器（见下），最后才把 `use_cuda_graph` 的 `!ple` 条件去掉。

### 12.7 开图实测（H20 MIG 7g 切片，同一窗口配对；绝对值受共享机器干扰，比率可参考）

| 上下文 | 模式 | 图 | decode |
|---|---|---|---|
| 27 token | 稠密 | 开 | **90.2 tok/s** |
| 27 token | 稠密 | 关 | 50.9 tok/s（1.77×） |
| ~1k | 稠密 | 开 | **89.9 tok/s** |
| ~1k | 稠密 | 关 | 66.3 tok/s（1.36×） |
| 6k | 稠密 | 开 | **78.7 tok/s** |
| 6k | 稠密 | 关 | 67.9 tok/s（1.16×） |
| 6k | 稀疏（默认） | 关（eager） | 32.5 tok/s |

补充：`capacity <= budget`（即 `max_context <= 2048`）时整段上下文永远在预算内，稀疏选择必然保留全部
因果前缀，因此**稠密与稀疏是同一套数学**。这类部署现在直接走稠密（并因此可以进图），279 token 的
同一 prompt 实测 **85.4 tok/s（cap 2048，稠密+图）vs 55.7 tok/s（cap 8192，稀疏 eager）**，生成的
6 个 token 完全一致。

结论：短上下文收益最大（每 token 的 kernel 数多、单 kernel 短），6k 时收益被算力摊薄到 16%。
稀疏路线仍 eager，是当前最大的缺口。

### 12.8 为什么稀疏路径进图被推迟（结论，附数据）

按 12.8 的五步 + 槽位化/每序列 capture 任一方案都能让 >2048 的稀疏路线进图，但它能拿到的上限
**低于已经交付的稠密+图路径**：

| 6k 上下文 | decode |
|---|---|
| 稠密 + 图（已交付，`--qsa-dense` 或 `max_context <= budget`） | **78.7 tok/s** |
| 稀疏 eager（当前默认） | 32.5 tok/s |
| 稀疏 + 图（估计上限，索引器每步仍在图内执行） | ~40–45 tok/s |

也就是说：追求速度的用户用稠密已经更快；坚持模型原生稀疏选路的用户，进图只从 32.5 提升到
估计的 40–45，却要付出"索引器池槽位化 + continuation 所有权重排"的架构代价（见下）。
所以这条分支把稀疏进图列为后续工作，而不是本轮交付。

### 12.9 稀疏路径进图的实现方案（后续工作）

稀疏路线的 body 里还剩三类主机侧取值：`cache.tail`（0..ratio-1）、`cache.groups`（随轮增长）、
以及由它们算出的 `pools` / `tail` / `top_groups`。三类都可以按 llama.cpp/vLLM 的办法设备化，
且**不需要动态并行**——kernel 的 grid 固定、循环上界从 device 上的计数读、越界 block 立即退出，
于是计算量仍与实际池数成正比：

> 架构约束（比下面的五步更根本）：图的 kernel 节点固化的是**指针**，而索引器池是**每序列**的
> （continuation 复用要求保留序列的池子在被复用前不能被覆盖）。所以要么像 llama.cpp 那样把池子
> 放进**按槽位寻址**的共享缓冲（图里读 device 上的行号，而不是指针），要么**每个序列激活时单独
> capture** 一份图。前者是正确做法，后者是权宜（每次换序列要重捕 ~50 ms）。PLE 没有这个问题，
> 因为它的平面是程序级的单例（并发固定为 1）。
>
> 一个必须先解决的前提：`prepare_graphs()` 构造的 capture 上下文里 `indexer` 是 `nullptr`
> （`OrdinaryBatchContext{MtpBatchContext}` 的最后两个字段默认值是 `nullptr / 0`），
> 所以**捕获下来的图里根本没有索引器这一段**。这正是 `qsa_uses_indexer` 那个例外必须存在的原因
> ——不是因为"保守"，而是因为放开的瞬间图会在重放时用上一轮的陈旧选择。要让稀疏进图，除了下面五步，
> 还要先把一份**程序级、地址固定**的 `IndexerSequence`（每层 keys 按 `capacity/ratio` 预分配）
> 交给 capture 上下文，并让真实序列复用同一组地址（与 PLE 的 `PleScratch` 同样的做法）。

1. `keys` 改成**固定容量**：`ceil(capacity/ratio)+1`，启动期分配（与 PLE 同样的做法），
   `indexer_prefill` 里不再 grow。
2. 每层加一个 device 计数 `I32[2] = {groups, tail}`；`indexer_copy_columns` 增加"设备偏移"版本
   （池写入、tail 搬运用），`groups`/`tail` 的更新也在同一个 kernel 里做。
3. `indexer_scores` 改成 grid 覆盖整个容量、每块先读 device 上的 `groups`，`g >= groups` 的块直接
   返回；`scores` 形状用 `[capacity, tokens]`（T 由图档固定）。
4. `indexer_topk_masked` 增加 `groups` 设备入参：候选里 `g >= groups` 的池子排除；
   `top_groups` 固定为 `budget/ratio`（不足时由 mask 处理），`selection` 行数本来就是常量。
5. `rewind_indexer_sequence` 已经是主机侧、在 Program 里调用，保持不动（它在 body 之外）。

做完这五步才可以把 `qsa_uses_indexer` 的例外去掉、让稀疏路线也进图，并按 12.6 的方式量
≤2k / 6k 的 tok/s。

原改造顺序：

1. `ops::ple_history_record`：device 位置 → slot，替代主机 memcpy（body 先做到与 frontier 无关）。
2. 索引器改用设备侧计数与固定容量打分/mask；`selection` 形状固定为 `budget + ratio - 1` 行。
3. 把 `rewind_indexer_sequence` / `history_frontier` 记账从 body 移到 Program（每轮之前/之后）。
4. 重新打开 `use_cuda_graph`，并且把 `select_graph_profile` 的"未覆盖即抛"改成"未覆盖退回 eager"。

在此之前 Qwen4 全程 eager：≤2048 的对话只差图带来的启动开销，长上下文还要叠加稀疏索引器的每步成本。

### 12.10 稀疏 decode attention 的结构（借鉴 Strata 的 `qsa_decode_attn`）

我们自己写过三版才收敛，最终结构与 Strata 的 decode attention 一致。记下来免得再走弯路：

| 要点 | 错误做法（我们走过的） | 正确做法 |
|---|---|---|
| block 的映射 | 一个 block 一个 (query, head) → batch=1 时只有 12 个 block，GPU 空转 | 一个 block 一个 **(cell chunk, KV head)**，块数 = `ceil(cells/64) × kv_heads` |
| warp 的映射 | 一个 warp 一个 head → 每个 warp 把整行 K 读一遍，组内 4–16 倍重复读 | 一个 warp 一个 **cell**：每 lane 一次 16 字节 K load，**同时**算出组内所有 head 的部分积 |
| query 放置 | 每次从全局读 | 整组的 query 常驻 **shared**（`G×256` float = 最多 16 KB） |
| 归约 | 每个 head 一次 warp 归约（head 多时归约次数×G） | 每 cell 对 G 个 head 各做一次 warp 归约（cell 多时仍线性，但 K 只读一次） |
| 归约后的同步 | 每次 key 一个 `__syncthreads()`（2048 次） | 只用两个 barrier：分数算完一个、归一化完一个 |
| 归一化 | block 级归约，bl　ock 内所有 warp 抢同一块 shared（竞态） | **一个 warp 一个 head**，cells 按 `lane` 与 `lane+32` 对半分 |
| 值累加 | 每个 head 单独读 V | 线程 t 负责维度 t，**一次 V 读服务整组**（`acc[G]` 在寄存器） |
| 尾部 chunk | 把未初始化的 shared 当作分数（我们真的踩了，token 全乱） | `lane < chunk_size` 之外一律 `-INF` |
| 合并 | 用全局 head 索引读 partials（第二个 KV head 组读到 0） | partials 按**组内局部索引**存，合并时 `local = h - kv*G` |

还没抄的三点（按价值排序）：

1. **量化 KV 直读**：Strata 的 kernel 直接按 fp16 / int8+scale / q4_0 的布局在注意力里解量化，不做"先解到 bf16 再算"。我们有 9 档 KV 存储，但只有 bf16 走这条路；其余档走 `sparse_attention_quant.cuh`，是独立实现。
2. **编译期几何**：Strata 用 `kCompiledGeometry` 把 `head_dim=256`、`G = n_head/n_head_kv` 编成模板常量，我们的 `G` 还是运行期循环变量（`for h < group` 无法展开）。
3. **设备侧计数**：Strata 的 grid 按容量定、真实数量从 `step[kStepWidth]` 读，所以 kernel 可以进图。我们的 chunk 数来自主机侧 `rows`，这也是稀疏路线仍不能进图的最后一个原因。

性能现状（6k 上下文，同一窗口配对，这台共享机器噪声 ±50%）：

| | decode |
|---|---|
| 稀疏（当前实现） | 39–53 tok/s |
| 稠密 + `--qsa-dense` | 73–86 tok/s |

实测比率（`tools/bench/qwen4_sparse_dense_sweep.py`，交替取最优；H20 MIG 切片，负载 30–40）：

| prompt token | 稀疏 | 稠密 | 比率 |
|---|---|---|---|
| 6,096 | 55.2 | 70.5 | 0.78 |
| 9,604 | 37.0 | 82.1 | 0.45（该档明显被负载污染：稀疏在 6k 是 55、24k 是 62） |
| 24,011 | 62.3 | 77.6 | 0.80 |

**结论修正（重要）**：到 24k 为止**没有观察到交叉点**。稀疏稳定在稠密的 0.78–0.80×；它在
6k→24k 之间基本平坦（55→62，噪声内），而稠密从 70 掉到 78（同一噪声），因为稠密那条路是
GQA 合并的 flash 风格 kernel、KV 行基本命中 L2，读 24k 也没有线性塌掉。

所以在这台机器/这个实现上，**`--qsa-dense` 在所有测过的上下文里都更快**；稀疏路线的理由是
**模型原生选路的保真度**，不是吞吐。要在长上下文翻盘，得先让稠密真的塌（约 50–80k 以上，
或者更小的 GPU/更窄的带宽），这需要另一次实测，不能靠推算。

**怎么测**：`tools/bench/qwen4_sparse_dense_sweep.py` 在同一 prompt 上交替跑两条路线、重复取最优，
输出比率而不是绝对值——共享机器上同一份代码 20 分钟内能漂 2 倍，绝对值不可搬运，比率可以。

## 13. P0 基线：4080 SUPER 上的 decode/prefill 与瓶颈归因（2026-12-08）

### 13.1 环境

- 单卡 RTX 4080 SUPER 32 GB（sm_89），驱动 621.47，CUDA 13.1；共享桌面机，噪声 ±5 %。
- 分支 `analysis/qwen4-35b-a3b` @ 8ccfd8c7，本机重编：`cmake --build build-4080s --target ninfer -j 10`（232 targets 全绿）。
- 制品 `out/qwen4_35b_a3b_q4e_q8.ninfer`（44 577 615 360 B，KV bf16，默认稀疏 QSA）。
- 命令：`ninfer.exe <art> --messages out/p0/msgs_<n>.json --max-context 8192|32768 --kv-capacity auto --max-new 256 --greedy --print-token-ids`。

### 13.2 基线

| prompt token | prefill | decode | decode 每 token | 序列内存 | KV (bf16) |
|---|---|---|---|---|---|
| 2 063 | 1.08 k tok/s | 75.0 tok/s | 13.3 ms | 147 MiB | 80 MiB |
| 4 093 | 1.09 k tok/s | 75.0 tok/s | 13.3 ms | 227 MiB | 160 MiB |
| 30 023 | 788 tok/s | 70.7 tok/s | 14.1 ms | 707 MiB | 640 MiB |

### 13.3 消融（4 096 token）

| 变更 | decode | 说明 |
|---|---|---|
| 基线 | 75.0 tok/s | — |
| `--spec mtp --draft-tokens 2 --lm-head-draft` | **102.5 tok/s** | 接受 119/258 = 46 %；draft=2 每步 2 token，19.5 ms/step = 1.47× 单 token 时间 |
| `--no-cuda-graph` | 74.3 tok/s | CUDA Graph 已在生效，launch 不是瓶颈 |
| 短上下文（prompt 2 token，同二进制） | 73.9 tok/s | 与 4k/30k 一致 |

### 13.4 归因（证据链）

1. **decode 与上下文长度无关**（73.9 / 75.0 / 70.7）→ 索引器 + 稀疏注意力 + KV 读在 4k 上下文下合计 <0.3 ms/token，**不是瓶颈**。
2. **MTP draft=2 摊薄后 +37 %**，且每步 2 token 只花 1.47× 时间 → 每 token 的固定成本（40 层串行链）主导，批处理摊薄有限但有效。
3. **GPU 利用率**：decode 窗口（扣除 26 s 加载/prefill 后采样）平均 84 %、峰值 94 % → 不是 host 空转等待，而是短 kernel 链占满 SM、利用率低效。
4. **带宽未打满**：每 token 读权重约 0.7 GB（8/256 专家 × 40 层 + shared/attention/GDN），13.3 ms ⇒ 有效带宽约 53 GB/s（4080S 峰值 736 GB/s）；每 token 约 400 个 kernel（40 层 × ~10；MoE decode 为 router/topk/gate_up/down 四个 kernel，`src/ops/wrapper/sparse_moe.cpp:266-271` 每 token 一次），即每 kernel 约 33 µs。
5. 结论：**瓶颈是 40 层串行的“小 kernel + 依赖链”**，而非带宽或算力峰值。与 Strata 的观察一致：它的优化集中在融合（层内 shortcut、注意力+MLP 合并）、批处理（MTP 摊薄）和专家并行（CPU 就地算）。

### 13.5 profiler 限制

- `ncu` 需要管理员权限（本机非提权，`ERR_NVGPUCTRPERM`）；`nsys` 2026.3.2 注入后 app 崩溃（0xE06D7363），2023.4.4 参数解析失败。
- 以上结论用 GPU 利用率采样 + 消融 + 代码路径计数交叉验证；有 ncu 权限的机器上应按 kernel 复核 §13.4 第 4 条（预期：MoE decode 4 kernel 占 decode 的 ~70 %）。

### 13.6 与 Strata 参考值的量级对比（不同硬件）

| | Strata（1×V100 32 GB） | 本机（4080 SUPER） |
|---|---|---|
| decode | 77.8 tok/s | 75.0 tok/s |
| prefill 4k | 2 498 tok/s | 1 090 tok/s |
| MTP 增益 | +15–27 % | +37 % |

decode 已与 V100 持平；**prefill 只有 V100 实测值的 0.44×**（4080S 的 fp16 算力约为 V100 的 1.7×），prefill 效率差距最大 → P1（GEMM/调度）收益明确。

### 13.7 优先级（P0 结论，替换 §12.8 的初版排序）

1. **P2 MTP 精修**（已有 +37 %，且不改变模型语义；接受率 46 % 还有空间——strata 的 rerank/合并可参考）。
2. **P4 层内融合**（`shortcut` 合并、注意力+MLP 单 kernel、减少每层 kernel 数；直接打 §13.4 的瓶颈）。
3. **P1 prefill**（差距 2.3×，且 prefill 是长 prompt 首字延迟；GEMM tile/批调度 + 量化直算）。
4. **P7 CPU 专家并行**（decode 的另一种摊薄，4080S 的 12 线程 + 3–4 个并发解码器可叠加，需 GPU/CPU 两路实测）。
5. P3/P5/P8 按原计划（显存与长上下文保真）。

## 14. P2 MTP 精修（2026-12-08）

### 14.1 draft 窗口扫描（4 096 token，`--greedy --lm-head-draft`）

| draft | decode | 生成 | drafted | accepted | 接受率 | 接受位置 |
|---|---|---|---|---|---|---|
| 1 | 98.1 / 101.5* | 320/301 | 183 | 118 | 64 % | [118] |
| 2 | 96.7 | 249 | 258 | 119 | 46 % | [91,28] |
| 3 | 96.4 | 331 | 483 | 171 | 35 % | [116,45,10] |
| 4 | 56.3 | 269 | 528 | 138 | 26 % | [95,29,11,3] |
| 6 | 被 CLI 拒绝（draft_tokens 上限 5，`src/product/speculative_options.h:125`） | | | | | |

\* 两次 draft=1 运行（101.5 为同参数复测）。

### 14.2 结论

- **draft=1 最优**（相对基线 75.0 tok/s +35 %）；draft≥2 时 verify batch 变大（MoE 每 token 8 专家，batch k+1 ⇒ 8×(k+1) 次专家 gather）且接受率下降，净收益转负；draft=4 崩到 56.3。
- 每步约 16.2 ms ≈ verify 13.3 ms + draft ≈2 ms + 接受检查 ≈1 ms：**draft 本身很便宜，主模型 verify 主导**。P2 的剩余余量只有接受率（64 % → 80 % 约 +10 %）或让主模型变快（P4/P1）。
- CUDA Graph 已生效：graph 101.5 vs `--no-cuda-graph` 98.0。
- 决策：默认 draft=1 保持不变；自适应 draft（按近期接受率切换 0/1）和 tree verify（top-2 候选共享 anchor）列入 P8 备选，不在本轮追。**转向 P4**——每 token ~400 个 kernel 的层链才是大头。
