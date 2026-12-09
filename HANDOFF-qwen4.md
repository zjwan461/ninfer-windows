# Qwen4 35B-A3B 优化：交接手册

最后更新：2026-12-09 18:20（Asia/Hong_Kong）
分支：`analysis/qwen4-35b-a3b`（**不要合并 main**）
远端：`https://github.com/zjwan461/ninfer-windows.git`

---

## 0. 一句话现状

四阶段计划里**阶段 0 完成、阶段 1 完成、阶段 2 修掉了两个真实缺陷但核心分歧仍在**。核心分歧的根因已经定位到**池化节奏**（不是 gather、不是 selection、不是 position），下一步是让多列验证轮按列推进池。

---

## 1. 总目标（用户定的四阶段）

| 阶段 | 内容 | 状态 |
|---|---|---|
| 0 | 修 MTP × CUDA Graph 捕获崩溃，解锁 MTP(+37%) × 稠密(1.25×) 叠加 | ✅ **完成** `750e832` |
| 1 | 定位"稀疏上下文验证窗口宽度>1 时 logits 与宽度 1 不一致"的根因 | ✅ **完成**（根因见 §3） |
| 2 | 按结论修复，验收 = 可复现用例对齐且开图/不开图一致 | 🟡 **部分**：修了 2 个真 bug，核心分歧未解 |
| 3 | 量化 gather 补 FP64 oracle、清理 `NINFER_SPLIT_KV`、修文档 mojibake | ⬜ **未开始** |

---

## 2. 阶段 0（已完成）

**症状**：`--qsa-dense --spec mtp` 与 `--max-context 1280 --spec mtp` 在 `preparing CUDA graphs` 阶段崩：

```
cudaMalloc failed: cudaErrorStreamCaptureUnsupported: operation not permitted when stream is capturing
```

**根因**：`mtp_forward_stem` 按 round 宽度懒分配 `mtp_state_`/`mtp_embed_`，`run_layers` 懒分配 `mtp_wide_`；而捕获探针会真跑一遍 body → 在 capture 里 `cudaMalloc` → 非法。

**修法**（`750e832`）：
- 新增 `MtpPlane` / `MtpScratch`（非拥有视图）；
- `ProgramImpl::prepare_mtp_scratch()` 启动期一次性分配三块平面；
- `ExecutionCore` 增加 `const MtpScratch* mtp_scratch`；
- `TextContext` 构造函数接收它，`ensure_mtp_plane()` 优先用 Program 的平面，**没有时仍自己分配**（eager 路径零变化）；
- 5 处 card 构造点全部传入（`decode.cpp`、`prefill.cpp`、`draft.cpp`、`speculative/mtp.cpp` ×2）。

**验证**：两个配置都能起；`--qsa-dense --spec mtp` 的 12 个 token 与不开 MTP 完全一致
（`760 6511 314 9338 369 2972 57590 159034 248046`），开图/关图都一致。

> ⚠️ **遗留**：`decode.cpp` / `prefill.cpp` 里内联构造 `ExecutionCore` 的地方**没有传** `mtp_scratch`
> （只传了前 9 个字段），所以那些路径仍走 owned 分配。eager 下无害，但如果将来在那些路径上开图会再崩。
> 建议补上（`graphs.cpp` 的 lambda 已经传了）。

---

## 3. 阶段 1（已完成）：根因链

**可复现用例**：`/tmp/prep2551.txt`（1900 words ≈ 2466 token，重复型日志文本）。

```
no MTP, sparse:  279 8906 172113  369 2708 314 32871 11
no MTP, dense :  279 8906 172113 13081 28417 639 24834 11
MTP  + dense  :  279 8906 172113 13081 28417 639 24834 11   ← 与自己的参考一致（MTP 无损）
MTP  + sparse :  279 8906 172113 13081 28417 639 24834 11   ← 等于 dense，不是 sparse 的参考
```

**结论 1：MTP 本身是无损的**（稠密路线上完全一致）。问题只在稀疏路线。

**排除项**（都有实测证据）：
- ❌ `sparse_allowed` 门锁：验证轮 `[attn] verify layer=0 sparse=1`，`NINFER_TRACE_INDEXER` 从未触发
- ❌ `indexer_selection_kernel` 逐列展开：dump 显示每列 selection 独立
- ❌ `sparse_attention` 的 `index <= pos` 判定：FP64 oracle 通过
- ❌ CUDA Graph：`--no-cuda-graph` 同样分歧
- ❌ 分片 gather 多列：4 列 oracle 用例通过（`403b969`）
- ❌ batch 布局 `[width,batch]` vs `[batch][width]`：batch=1 时重合

**修掉的两个真 bug**（见 §4）。

**最终根因（已定位，未修）**：**池化节奏**。

- 宽度 1：每个 token 单独进 `indexer_prefill`，逐列推进池
- 宽度 >1：一轮 4 个 token 一次性池化，池边界不同
- → selection 选中的 cell 不同 → 稀疏预测不同
- → 而 MTP 头（用稠密训练）提议的 draft 恰好匹配"稠密预测"，于是在稀疏路线上被误接受

**证据**：`--draft-tokens 1`（宽度 2）同样分歧，说明任何宽度>1 都受影响。

---

## 4. 阶段 2（部分完成）：两个真实缺陷

### 4.1 selection 看不到自己（`332225f`）

`indexer_selection` 的 tail 起点原来是 `(position + 1) / ratio`，即**下一个池边界**。当列自己所在的池没进 top-k 时，tail 为空 → **这一列看不到自己**。

dump 证据：
```
p2467 used=2048  head: 0 1 2 3 ...  tail: ... 604 605 606 607
```
position=2467，但 2448..2467 一个 cell 都没有。

**修法**：tail 从 `position / ratio * ratio`（自己所在池的起点）开始；展开 top-k 时跳过该池（避免重复加权）；selection 多留一格（`budget + ratio`）。

**修后**：
```
p2466 tail: ... 2464 2465 2466
p2467 tail: ... 2464 2465 2466 2467
p2468 tail: ... 2468
```

### 4.2 验证列共享 cache 格（本轮修，**未 commit**）

`speculative_prepare_verify_inputs` 把 `extent` 之后的列位置 clamp 到最后一个有效位置：

```cpp
positions[off] = base_positions[row] + (j <= extent ? j : extent);   // 旧
positions[off] = base_positions[row] + j;                            // 新
```

**后果**：两列共享同一个 cache 格，后写的覆盖先写的 K/V，先写的列就从错误的 key 上预测。

dump 证据（修前）：
```
[verify] valid=3  inputs: 279 18259 13 279
[verify] columns: (p2466:8906) (p2467:599) (p2468:733) (p2468:19367)   ← 两个 p2468
```

修后同一轮 `valid=4`，positions 各不相同。

---

## 5. 下一步（按优先级）

### P0：让多列验证轮的池化与逐列一致 ← **这是核心分歧的最后一步**

改 `indexer_prefill`（`src/models/qwen4_moe/execution/indexer.cpp`）：当 `tokens > 1` 时**按列逐个推进池**，等价于 `tokens` 次宽度 1 的调用。

要点：
- 每列只用自己的 K 做池化（不能用未来 token）
- `cache.carried` / `cache.groups` / `cache.tail` 的推进要与逐列完全一致
- 改完用 `/tmp/prep2551.txt` 验证：`sparse + MTP` 必须等于 `sparse 无 MTP`

**验收**：
```
sparse 无 MTP: 279 8906 172113 369 ...
sparse + MTP : 必须相同
```
且 `--no-cuda-graph` 与开图一致。

### P1：补上 `ExecutionCore` 的 `mtp_scratch`（见 §2 遗留）

### P2：阶段 3 三件事

1. **量化 gather 的 FP64 oracle**（最重要）：`tests/ops/` 里只有 bf16 用例，`Int8Group64` / `Fp8E4M3Row256` **零覆盖**，而 int8 chunked 路径**默认开启**。这是此前两次事故能进到端到端的根本原因。照 `test_sparse_attention_wide.cpp` 参数化即可。
2. **清理 `NINFER_SPLIT_KV`**：opt-in 半成品，AGENTS.md 要求不留过渡分支 → 修好或删掉。
3. **修文档 mojibake**：`docs/maintainer/qwen4-35b-a3b-compatibility.md` 有 **475/1086 行**是 UTF-8 被按 GBK 有损转码的乱码（`?` 结尾，不可逆）。可从 `8ccfd8c` 恢复中文原文，再合并他们新增的数字。**源码本身是干净的。**

---

## 6. 环境与命令（这台机器：共享 H20 MIG 7g 切片）

### 构建
```bash
cd /workspaces/ninfer-sm89-windows/repo
/workspaces/cmakepkg/cmake/data/bin/cmake --build build-verify -j 48 --target ninfer
# build-verify 已配置好：Release, NINFER_WITH_MEDIA=ON, arch 90
```

### 运行（必须带 LD_LIBRARY_PATH）
```bash
export LD_LIBRARY_PATH=/workspaces/tools/ffmpeg/lib
./build-verify/apps/ninfer /tmp/qwen4-models/qwen4_35b_a3b_q4e_q8.ninfer \
  --chat-template /workspaces/ninfer-sm89-windows/models/qwen4/prompts/raw.jinja \
  --prompt "$(cat /tmp/prep2551.txt)" \
  --max-context 8192 --kv-dtype bf16 --max-new 8 --greedy --no-thinking \
  --spec mtp --draft-tokens 3 --print-token-ids
```

### 模型
- 本地副本：`/tmp/qwen4-models/qwen4_35b_a3b_q4e_q8.ninfer`（44.6 GB，SHA-256 已校验）
- NFS 原件：`/workspaces/ninfer-sm89-windows/models/qwen4/`
- 加载约 20.8 GiB / 23 s（本地）或 ~55 s（NFS）

### 诊断开关
- `NINFER_DUMP_VERIFY=1`：打印验证轮每列的 `(position:argmax)`、输入 ids、`valid_columns`，以及 indexer 的 `groups/tail/top` 和每列 selection 的首尾
- `NINFER_TRACE_INDEXER=1`：打印 `[indexer] rewind failed`
- `NINFER_EXPERIMENTAL_FP8_KV`：fp8 KV（实验，默认被 gate 挡住）

---

## 7. 坑（踩过的）

1. **`libswresample.so.7` 缺失** → 必须 `LD_LIBRARY_PATH=/workspaces/tools/ffmpeg/lib`
2. **时钟偏移**导致 `cmake --build` 跳过重编 → `rm -f` 目标二进制 + `touch` 源文件
3. **后台任务用 `| tail` 看不到输出**（缓冲）→ 重定向到文件
4. **只允许一个 `ninfer` 实例**；`pgrep -x ninfer-serve` 后按 PID kill，**绝不用 `pkill -f`**（会杀掉 shell）
5. **这台机器噪声极大**：同一份代码不同时间能测到 26~59 tok/s。**只有配对测量（同窗口 A/B）有意义**，绝对值不可信。用 `tools/bench/qwen4_sparse_dense_sweep.py`（交替跑、取 best-of-N）
6. **`--contexts N` 是词数不是 token 数**：`--max-context` 要给 `int(context*1.4)+2048`
7. **测试里改 `kTokens` 必须同时改 `positions` 数组长度**（我踩过，会读到 0 导致假阴性）

---

## 8. 本轮实测数据（仅供参考，绝对值不可信）

| 配置 | prefill | decode |
|---|---|---|
| 稀疏，6k | 453 tok/s | 72.4 tok/s |
| 稠密，6k | 4.27k tok/s | 86.3 tok/s |
| 稀疏，20k | 1.11k tok/s | 73.2 tok/s |
| 稠密，20k | 4.17k tok/s | 89.8 tok/s |
| 稠密+MTP（修完阶段 0 后） | — | 预期 ~110（未在安静窗口实测） |

**两个值得注意的结论**：
- 稀疏的 decode 成本基本不随上下文增长（72.8 / 72.4 / 73.2）
- **稀疏的 prefill 慢 3.8~9.4 倍**——这是被低估的问题，对长 prompt 一次性问答影响远大于 decode 的 1.2× 差距

---

## 9. 提交记录

```
332225f  fix(qwen4): start the selection tail at the column's own pool
403b969  test(ops): cover a multi-column verify round in the sparse attention oracle
74042fa  diag(qwen4): show the verify branch and narrow the MTP divergence
9da1ac8  diag(qwen4): dump verify columns and indexer state under a switch
750e832  fix(qwen4): allocate the MTP planes before the decode graph is captured
```

**本轮未提交**（在家继续时先 `git status` 看）：
- `src/ops/kernel/speculative_round.cuh`：重复 position 修复（§4.2）
- `src/models/qwen4_moe/execution/text.cpp`：`[verify] inputs` dump
- `docs/maintainer/qwen4-35b-a3b-compatibility.md`：§13 更新

---

## 10. 硬约束（用户反复强调）

- 只在 `analysis/qwen4-35b-a3b` 上工作，**不碰 main、不合并**
- 每个可验证里程碑 **commit + push**，不要攒着
- 数值改动必须先过 FP64 oracle + 端到端 token 一致性
- 性能改动必须配对测量，**不写单次采样进文档**