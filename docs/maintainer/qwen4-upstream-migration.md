# Qwen4 走上游引擎：可行性研究（2026-12-13）

## 问题

我们的 `analysis/qwen4-35b-a3b` 分支自己实现了 qwen4（`src/models/qwen4_moe`，122 个文件），跑通了
但留下两类硬伤：`--max-concurrency 2` 下顺序请求被静默 cancelled（根因未定位），以及 decode 只有
121–164 tok/s。上游 `iamwavecut/ninfer-all` 已有成熟的 qwen4 实现（`src/models/qwen4_exp`，32 文件）。
问题是：能不能**不要移植文件**，而是**以 upstream/main 为新基线**、用上游自己的 qwen4，只做少量适配？

## 结论

**可行，而且成本主要不是代码适配，而是"换基线 + 重新构建 + 转换权重"。**

我们这条分支和 upstream/master **没有共同祖先**（`git merge-base` 为空），2090 个本地文件里 1650 个与上游同名、
440 个本地独有；上游有 1980 个我们这棵树没有的文件（专家流式加载、ngram 表、DFlash2、vision-cpu 等）。
也就是说这不是"合并一个分支"，而是"另起一条线"。既然要另起，用上游的 qwen4 就是最省事的那条。

## 证据

### 上游 qwen4 的成熟度

`docs/qwen4-35b-a3b.md`（145 KB）记录的能力，远超我们这一支：

- **已发布 artifact** 与三条转换入口：Unsloth GGUF、**safetensors 原始权重**、ModelOpt NVFP4；
- **专家分三档放置**（显存 / 固定 host / 直接从 artifact 文件流式读），配 weight read-ahead —— 这正是
  35B 级 MoE 在单卡上跑得动的关键；
- ngram 表可独立成 artifact，也可内嵌；n-gram 起草 + DFlash2 起草 + 张量并行草稿头；
- prompt attention 走 tensor cores；KV 可流式；
- 实测（文档内）：

| 卡 | decode 无草稿 | 有草稿 |
|---|---|---|
| RTX 3090 | 169 tok/s | — |
| RTX 4090 | 228 tok/s（对比 UD-IQ4_XS 348.5） | 346 tok/s 量级 |
| RTX 5090 | — | 348–472 tok/s |

我们的卡是 4080 SUPER（同 sm_89，4090 是同一档），参考值应按 4090 那一列看。

### 平台与工具链：不需要为新平台做适配

- `CMakeLists.txt` 明确支持 `CMAKE_CUDA_ARCHITECTURES` 的 **89**（"early Ada"），默认 86，可列 89/120a；
- `.github/workflows/native-windows.yml`：**windows-2022 + 官方 CUDA Toolkit 安装 + vcpkg**，是正式支持的平台；
- 根目录有 `build_only.bat` / `build_merge.bat`；
- CI 用的 CUDA 版本是 **12.9.2 与 13.4.3** —— 本机正是 **CUDA 13.4**，版本对得上。

### 权重与 artifact

- 本机 `D:\models\Qwen4-35B-A3B`：48 个文件、**105.9 GB**、33 个 bf16 safetensors 分片 + config/tokenizer，
  正是上游"From the safetensors checkpoint"那条入口的输入；
- 我们的转换器（`tools/convert/official_recipes.py`、`gguf_blocks.py`、`pipeline.py` …）与上游同名同构，
  是同一支线的演化，artifact 同为 v3；上游还带 `upgrade_ninfer_v2_to_v3.py`。

**因此第一步应当先试"直接用现有 artifact"**（`out/qwen4_35b_a3b_q4e_q8.ninfer`，41.5 GB），
只有组件不匹配时才需要重转。

## "少量适配"具体是什么

| 项 | 需要做的事 |
|---|---|
| 构建 | `-DCMAKE_CUDA_ARCHITECTURES=89`，Windows + vcpkg（上游 CI 已跑通） |
| 权重 | 先试现有 41.5 GB artifact；不行则用 `D:\models\Qwen4-35B-A3B` 按上游 recipe 重转 |
| 启动参数 | 换成上游 `apps/serve` 的参数面；本地 `tools/launcher` 预设需要重写一份 |
| 本地专属修改 | 不需要带过去：分块量化稀疏注意力与 merge、indexer 切片、量化 KV 的 op 级 A/B 测试，都是为了修我们这支的路径；上游有自己的注意力实现与测试 |

## 保留与放弃

- **保留在仓库里**：`analysis/qwen4-35b-a3b` 分支不动，作为"自己实现 qwen4"的记录与对照；
- **放弃**：在这条分支上继续修并发取消、继续抠 decode 带宽 —— 同样的目标上游已经用另一套设计达成；
- **不冲突**：上游与本地历史无共同祖先，新分支从 `upstream/master` 拉，不需要与旧分支合并。

## 迁移步骤与验收

1. 在独立目录克隆上游（不要污染本仓库工作树），`CMAKE_CUDA_ARCHITECTURES=89` 构建 CLI 与服务端；
2. 用现有 41.5 GB artifact 起一次单请求，确认能加载、能出文本；失败则记录缺失组件；
3. 需要时按上游 recipe 从 `D:\models\Qwen4-35B-A3B` 转换（预计数小时、另有 20–40 GB 磁盘）；
4. 验收 A：单请求 decode ≥ 我们当前的 121–164 tok/s（上游 4090 数据意味着应显著更高）；
5. 验收 B：**`--max-concurrency 2` 顺序发两条长 prompt，两条都要正常返回**（这是我们这支的失败点）；
6. 验收 C：两个 agent 同时在线、vision 与 thinking 模板正常；
7. 稳定后再把 launcher 预设、文档、发布脚本迁到新基线，旧分支归档。

## 风险与待确认

| 风险 | 影响 | 如何确认 |
|---|---|---|
| 上游 qwen4_exp 需要的组件（ngram 表、proposal 头、vision 塔）与我们的单文件 artifact 不一致 | 必须重转，多花数小时 | 第 2 步直接试加载，看报错缺哪个组件 |
| 上游参数面与我们不同（`--spec` 取名、并发上限含义） | 启动配置要重写 | 读 `apps/serve/main.cpp` 与 `--help` |
| Windows 上 vcpkg 依赖（ffmpeg/mbedtls）拉取慢 | 构建时间 | 上游 CI 已覆盖，按它装即可 |
| 105.9 GB 源权重 + 新 artifact 占盘 | 磁盘 | 转换前先确认可用空间 |
| 上游对 32 GB 卡的放置策略（device experts 能放多少） | 速度与能否运行 | 第 2 步的启动日志会打印放置结果 |

## 一句话

这条分支的任务已经完成——它证明了 qwen4 能在这个引擎里跑通；而要跑得稳、跑得快，正确做法是
**换到上游那条已经为 qwen4 设计过的实现上**，我们这边只需要搬参数、试 artifact、跑验收。