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
## 追加：从"我们的 main"拉分支、直接抄上游 qwen4 的规模评估（2026-12-13）

用户选定的路线是：从本仓库 `origin/main` 拉分支，把上游 `src/models/qwen4_exp` 的实现抄过来，
再做本仓库适配。下面是按这个路线实测出来的规模。

### 事实

- `origin/main` = `3deb40cc`，是当前 `analysis/qwen4-35b-a3b` 的祖先；main 里 **没有任何 qwen4 文件**。
- 上游 qwen4 实现：`src/models/qwen4_exp/`，**33 个文件、23,273 行**，自带 executor、model、
  expert 流式加载、ngram 表、DFlash2 —— 是一份自包含实现，不依赖 qwen3_5 的 program/planning 层。
- 这 33 个文件共 include **123 个外部头文件**：
  - **58 个** 我们 main 已有（同名）；
  - **47 个** main 没有 —— 这就是"适配面"的第一层。
- 47 个缺失头文件里，**19 个**在上游有对应实现（`.cpp/.cu`，合计约 348 KB），main 也都没有。

### 缺失的基础设施（按被引用次数）

| 头文件 | 被几个 qwen4 文件使用 |
|---|---|
| `core/device_buffer.h` | 7 |
| `core/pinned_memory.h` | 7 |
| `core/device_wait.h` | 6 |
| `ninfer/model_enums.h` | 4 |
| `ninfer/ops/moe_experts.h` | 3 |
| `core/file_read_error.h` | 3 |
| `core/expert_disk.h` / `expert_mirror.h` / `expert_direct.h` | 各 2 |
| `core/mapped_host_copy.h` / `paged_kv_view.h` / `stage_plan.h` / `tensor_parallel.h` / `tensor_split.h` / `pdl_scope.h` | 各 1~2 |
| `ninfer/ops/{qsa_indexer,ple_inject,ngram_rows,kv_stream,moe_route,moe_expert_cpu,moe_expert_prefetch,hyper_connection,loop}` | 各 1~2 |
| `ninfer/{request,startup,engine_options,kv_cache_storage}` | 各 1~2 |
| `models/{expert_parallel,expert_profile}`、`models/qwen3_5/{auxiliary_replicas,draft_config}`、`models/dspine/drafter.h` | 各 1 |

这些不是边角料：`device_buffer`、`pinned_memory`、`device_wait`、`expert_*` 是**上游 core 层**，
它们的实现自身还会再拖出第二层依赖（本层未展开计算）。

### 结论修正

"抄上游 qwen4 + 少量适配" 在本仓库上**并不成立为"少量"**：qwen4 代码本身只要 33 个文件，
但它站在上游较新的 core/ops 之上，而我们的 main 落后一截（ops 653 vs 1182 文件、runtime 30 vs 76）。
照这条路线做，实际工作 = 33 个 qwen4 文件 + 47 个缺失头（含 19 个实现，约 350 KB）+ 第二层传递依赖
+ 逐个头文件核对 API 差异，量级在**数百文件、上万行**。

所以现在有两条真实可选的路，各自成本清楚：

1. **以上游树为基线**（前文结论）：适配最少（CUDA 89、Windows 已支持、CUDA 13.4 对得上），风险最低；
2. **在我们的 main 上做上游 core/ops 的回填**：工作量按上表估，好处是保住本仓库的 Windows 化、
   预设、发布脚本与既有 tests，代价是要把上游 core 的基础设施和契约差异一层层补齐。

从"能尽快跑起来并验证 2 并发不 cancelled、decode 达标"的目标看，第 1 条仍是更短的路；
第 2 条适合"必须留在本仓库主线"的约束下再评估。
## 结论补充：现有 artifact 不能直接用，必须重转（2026-12-13）

实测了我们自己的 artifact 头与上游的解析器，结论是"沿用现有 41.5 GB 文件"这条路**不成立**：

| | 我们的 artifact（`out/qwen4_35b_a3b_q4e_q8.ninfer`） | 上游 qwen4_exp 解析器要求的 |
|---|---|---|
| 容器 | `NINFER\0` + version 3 | 同（v3） |
| text 架构 | **`Qwen4MoeForConditionalGeneration`** | **`Qwen4ExpForCausalLM`**（MoE）或 `Qwen4ForCausalLM`（dense，`model_type=qwen4_text`） |
| MTP 组件架构 | **`Qwen4MoeMTP`** | **`Qwen4ExpMTP`**（MoE）或 `Qwen4MTP`（dense） |
| 组件 | `text`、`vision`、`mtp` | `text`、`mtp`、`ngram`（可独立）、`vision`、`proposal` |

`src/models/qwen4_exp/config.cpp:55-58, 506` 直接按架构名与 `model_type`（`qwen4_exp_text`）判定，
不匹配就抛 `ArtifactError`。所以两条实现是**独立命名体系**，不能混用 artifact。

### 必须做的转换（上游文档给出的命令）

```bash
python3.11 -m tools.convert --model models/Qwen4-35B-A3B --recipe qwen3_8_flash_next_q8 \
  --components text,mtp,ngram --source ngram=models/Qwen4-35B-A3B \
  --out models/qwen4-35b-a3b-q8-ninfer-v3.ninfer
```

- 加 `vision` 得自包含版：`--components text,mtp,ngram,vision`；
- 规模：`text,mtp,ngram` 约 **59.2 GB**（842 个对象），加 vision 约 60.1 GB（1177 个对象）；
  上游记录在 20 核 CPU 上约 **8.5 分钟**（`torch 2.15.0+cpu`、`--rows-per-chunk 65536`）；
- n-gram 表占其中 **20.5 GB**（对应我们说的 PLE 表）；
- 另一条 recipe `qwen3_8_flash_next` 的专家是 Q4/Q5（约 18.5 GB），只支持 device / pinned host 放置，
  不支持 disk 放置与张量并行。

### 本机前置条件（已核实）

| 条件 | 状态 |
|---|---|
| 源权重 | `D:\models\Qwen4-35B-A3B`，48 文件 / 105.9 GB / 33 个 bf16 分片 ✓ |
| 磁盘 | D: 753 GB 可用、E: 655 GB 可用 ✓（60 GB 产物足够） |
| Python + torch | `D:\ComfyUI\.venv\Scripts\python.exe`：Python 3.11.17、**torch 2.11.0+cu130** ✓（上游用 2.15.0+cpu，需实测兼容性） |
| CUDA | 本机 13.4，上游 CI 覆盖 12.9.2 / 13.4.3 ✓ |
| 架构 | 上游 `CMakeLists.txt` 明确支持 89（early Ada）✓ |

### 最终判定

**可行**，并且**不需要改 qwen4 的 C++ 代码**。全部工作收敛为四步：

1. 克隆上游到独立目录，`-DCMAKE_CUDA_ARCHITECTURES=89` 在 Windows 上构建（上游有 windows CI 兜底）；
2. 用 `D:\ComfyUI\.venv` 的 python + torch 跑上面那条转换命令，产出约 60 GB 的 v3 artifact；
3. 起上游 `apps/serve`，加载新 artifact；
4. 验收：单请求 decode 明显高于当前的 121–164 tok/s（上游 4090 实测 228–346）；`--max-concurrency 2`
   顺序发两条长 prompt 都要正常返回（这是我们这支的失败点）；vision 与 thinking 模板正常。

风险集中在两处：上游转换器在 torch 2.11 上是否照常工作，以及上游 serve 的参数面与我们的预设不同
（launcher 预设需要按它的 `--help` 重写）。
## 落地进展：上游引擎在本机跑起来了（2026-12-13）

### 构建（成功）

上游浅克隆到 `E:\workspaces\ai\ninfer-upstream`（depth 1，master，3630 文件），用 VS2022 + CUDA 13.4 配置：

```
cmake -S . -B build-windows -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DNINFER_VCPKG_TREE=<本仓库 build-4080s 的 vcpkg 树> \
  -DCMAKE_PREFIX_PATH=D:/workspaces/c/vcpkg/installed/x64-windows \
  -DPython3_EXECUTABLE=D:\conda\envs\dc\python.exe -DBUILD_TESTING=OFF -DNINFER_BUILD_APPS=ON
```

两个坑，已解决：

1. 上游比本仓库多依赖 **zstd**，本仓库的 vcpkg 树里没有 → 在 `D:\workspaces\c\vcpkg`（classic 模式，
   必须在没有 `vcpkg.json` 的目录里跑）装了 `zstd 1.5.7`，再用 `CMAKE_PREFIX_PATH` 指过去；
2. 上游需要 Python3（生成步骤）→ 指定 `Python3_EXECUTABLE`。

构建产物 `1243` 个目标全部通过：`build-windows\apps\ninfer.exe`（239 MB）、`ninfer-serve.exe`（241 MB）。

### 转换（第一版成功，但量化选错）

```
D:\ComfyUI\.venv\Scripts\python.exe -m tools.convert --model D:\models\Qwen4-35B-A3B \
  --recipe qwen3_8_flash_next_q8 --components text,mtp,ngram \
  --source ngram=D:\models\Qwen4-35B-A3B --out D:\models\qwen4-35b-a3b-q8-ninfer-v3.ninfer \
  --rows-per-chunk 65536
```

- 产物 **55.2 GB**，838 个对象，用时约 **80 分钟**（torch 2.11.0+cu130 工作正常）；
- 组件与架构完全符合上游要求：`Qwen4ExpForCausalLM`（text）、`Qwen4ExpMTP`（mtp）、
  `Qwen4ExpNgramTable`（ngram）——正是上游 `config.cpp` 接受的命名，**先用现成 artifact 的路彻底关闭**。

### 服务端加载（成功）与一个必须纠正的量化决定

起服务后引擎正常加载并回答：

```
weights ready | 35.8 GiB | 5m 29.3s
engine | Qwen4-35B-A3B: experts in host memory, CPU computes missing experts (14 pinned threads, avx-vnni)
engine | Qwen4-35B-A3B: MTP speculative decoding, 3 drafts a round
capacity | KV 32,768 tokens, int8 | runtime 1.47 GiB | free 97.6 MiB
```

回答正确（"Hi" + 思考内容），但 **decode 只有 1.8–4.2 tok/s**：`qwen3_8_flash_next_q8` 的专家是 Q8，
35.8 GiB 放不进 32 GB 显存，只能 host 驻留 + CPU 补算，这条路在本机不可用。

所以速度验收必须用 **Q4/Q5 专家 + 显存放置**：即 `--recipe qwen3_8_flash_next`（gate/up Q4、down Q5、
共享专家 Q8，专家合计约 18.5 GB）+ `--expert-residency device`。第二版转换已启动，
产物 `D:\models\qwen4-35b-a3b-q4-ninfer-v3.ninfer`。

### 待完成

- 第二版（Q4）转换完成后用 `--expert-residency device` 起服务，量 decode tok/s；
- 跑 `--max-concurrency 2` 顺序两条 6k prompt 的验收（本仓库实现的失败点）；
- 把实测数据补进本文档。
## 实测：上游引擎在本机（RTX 4080 SUPER，sm_89）跑通并达标（2026-12-13）

用 Q4 版 artifact（`D:\models\qwen4-35b-a3b-q4-ninfer-v3.ninfer`，40.1 GB，`qwen3_8_flash_next`
recipe：gate/up Q4、down Q5、共享专家 Q8）与环境：

```
expert-residency = device      # 20.7 GiB 权重全在显存，余量 8.47 GiB
kv-dtype         = int8        # KV 32,768 tokens，runtime 1.10 GiB
ngram-residency  = ram         # 关键：默认 disk 会读表，见下
spec             = mtp, draft-tokens = 3
max-concurrency  = 2
```

### 一个必须知道的坑：n-gram 表默认从磁盘读

同一份 artifact、同一台机器，只改 `--ngram-residency`：

| `--ngram-residency` | decode | TTFT（26 token prompt） |
|---|---|---|
| `disk`（默认） | **23.1 tok/s** | 474 ms |
| `ram` | **137.7 tok/s** | 134 ms |

默认每 token 从 20.5 GB 的表文件里读 16 行，磁盘随机读直接压死解码。表 20.5 GB、机器 64 GB 内存，
`ram` 完全放得下。**这条不设，任何 qwen4 速度结论都是错的。**

### 速度（单请求，int8 KV，MTP 3 drafts，接受率约 41%）

| 场景 | prefill | decode | TTFT | total |
|---|---|---|---|---|
| 26 token prompt，128 输出 | 195.5 tok/s | **137.7 tok/s** | 134 ms | 1.1 s |
| 6,045 token prompt，48 输出（冷） | 3.35k tok/s | **170.x tok/s** | 1.8 s | 2.1 s |
| 2,165 token prompt，256 输出 | 3.84k tok/s | **154.0 tok/s** | 565 ms | 2.2 s |

对照本仓库自己的实现（`121–164 tok/s`）：**同一量级，略高**。上游 4090 实测 228–346 是 IQ4_XS 级
量化 + 更成熟的路由/专家内核；我们这个 Q4/Q5 artifact 还没到那个档位。

### 并发验收（本仓库实现的失败点）

`--max-concurrency 2`，同一系统提示（6k token）+ 不同暗号，**顺序发三条**：

```
req#2 A  prompt 6,045  cold            TTFT 1.8s   total 2.1s   prefill 3.35k   decode 170
req#3 B  prompt 6,046  cache 99.5%     TTFT 86.6ms total 336ms
req#4 A2 prompt 6,039  cache 99.6%     TTFT 157ms  total 462ms
```

三条全部正常返回，**没有 cancelled、没有串话**（A 答 ALPHA-7731、B 答 BETA-2210、A2 正确指出没给过暗号）。
同时并发两条也正常（各 0.9 s，cache 99.9%）。这正是本仓库实现里 `pending transaction / lane 重新接纳`
那条路径失败的地方，上游没有这个问题。

### 结论

- **上游路线在本机可行且已跑通**：Windows + sm_89 + CUDA 13.4 构建，Q4 artifact 20.7 GiB 全显存，
  decode 137–170 tok/s，2 并发顺序/同时都正常；
- 与本仓库实现相比：**并发正确性彻底解决**，速度同量级略优；
- 若要冲 200+，下一步是 IQ4_XS 级 artifact（上游 IQ4_XS 在 3090 上 240 tok/s）与 `--draft-tokens` 调参，
  不是代码问题。
## 调参后的最终数字（2026-12-13）

在同一份 Q4 artifact、`--expert-residency device`、`--ngram-residency ram`、int8 KV 下，
只改 MTP 的草稿宽度与概率下限（都加 `--adaptive-mtp`）：

| 配置 | 26 token prompt, 128 输出 | 2,165 token prompt, 256 输出 |
|---|---|---|
| `--draft-tokens 3`（默认） | 137.7 tok/s | 154.0 tok/s |
| `--draft-tokens 5 --draft-min-p 0.5` | **189.8 tok/s**（TTFT 51.9 ms） | 179.2 tok/s |
| `--draft-tokens 7 --draft-min-p 0.6` | 173.5 tok/s | **188.0 tok/s** |

短 prompt 用 5/0.5 更好，长 prompt 用 7/0.6 更好；agent 场景（6k 以上 prompt）推荐后者。
两者都远高于本仓库实现的 121–164 tok/s，且在这个配置下并发复验仍然通过（A/B/A2 三条顺序请求全部正常）。

### 推荐启动配置（本机 32 GB Ada 卡）

```ini
model = D:/models/qwen4-35b-a3b-q4-ninfer-v3.ninfer
host = 127.0.0.1
port = 8083
model-id = qwen4-35b-a3b
max-context = 16384
max-concurrency = 2
kv-dtype = int8
kv-capacity = auto
expert-residency = device
ngram-residency = ram
spec = mtp
draft-tokens = 7
draft-min-p = 0.6
default-max-tokens = 2048
```

启动：`ninfer-serve <artifact> --config <上面这个文件> --adaptive-mtp`
（`--adaptive-mtp` 是开关，INI 里写成 `key = on` 会被当成多余参数。）

### 小坑清单（本机复现过）

1. `--ngram-residency` 默认 `disk` → 23 tok/s；必须设 `ram`（表 20.5 GB，64 GB 内存放得下）。
2. `qwen3_8_flash_next_q8`（Q8 专家 35.8 GiB）放不进 32 GB 卡，host 驻留只有 1.8–4.2 tok/s；
   必须用 `qwen3_8_flash_next`（Q4/Q5 专家，20.7 GiB 全显存）。
3. 构建要额外装 `zstd`（上游依赖，本仓库 vcpkg 树里没有），并用 `-DPython3_EXECUTABLE` 指到 Python3。
4. INI 里的布尔开关要单独走命令行。