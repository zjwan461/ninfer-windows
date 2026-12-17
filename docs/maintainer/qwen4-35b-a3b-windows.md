# Qwen4-35B-A3B 在本机（RTX 4080 SUPER，sm_89）的构建与运行

这份文档记录这条分支的适配内容：引擎代码来自上游 `iamwavecut/ninfer-all`（master，2026-12-09），
本仓库只做 Windows / sm_89 / 本机权重的适配，没有改动 qwen4 的数学实现。

## 1. 构建

前置：VS2022（MSVC 14.44）、CUDA 13.4、Ninja、Python 3.11（`Python3_EXECUTABLE` 供生成步骤使用），
以及一个带 FFmpeg 的 vcpkg 树；上游还依赖 **zstd**，本仓库原有的 vcpkg 树里没有，需要单独装。

```bat
:: 在任意没有 vcpkg.json 的目录里（manifest 模式会拒绝单独装包）
D:\workspaces\c\vcpkg\vcpkg.exe install zstd --triplet=x64-windows
```

```bat
cmake -DNINFER_MEDIA_SOURCES_DIR=<repo>\third_party\media-sources -DNINFER_MEDIA_SOURCES_ONLY=MBEDTLS -P cmake\FetchMediaSources.cmake

cmake -S . -B build-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=89 ^
  -DNINFER_VCPKG_TREE=<带 FFmpeg 的 vcpkg 树> ^
  -DCMAKE_PREFIX_PATH=D:/workspaces/c/vcpkg/installed/x64-windows ^
  -DPython3_EXECUTABLE=D:\conda\envs\dc\python.exe ^
  -DBUILD_TESTING=OFF -DNINFER_BUILD_APPS=ON ^
  -DCMAKE_CUDA_COMPILER=<CUDA v13.4>\bin\nvcc.exe

cmake --build build-sm89 -j 16 --target ninfer-serve ninfer
```

## 2. 转换权重

`D:\models\Qwen4-35B-A3B`（48 文件、105.9 GB、33 个 bf16 分片）用上游转换器；需要 torch 的 Python 3.11：

```bat
D:\ComfyUI\.venv\Scripts\python.exe -m tools.convert --model D:\models\Qwen4-35B-A3B ^
  --recipe qwen3_8_flash_next --components text,mtp,ngram ^
  --source ngram=D:\models\Qwen4-35B-A3B ^
  --out D:\models\qwen4-35b-a3b-q4-ninfer-v3.ninfer --rows-per-chunk 65536
```

- 产物约 **40.1 GB**（text+mtp+ngram），约 80 分钟；架构写成 `Qwen4ExpForCausalLM` /
  `Qwen4ExpMTP` / `Qwen4ExpNgramTable`，正是引擎要求的命名；
- `qwen3_8_flash_next_q8`（Q8 专家 35.8 GiB）**不要用**：32 GB 卡放不下，host 驻留只有 1.8–4.2 tok/s。

## 3. 运行

```bat
build-sm89\apps\ninfer-serve.exe D:\models\qwen4-35b-a3b-q4-ninfer-v3.ninfer ^
  --config configs\qwen4-35b-a3b-4080s.ini --adaptive-mtp
```

`configs/qwen4-35b-a3b-4080s.ini` 的关键项：`expert-residency device`、`ngram-residency ram`、
`kv-dtype int8`、`max-concurrency 2`、`spec mtp`、`draft-tokens 7`、`draft-min-p 0.6`。

**`--ngram-residency` 必须显式设成 `ram`**：默认 `disk` 每 token 从 20.5 GB 的表文件读 16 行，
同一份 artifact 只有 23.1 tok/s，改 RAM 后 137.7 tok/s。表 20.5 GB，64 GB 内存放得下。

## 4. 实测（本机，int8 KV，Q4/Q5 专家全显存）

| 配置 | 26 token prompt, 128 输出 | 2,165 token prompt, 256 输出 |
|---|---|---|
| `draft-tokens 3` | 137.7 tok/s | 154.0 tok/s |
| `draft-tokens 5`, floor 0.5 | **189.8 tok/s**（TTFT 51.9 ms） | 179.2 tok/s |
| `draft-tokens 7`, floor 0.6 | 173.5 tok/s | **188.0 tok/s** |

并发（`--max-concurrency 2`，同一 6k token 系统提示、不同暗号，顺序三条）：

```
A  6,045 tokens  冷启动     TTFT 1.8 s    total 2.1 s
B  6,046 tokens  cache 99.5% TTFT 86.6 ms  total 336 ms
A2 6,039 tokens  cache 99.6% TTFT 157 ms   total 462 ms
```

三条全部正确返回，没有 cancelled、没有串话；同时并发两条同样正常。

## 5. 已知限制

- 本分支的 `qwen4_moe` 实现（`analysis/qwen4-35b-a3b` 分支）不在这棵树上；它和新引擎是两套东西；
- `qwen3_8_flash_next_q8` 与 host/disk 专家放置在本机不可用（32 GB 卡）；
- 上游 `configs/` 里的其它家族配置与本机无关，未验证。
## 6. 仓库内构建的验证记录（2026-12-13，本机）

`feat/qwen4-upstream-engine` 分支（从 main 拉出、覆盖上游代码）在本机构建并运行：

```
build-sm89\apps\ninfer-serve.exe  241 MB
build-sm89\apps\ninfer.exe        239 MB
weights ready | 20.7 GiB | 3m 8.4s
engine | experts in device memory, n-gram table in RAM (19836 MiB)
capacity | KV 32,768 tokens, int8 | runtime 1.10 GiB | free 8.44 GiB
```

| 场景 | 结果 |
|---|---|
| 6,045 token prompt，48 输出（冷） | prefill **4.01k tok/s**，decode **195.1 tok/s**，TTFT 1.5 s |
| 2,165 token prompt，256 输出 | decode **177.8 tok/s**，wall 2.04 s |
| 2 并发顺序三条（A/B/A2） | 全部正常返回，无 cancelled；B/A2 命中 shared prefix 99.5%/99.6%，TTFT 94.6/86.7 ms |

对照：本仓库原来的 `qwen4_moe` 实现在同样场景是 121–164 tok/s，且第二条请求会被静默 cancelled。
## 7. Vision 与 launcher（2026-12-14）

### Vision

带视觉塔的 artifact 用 `--components text,mtp,ngram,vision` 重新转换：

```
E:\models\qwen4-35b-a3b-q4v-ninfer-v3.ninfer   40.9 GB   （组件 text/mtp/ngram/vision）
```

代价与实测：权重从 20.7 GiB 涨到 **21.5 GiB**，显存余量 8.44 → **6.08 GiB**；文本速度不受影响
（同一台机器 decode **181–198 tok/s**，2 并发顺序三条仍全部正常，shared prefix 99.5%/99.6%）。
视觉验收：脚本 `out/vision_accept.py` 现场渲染一张写着 `QWEN 42` 的 PNG，用 base64 data URI 发过去，
模型回答 **"QWEN 42"** —— 视觉通路正常。

对应配置：`configs/qwen4-35b-a3b-4080s-vision.ini`（`vision = true`，模型指向 q4v artifact）。

### Launcher

`tools/launcher` 已对齐上游 CLI：

- 对照 `ninfer-serve --help` 实测：我们原有 48 个开关上游都认，**6 个不认**（`--ngram`、
  `--ngram-max/min/n`、`--ngram-pool-mib`、`--vision-max-tokens`）→ 删除并去掉相关校验；
- 新增上游独有 **20 个**：`--config`、`--expert-residency/cache-mib/dma-share/cpu-threads/host-mib/mirror`、
  `--ngram-table/residency/io/io-depth/ram-mib`、`--no-ngram-table`、`--kv-resident`、`--kv-headroom-mib`、
  `--fast-prefill-kernel`、`--adaptive-mtp`、`--draft-min-p`、`--ngram-draft-tokens`、
  `--lookup-draft-tokens`、`--mtp-attention-window`；
- KV 类型补 `bf16p`/`fp16`，投机后端补 `dspark`/`dspine`，并发上限 8 → 上游的 **64**；
- 三个 Qwen4 预设：32 GB 卡（专家进显存）、32 GB + Vision、16 GB 卡（专家放内存，配
  `configs/qwen4-35b-a3b-16gb.ini`）；artifact 会在模型目录与 `D:/models` 之间自动找到。

自检：预设产出的每个开关都能在 `build-sm89\apps\ninfer-serve.exe --help` 里找到，`py_compile` 通过。

### 注意：上游自带 qwen4 配置用的是他们发布的 artifact

覆盖时上游带来了 `configs/qwen4-35b-a3b.ini`（UD-IQ4_XS，24 GB 卡，262,144 token int8 KV，
**独立 BF16 n-gram 表 artifact**）和 `configs/qwen4-35b-a3b-host.ini`（Q8_0，专家在 34 GB 主机内存）。
我们新增的 `configs/qwen4-35b-a3b-4080s*.ini` 是针对**本地转换的 artifact**（表内嵌）的变体。
若要追上游 3090 上 240 tok/s 的量级，正确的下一步是下载他们发布的 UD-IQ4_XS + 表 artifact 并直接用
`configs/qwen4-35b-a3b.ini`，而不是继续调本地这份转换。
## 8. 大上下文 + host 专家的启动卡死（2026-12-14）

现象（可稳定复现）：`--expert-residency host` 配 `--max-context 262144`（或 65536／32768）+ `--kv-capacity auto`
时，服务打完 `weights ready` 后不再前进，日志出现：

```
wait: thread <id>, 120 s for CUDA device 0 (a stream)
host service of CUDA device 0, last answered 120 s ago: Qwen3.8-Flash-Next host experts:
  requested 328 (tag 40, width 1), prepared 327, completed 327, retired 327, released 327;
  preparing the request for 120 s
```

原因：`--kv-capacity auto` 在没有余量要求时把显存吃满，host 专家的设备端 staging/缓存拿不到显存，
host 专家服务里的那个请求就永远“preparing”。

**可用配方**（本机 32 GB，实测启动 28 秒、KV 262,144 tokens）：

```ini
max-context     = 262144
kv-capacity     = auto
kv-headroom-mib = 4096      ; 关键：给 host 专家的 staging 留出显存
expert-residency = host
ngram-residency  = ram
```

对照：

| 配置 | 结果 |
|---|---|
| host + `kv-capacity auto`，无 headroom，ctx 32k/64k/256k | 卡死（120 s CUDA 等待） |
| host + `kv-capacity auto` + `kv-headroom-mib 4096`，ctx 262144 | **28 秒启动正常**，KV 262,144 int8 |
| host + `--kv-capacity 32768` 且 `--max-context 262144` | 立即报错 `--kv-capacity must be at least --max-context` |
| host + `kv-capacity 8192`（`configs/qwen4-35b-a3b-16gb.ini`） | 28 秒正常启动 |
| device 专家 + `kv-capacity auto` | 正常（默认就有余量） |

`configs/qwen4-35b-a3b-16gb.ini` 用的是最后那种显式小容量写法；要跑长上下文就换上面的 auto + headroom。

## 9. launcher 首页监控（2026-12-14）

两处都坏了，都已修：

1. `/api/monitor` 原来转发旧引擎的 `/monitor/stats`，而上游 serve 只有 `/health`、`/metrics`、
   `/stats`、`/slots`、`/props` —— 那条路由不存在，面板永远是空的。现在改成拉 `/stats` + `/slots`
   并逐项映射成面板认识的形状（prefill/decode 速率用 `throughput_tokens_per_second` 反推累计秒数，
   KV 用 `capacity`/`occupancy`，槽位用 `/slots`）；上游不给草稿计数，那两项显示 “—”。
2. launcher 只探自己记住的端口（默认 8080），而配置里是 8083，于是 `state` 一直是 `stopped`、
   面板显示“未运行”。现在启动时按 `last_values` 恢复 host/port。

实测：用 launcher 的 `/api/start` 起 vision 预设，14 秒进入 ready，`/api/status` 报 pid/端口，
`/api/monitor` 返回 `model=qwen4-35b-a3b, lanes=2, prefill 49 tok, decode 132 tok, KV 32768, slots[…]`。

## 10. 权重发布（2026-12-14）

`E:\models\qwen4-35b-a3b-q4v-ninfer-v3.ninfer`（40.9 GiB，text+mtp+ngram+vision）已上传到
<https://huggingface.co/zjwan461/Qwen4-35B-A3B-NInfer>，同目录带 `.conversion.json`；
该仓库里原来的 `qwen4_35b_a3b_q4e_q8.ninfer`（44.58 GB，我们旧引擎的产物）与失效的 `SHA256SUMS`
已删除。上传经 `http://localhost:11081` 代理完成。
### 补充：面板槽位表与 host 专家的并发约束（2026-12-14）

- 槽位表原来显示 `undefined`：前端读的是 `id` / `processing` / `retained` / `prompt_tokens` /
  `cached_tokens` / `checkpoints`，而映射里给的是 `n_ctx` / `session` 这类上游原始字段名。
  现已按前端字段输出（`checkpoints` 取上游数组的长度）。实测一行：
  `{id: 0, processing: false, retained: true, prompt_tokens: 153, cached_tokens: 153, checkpoints: 1}`。
- `--expert-residency host`（或 `disk`）**要求 `--max-concurrency 1`**：并发 2 启动会报
  `native host experts require concurrency 1` 并退出。launcher 的校验已覆盖这条（选 host/disk 且并发 > 1 直接拦下）。
  这也是为什么 32 GB 显存配置用并发 2 + device 专家，而 host 专家配置必须用并发 1。
### 补充：草稿接受率来自 /metrics（2026-12-14）

面板的“草稿接受率 / 草稿·接受”之前显示 “—”，因为 `/stats` 与 `/slots` 都不给草稿计数。上游把这两个计数器
放在 `/metrics` 里：

```
ninfer:draft_tokens_total           草稿提案数
ninfer:draft_accepted_tokens_total  被接受的草稿数
ninfer:requests_total               已完成请求数
ninfer:prefix_cache_hit_tokens_total 命中前缀缓存的 prompt token
```

launcher 的 `/api/monitor` 现在多抓一份 `/metrics` 并解析这四个值，因此面板能显示真实接受率与命中率。
实测（vision 预设、两次请求）：`requests=2, prompt=55, cached=20, drafted=247, accepted=114`，即接受率 46.2%。
### 补充：速率改成 2 秒滑动窗口（2026-12-17，之前是 6 秒）

之前显示的 prefill/decode 是**启动以来的累计平均**（用 `tokens / 累计吞吐` 反推），所以即使没有请求也一直
有数字、且不会衰减。现在 `/api/monitor` 维护一个 2 秒滑动窗口：每次被轮询时记录一次累计 token 数，
用窗口内的增量除以窗口时长得到速率；窗口里没有增量（空闲）就返回 0。首页每 2 秒轮询一次，所以读数
基本就是最近一个轮询间隔的速率。

窗口只保留 2 秒内的样本，但至少保留上一次样本做基线（2 秒轮询正好落在窗口边界上，只留当前样本会
每两次才出一个读数）；两条样本相隔超过窗口 + 1 秒（页面刚打开、上一次采样在很久以前）时返回 0，
等下一次轮询再算。面板标题读 `/api/monitor` 的 `window_seconds`（“近 2 秒窗口 · 每 2 秒刷新”）。
`累计请求`、`提示词 tokens`、`生成 tokens`、`前缀命中率` 仍然按累计口径；其中“生成 tokens”在窗口改动
时误用了窗口增量 `decode_tokens`，现在用 `generated_tokens`（累计 decode tokens）。

实测（vision 预设，2 秒轮询）：

| 时刻 | prefill | decode |
|---|---|---|
| 空闲 | 0 | 0 |
| 一次请求期间（2.02 s 窗口） | 31 tok / 2.02 s → 15.4 tok/s | 191 tok / 2.02 s → 94.7 tok/s |
| 之后空闲 | 0 | 0 |
## 11. 回归：27B GSQ-RCO 显存占用变高（2026-12-14）

现象：`Qwen3.8-27B-GSQ-RCO-IQ3_S` 在 4080 SUPER 上显存占到 31/32 GiB，比以前高很多。

### 实测（同一模型、同一命令，只改 KV 参数）

命令基线：`--max-context 262144 --kv-dtype fp8 --max-concurrency 1 --spec mtp --draft-tokens 3 --vision`。

| KV 参数 | KV 容量 | runtime | 余量 | 显存占用 |
|---|---|---|---|---|
| `--kv-capacity auto`（默认） | **466,752 tok** | 16.9 GiB | 734 MiB | **31,877 MiB** |
| `--kv-capacity 262144`（= max_context） | 262,144 tok | 10.2 GiB | 6.94 GiB | **25,229 MiB** |
| `auto` + `--kv-headroom-mib 4096` | 374,912 tok | 13.9 GiB | 3.44 GiB | 28,794 MiB |
| 并发 2 + `--kv-capacity 524288` | 启动失败 | — | — | `requires 20326221313 bytes, but only 19173212160 available` |
| 并发 2 + `--kv-capacity 262144` | 262,144 tok | 10.8 GiB | 6.78 GiB | 正常 |

### 结论：不是我改的参数，是 KV auto 的语义不同

- 我这一串提交里**没有动过 `kv_capacity` 的默认值，也没有改 GSQ-RCO 的预设**（`git diff origin/main -- tools/launcher/config.py`
  只多出 `kv_headroom_mib`、`expert_residency`、`config` 和三个 Qwen4 预设）；
- 现在的引擎（上游）`--kv-capacity auto` = **把剩余显存填满，只留 `--kv-headroom-mib`（默认 1024 MiB）**，
  所以单并发、`max-context 262144` 时它也给了 466,752 token——**超出上下文上限的部分根本用不到**；
- 旧引擎（本仓库 main 的 `resolve_kv_capacity`）同样留 1 GiB 余量，但上限受 `maximum_main_page_groups` 约束
  （由 max_context × 并发推出来的页面数），单并发时最多就是 262,144，所以占用停在 25 GiB 左右。

### 怎么回到以前的占用

选一个，都在 launcher 里改参数即可：

- **单并发**：`kv-capacity = max-context`（262144）→ 25.2 GiB、余 6.94 GiB；
- 想保留 auto 但少占：`kv-headroom-mib = 4096` → 28.8 GiB、余 3.44 GiB；
- 并发 2 时显式 `524288` 放不下（20.3 GB > 可用 19.2 GB），要么用 262144，要么让 auto 自己缩。

launcher 现在在"单并发 + kv-capacity=auto 且没填 headroom"时会给出告警，提示这两种做法。
## 12. UD-IQ4_XS + IQ4_NL 表：自己转了一版并实测（2026-12-15）

既然 Unsloth 的 `UD-IQ4_XS` GGUF 已经在 `E:\models\unsloth--Qwen4-35B-A3B-GGUF`，就用上游的
GGUF recipe 直接转了一份（块原样保留，不重新量化），并内嵌 IQ4_NL 表、加了 proposal 头：

```bat
python -m tools.convert --model D:\models\Qwen4-35B-A3B ^
  --recipe qwen3_8_flash_next_gguf --components text,vision,mtp,ngram ^
  --source gguf=<...>\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ^
  --source ngram=<...>\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf ^
  --source vision=<...>\mmproj-BF16.gguf ^
  --device cpu --rows-per-chunk 65536 --name qwen4-35b-a3b --proposal ^
  --out E:\models\qwen4-35b-a3b-iq4xs-ninfer-v3.ninfer
```

转换耗时 **78 秒**（纯块拷贝），产物 **33.16 GB**，组件 `text(含 proposal)`、`mtp`、`ngram`、`vision`。

### 构成对比（q4v vs 新 iq4xs）

| | q4v（自转 safetensors） | iq4xs（Unsloth GGUF） |
|---|---|---|
| 专家 | q4_g64/q5_g64/q6，19.29 GB | IQ4_XS + Q4_K + Q5_K，17.45 GB |
| n-gram 表 | 内嵌 fp8 行，130 B/行，20.80 GB | 内嵌 **IQ4_NL** 行，72 B/行，11.52 GB |
| proposal 头 | ❌ | ✅（`--lm-head-draft` 可用） |
| 设备常驻 | 21.5 GiB | **20.15 GiB** |
| 文件总量 | 43.94 GB | **33.16 GB** |

### 实测（4080 SUPER，int8 KV，专家在显存，表在 RAM，MTP 7 草稿 + adaptive）

| 场景 | q4v | iq4xs |
|---|---|---|
| 加载 | 4.3–14 s | **14 s** |
| 短提示 decode | 193.5–198.1 | **262.0**（接受 48.0%） |
| 3.2k 提示 decode / prefill | 177.8–181.1 / 3.3k | **244.7 / 6.33k**（52.5%） |
| 6.1k 提示 decode / prefill | 192–195 / 3.30–4.01k | **239.7 / 6.41k**（42.5%） |
| 视觉 | QWEN 42 | QWEN 42，decode 265.4 |
| 并发共享前缀 | 99.5–99.6% | 87.6% / 96.0%，TTFT 144–202 ms |
| 显存余量 | 5.8 GiB | 5.84 GiB |

启动日志确认 proposal 头参与草稿：

```
engine | Qwen4-35B-A3B: MTP speculative decoding, 7 drafts a round, through the proposal head
```

已发布到 <https://huggingface.co/zjwan461/Qwen4-35B-A3B-NInfer>（与 q4v 同仓库，文件名 `qwen4-35b-a3b-iq4xs-ninfer-v3.ninfer`；原先的独立仓库已合并删除）。

### 为什么不直接上 DFlash2

DFlash2 需要 RadixArk/incoai 的 drafter 作为独立 `dflash2` 组件；我们这棵树（以及上游 master 的
`qwen4_exp_gguf.py`）都没有给 Qwen4 接这条写入路径，上游是用 `quasar_nvfp4.py` 的 `_collect_dflash2`
做 graft 的。drafter 权重本身公开（`incoai/Qwen4-35B-A3B-DFlash2`），要 graft 需先移植那段逻辑，
并把 target 标识校验跑通（`config.cpp` 会拒掉"为别的目标训练"的 drafter）。
### 补充：launcher 预设与 ini（2026-12-15）

新 artifact 加了一份预设 **「Qwen4-35B-A3B IQ4_XS/IQ4_NL · 32 GB 卡（最快）」**，配
`configs/qwen4-35b-a3b-iq4xs.ini`（16384 上下文、并发 2、vision、专家进显存、表在 RAM、7 草稿 +
adaptive、端口 8083、`kv-capacity auto` + `kv-headroom-mib 1024`）。实测经 launcher 起服务可用：
状态 ready、文本 200、视觉读出 QWEN 42、启动日志 `through the proposal head`、KV 32,768 token int8、
余 5.97 GiB。

**坑：ini 不能带 UTF-8 BOM。** 引擎按行解析配置，BOM 会被当成参数名，启动直接失败：

```
ninfer-serve: unknown argument: -- qwen4-35b-a3b, unsloth ud-iq4_xs ...
```

PowerShell 的 `Set-Content -Encoding utf8` 会写 BOM，仓库里的 ini 一律用无 BOM 的 UTF-8
（`[IO.File]::WriteAllText(..., New-Object Text.UTF8Encoding($false))`）。launcher 的 `validate()` 现在
会在配置文件带 BOM 时报错并提示另存，不用等到启动才发现。
### 补充：预设命名与卡型过滤（2026-12-15）

launcher 的档案下拉框按**卡型过滤内置预设**：前端 `presetCard(name)` 取名字里**最后一个 "·" 之后**
的文字当卡型，只有等于本机卡型（`4080s` / `4090` / `5060Ti`）或名字里**没有 "·"** 的预设才会显示。

所以 Qwen4 的预设最初写成 `… · 32 GB 卡（最快）` 就被当成"别的卡"隐藏了。现在的命名规则：

- 通用预设不写 "·"，例如 `Qwen4-35B-A3B IQ4_XS/IQ4_NL（最快，32 GB 卡）` —— 任何卡型都显示；
- 卡型专用预设把卡型放在**最后一段**，例如 `GSQ-RCO IQ3_S · 4080s`。

另外 `import_presets()` 只会补缺失的名字，预设改名后旧档案会一直留在 `profiles.json` 里；现在启动时
和 `/api/profiles/presets` 会调用 `prune_builtin_profiles()`，把 `builtin=True` 但已不在代码集合中的
条目标掉（用户自己另存的 `builtin=False` 档案不受影响）。本轮清理后 Qwen4 相关档案从 6 条降为 4 条，
顺带移除了两条指向已删除 `out/qwen4_35b_a3b_q4e_q8.ninfer` 的旧档案。
### 补充：DSpine 预设消失的两个原因（2026-12-15）

现象：`Qwen3.8-27B int8 + DSpine · 4080s` 从档案下拉框里消失了。

1. **文件名对不上**：预设里解析的是 `qwen3_8_27b_a8_dspine.ninfer`，而下载目录与磁盘上的文件叫
   `qwen3_8_27b_dspine.ninfer`（在 `E:\models\hf_qwen3_8_27b_a8_dspine\` 下，19.22 GB）。
   `resolve_artifact` 找不到就把路径退回到 `<root>/<name>`，于是 `Path(dspine).is_file()` 为假，
   这两个预设根本不会被生成。
   现在两个名字都认：先找 `qwen3_8_27b_dspine.ninfer`，没有再退回旧名，并且容器目录归一化用实际
   解析到的文件名。

2. **我加的清理逻辑太激进**：`prune_builtin_profiles()` 会把"不在当前预设集合里"的内置档案删掉；
   预设因为上面第 1 点临时不出现时，正在用的档案就被误删了。
   现在只有**权重文件已经不在盘上**的内置档案才会被清理，条件性缺席的预设不会再连带删掉档案。

修复后预设数 21 → 23（DSpine 的 4080s / 4090 两条回来了），档案同样回到 23 条。
### 补充：那个「…（其他卡）」不是预设（2026-12-15）

下拉框里出现的 `Qwen4-35B-A3B · 4080s（其他卡）` 不是任何预设，是前端给"上次选中的档案"留的占位
（`app.js`：当前档案即使被卡型过滤掉也留在列表里，标签加上「（其他卡）」，避免选择被悄悄丢掉）。

它的来源是 `settings.json` 的 `last_profile = "Qwen4-35B-A3B · 4080s"`——那条档案指向已经删除的
`out/qwen4_35b_a3b_q4e_q8.ninfer`，被清理后指针没跟着清，于是成了幽灵条目。

现在启动时会调 `forget_missing_profile()`：`last_profile` 指向的档案不存在就置空并记一行日志，
前端不再补占位选项。
## 13. 架构化改造：不再按显卡型号（2026-12-15）

上游树里**没有 `NINFER_TARGET_SM_COUNT`**（按 SM 数特化编译），一份二进制在运行时按 device
profile 选路由（日志：`device profile nvidia-geforce-rtx-4080-super-sm89: 159 routed keys`）。
所以"每张卡一个构建"没有再存在的理由，整条链路改成按 **算力架构 + 显存档**：

### 构建目录

| 旧 | 新 | 说明 |
|---|---|---|
| `build-4080s` | **`build-sm89`** | 40 系（4080 SUPER / 4090 / 4070 …）通用 |
| `build-4090` | 取消 | 与 sm89 同一份 |
| `build-5060ti` | **`build-sm120a`** | 50 系（5060 Ti / 5080 / 5090 …）通用 |

重命名已有构建树后 CMake 会报 `CMakeCache.txt directory ... is different`；直接把缓存里的旧路径
改一遍也会破坏第三方头文件，**正确做法是重新 configure**（本机约 20 分钟）：

```bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 ^
  -DNINFER_VCPKG_TREE=D:/vcpkg-tree-4080s/x64-windows ^
  -DCMAKE_PREFIX_PATH=D:/workspaces/c/vcpkg/installed/x64-windows ^
  -DPython3_EXECUTABLE=D:\conda\envs\dc\python.exe -DBUILD_TESTING=OFF -DNINFER_BUILD_APPS=ON ^
  -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe"
cmake --build build-sm89 -j 16 --target ninfer-serve ninfer
```

### launcher：按「架构 + 显存」选预设

- 探测：`nvidia-smi --query-gpu=name,compute_cap,memory.total` → `compute_cap 8.9 → sm89`、
  `12.0 → sm120a`；显存四舍五入到 GiB（32760 MiB → 32 GB，向下取整会漏掉 32 GB 档）。
- 预设自带两个字段：`arch`（`None` = 通用）与 `min_vram_gb`；名字里不再出现任何型号，
  只用显存档：`Qwen4-35B-A3B IQ4_XS/IQ4_NL（≥32 GB）`、`GSQ-RCO IQ3_S（≥16 GB）` …
- 过滤在前端 `profileFits()` 里做（结构化字段，不再解析 "·" 后缀）；"显示全部"仍然可用。
- 预设**不写引擎**：`normalize()` 留空时按本机架构解析 `build-sm89` / `build-sm120a`，探测不到再退回
  `build`。
- 推荐项 `suggest_preset()` 按"能装下的最大显存档"挑。

### CI

| workflow | 触发 | 内容 |
|---|---|---|
| `checks.yml` | push main / PR | Python 编译、`tests/launcher`、PS1 语法（无 GPU） |
| `windows-release.yml` | `v*` tag / 手动 | 矩阵 `89` / `120a`，vcpkg（`vcpkg.json` 固定 baseline）+ `scripts/package-release.ps1` 产两个包 |

包名由上游脚本生成：`ninfer-windows-x64-cuda13.4-sm89-<rev>.7z` 与 `…-sm120a-<rev>.7z`，
不再有 `rtx4080s` / `rtx5060ti` 这类卡名。
