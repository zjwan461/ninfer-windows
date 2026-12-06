# 启动器（WebUI）

`start-launcher.bat` 启动一个只在 `127.0.0.1` 上监听的本地 WebUI，用来配置参数、启动/停止
`ninfer-serve.exe`、看日志与运行指标。它**不改动引擎**：只是构造命令行、监督子进程并代理观测
接口，所有推理仍由 NInfer 的 C++ 二进制完成。

## 快速开始

```bat
start-launcher.bat                  :: 默认 8100 端口，自动打开浏览器
start-launcher.bat --port 8101      :: 换 UI 端口
start-launcher.bat --no-browser     :: 不自动开浏览器
```

打开界面后：选一个档案（首次运行会自动导入内置预设）→ 确认模型文件 → 点「启动」。

### 第一次运行：引擎从哪来

启动器只负责编排，真正跑推理的是 `ninfer-serve.exe`。`bootstrap.ps1` 在启动界面前会先找
引擎，顺序是：`NINFER_SERVER` → 上次保存的设置 → 下载过的 release（`%LOCALAPPDATA%\NInfer-Launcher\engine\`）
→ 脚本旁边的 `ninfer-serve.exe` / `dist\**` / `build*\apps\`。

**一个都没找到时**，控制台会问一次：

```
[launcher] No ninfer-serve.exe found yet.
           1) Download the latest release from GitHub (recommended; matches your card)
           2) Point at a local build (ninfer-serve.exe or the build folder)
           3) Skip for now (set it later in the WebUI)
```

- **选 1**：读 `nvidia-smi` 的 `name` 与 `compute_cap` 判断这张卡，从
  `zjwan461/ninfer-windows` 的 latest release 下对应的
  `ninfer-windows-<arch>-<card>-x64-<ver>.zip`，校验 release 公布的
  SHA-256，解压到 `%LOCALAPPDATA%\NInfer-Launcher\engine\<tag>\`，再把 `--engine` 交给
  启动器写入设置。

  卡不在这三张里时**不再直接放弃**，而是按 compute capability 选一个能跑的包：

  | 你的卡 | 选中的包 | 命中方式 |
  |---|---|---|
  | 4090 / 4090 D | `rtx4090`（sm89，128 SM） | 型号命中 |
  | 4080 / 4080 SUPER | `rtx4080s`（sm89，80 SM） | 型号命中（两者差 4 个 SM） |
  | 4070 / 4060 Ti / L4 等其它 8.9 卡 | `rtx4080s` | 同 capability，取同族里 SM 数最小的包 |
  | 5060 Ti | `rtx5060ti`（sm120，36 SM） | 型号命中 |
  | 5090 / 5080 / 5070 Ti 等其它 12.0 卡 | `rtx5060ti` | 同 capability |
  | 30 系（8.6）、Hopper（9.0）、B200（10.x）等 | 无 | 打印针对该 capability 的源码编译命令 |

  **为什么可以这样近似**：compute capability 是硬门槛——引擎在加载前逐位比对，构建也不嵌
  PTX，所以别的 capability 的包根本起不来；而 `NINFER_TARGET_SM_COUNT` 只决定 attention 的
  分片几何，实测把 128-SM 的构建跑在 80-SM 卡上结果一致（`NINFER_4080S_BASELINE.md` 第 1 节：
  37.7 对 37.8 tok/s、3.32k 对 3.31k tok/s），所以近似的包只损失一部分 wave 填充率，不影响
  正确性。同 capability 里优先取 **SM 数最小**的包：分片上限小一些只可能让窄卡少跑一轮 wave，
  而在更宽的卡上少填一些实测是噪声。卡比这个常量宽很多时（例如 5090 用 36-SM 的包）会明确提示
  「只损失一部分宽度」，并给出把 SM 数对齐后的自建命令。
- **选 2**：输入 `ninfer-serve.exe` 的路径，或者直接给构建目录 / release 解压目录
  （会在 `apps\`、`build\apps\`、`bin\` 和其子目录里找）。
- **选 3**：跳过，界面照常起，之后在「模型 / 引擎」里填路径。

选择记在 `%LOCALAPPDATA%\NInfer-Launcher\engine-choice.json`，下次不再问；删掉这个文件
就能让引导重来。非交互场景（脚本、CI）设 `NINFER_LAUNCHER_NO_PROMPT=1` 直接跳过提问。

## Python 从哪来

启动器需要 Python 3.10+（依赖 fastapi / uvicorn / httpx）。`tools/launcher/bootstrap.ps1`
按下面的顺序找一个可用的解释器：

1. 环境变量 `NINFER_LAUNCHER_PYTHON` 指定的解释器；
2. 之前自动下载的绿色版（`%LOCALAPPDATA%\NInfer-Launcher\runtime\python`）；
3. Windows 的 `py` 启动器（`py -3.13 / -3.12 / -3.11 / -3.10`）；
4. PATH 上的 `python` / `python3`；
5. 常见安装位置（python.org 安装器、miniconda/anaconda、miniforge、scoop）；
6. PATH 上的 `conda`（`conda info --base` 与其 env 列表）。

**都找不到时自动下载 python.org 官方绿色版**（`python-3.11.9-embed-amd64.zip`，约 11 MB），
解压到 launcher 私有目录、打开 `site-packages`、用 `get-pip.py` 装 pip，再把依赖装进这个私有环境。
系统 Python 不会被改动；整个过程只发生一次，之后直接复用。

| 环境变量 | 作用 |
|---|---|
| `NINFER_LAUNCHER_PYTHON` | 强制指定解释器路径 |
| `NINFER_LAUNCHER_HOME` | launcher 数据目录（默认 `%LOCALAPPDATA%\NInfer-Launcher`） |
| `NINFER_LAUNCHER_PYTHON_VERSION` | 绿色版版本（默认 `3.11.9`） |
| `NINFER_LAUNCHER_PYTHON_URL` | 直接指定 embeddable zip 的 URL |
| `HTTPS_PROXY` / `HTTP_PROXY` | 下载 Python 与 pip 依赖时使用的代理 |

下载慢时先设代理再启动，例如：

```bat
set HTTPS_PROXY=http://127.0.0.1:7897
start-launcher.bat
```

## 界面

| 标签 | 内容 |
|---|---|
| 总览 | 状态卡片（已停止/加载中/运行中/已崩溃/外部实例）、当前命令行、显存占用（显卡型号、占用横条超过 75% 转黄、超过 90% 转红）、`/v1` `/monitor` `/metrics` `/health` 链接、prefill/decode 速率、KV 页占用与容量、主机 KV、槽位占用、上下文上限/草稿窗口、提示词与生成 tokens、前缀命中率、草稿接受率、实例 PID/端口/运行时长/日志文件、槽位与最近请求 |
| 配置 | 按组生成的参数表单（常规项直出、高级项折叠）、档案管理、命令行预览、校验结果 |
| 下载 | 从 Hugging Face（或镜像）拉取 `.ninfer` 产物：内置官方清单、自定义 `owner/name`、断点续传、进度/速度/剩余时间、完成后一键设为当前模型 |
| 日志 | serve 实时日志（SSE）+ 启动器事件，关键词过滤、暂停、下载 |
| 测试 | 向运行中的 serve 发一次聊天请求，流式显示思考与回答，并给出 `timings`（prefill/decode tok/s、缓存复用、草稿接受） |

启动前会显示**完整命令行预览**；未填写的参数不会出现在命令行里，交给 serve 用自己的缺省值。

## 下载模型

「下载」页把产物清单做成了下拉：**Bonsai 2.5 27B（推荐）**、Bonsai 2.5 27B 纯文本、
Bonsai 2 27B、Qwen3.8-27B int8 prefill（带 MTP 与 DFlash2）、Qwen3.8-27B + DSpine、
Qwen3.8-27B GSQ-RCO（IQ3_S / IQ3_XXS / IQ2_S）、Qwen4-35B-A3B；也可以选「自定义」填任意
`owner/name` + 仓库内文件名。

Qwen4-35B-A3B 来自 `zjwan461/Qwen4-35B-A3B-NInfer`，是 GDN + QSA 稀疏注意力 + 256 专家 MoE
+ 超连接（hyper-connection）+ PLE 的混合架构，原生支持 1M 位置。下载项是一个自包含的单文件
`qwen4_35b_a3b_q4e_q8.ninfer`（44.58 GB，专家 q4（down q5、34/38/39 层 q6）、稠密 q8，另含
131 072 行的 proposal 头，v3 容器不再分片），放在下载根目录即可加载。权重约 20 GiB，16 GB 卡放不下；内置预设
只给 24 GB 以上的两档（`--kv-dtype bf16`，稀疏注意力按 bf16 K + fp16 V 存储；`--spec mtp
--draft-tokens 3`，35B 实测接受率 45 %–75 %；勾选「lm-head 草稿」用 artifact 内的
proposal 头（等价 `--lm-head-draft`），`--ngram chain` 则把 MTP 草稿与历史 n-gram 续写串联）。
除 bf16 外，QSA 稀疏路径也支持 `--kv-dtype fp8`、`int8`、`nvfp4`、`k8v4`、`rk8v4`、`rk4v4`
（fp8/int8 已在 4080 SUPER 上与 bf16 对齐到同一 token；nvfp4 及以上需要 sm_120a 或有 5090 级显卡
再验收）；`rk4v4-e8`/`rk2v4-e8` 的 E8 格码解码尚未接入，会以明确错误拒绝。

GSQ-RCO 的三个产物来自 `zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer`，保留 llama.cpp 的 ggml 块
（IQ3_S/IQ4_XS/IQ3_XXS 混合，3.5 bpw 一档，其余两档更小）。每一档都是**一个全功能文件**：
文本、视觉塔（来自发布包的 mmproj）、MTP 草稿和 indexed proposal head 同在，所以不再有 `-mtp`
或 `-vl` 后缀：`...-IQ3_S.ninfer`（13.67 GB，下载页默认项，带内置预设）、
`...-IQ3_XXS.ninfer`（12.07 GB）、`...-IQ2_S.ninfer`（11.66 GB）。它们需要含 GGUF 块支持的
引擎构建（0.8.0 起合并进 `main`，此前在分支 `feat/gsq-rco`），上游构建载入即报未知格式。

16 GB 卡上 IQ3_S 的实测上限（`--kv-dtype rk4v4-e8`）：加 `--spec mtp` 时 49152 token × 并发 2
是能启动的最大组合；不开投机可以到 81920；加 `--spec mtp --vision` 时 32768 × 并发 1 可启动。
两档更小的产物会多腾出 1.5–1.9 GiB，可以把 `--max-context` 往上抬，具体值在目标卡上实测。
`--kv-capacity auto` 会多留 1 GiB 余量，在这种紧配置下反而起不来，所以预设和脚本都写了显式的
token 数。

Bonsai 2.5 的产物来自 `zjwan461/bonsai2.5-27b-ninfer`，同一仓库有四个尺寸：`bonsai25-VL-MTP.ninfer`
（7.05 GB，文本+视觉+MTP，下载页默认项）、`bonsai25-VL.ninfer`（6.24 GB，文本+视觉）、`bonsai25-MTP.ninfer`
（6.75 GB，文本+MTP）、`bonsai25.ninfer`（5.94 GB，纯文本）。下载页的体积一律按 Hugging Face
文件页的十进制 GB 显示（同一文件换成 GiB 会显示成 6.56，容易被当成两个数对不上）。

- 走 `https://huggingface.co/<repo>/resolve/main/<file>`；镜像可选 `hf-mirror.com` 或自定义端点
  （上一次选择会记进 `settings.json` 的 `hf_endpoint`）；
- 传输由启动器自己走 HTTP `Range`（`tools/launcher/transfer.py`，`httpx` 多连接并行）：文件按
  32 MiB 切成分段，最多 8 路连接同时下载，每段写自己的 `<file>.part-<i>`）；字节一落盘就是断点。
  不再使用 `huggingface_hub` / `hf_xet`——它每次尝试都写随机命名的临时文件、退出时删掉，
  暂停之后只能从 0 重来；
- 传输跑在**子进程**里，进度通过 JSON 文件回传。这样做是为了让暂停立刻生效：直接结束子进程，
  已写进各 `.part-*` 的字节原样保留；
- **暂停/继续**：`下载中` 点「暂停」会结束传输子进程，已下载的字节留在 `<file>.part-<i>` 里，
  状态变为 `已暂停`（实测 1 秒内生效，字节数冻结）；点「继续」起一个新的子进程，每段按自己的
  当前大小续传，进度不会归零。失败或取消的任务同样可以续传；「清除」会连同全部分段一起删掉；
- 从旧版升级时，模型目录里已有的单文件 `<file>.part` 会自动拆成分段文件接着传，不会丢掉之前
  下载的字节；
- **关掉启动器不丢任务**：作业表写在 `downloads.json` 里（进度每 2 秒落盘一次），重新打开启动器后
  历史任务原样回来——下完的显示`已完成`，上次还在跑的恢复成`已暂停`（进程都没了，不可能还在跑），
  点「继续」就接着传；目标文件其实已经完整的记录会被直接认成`已完成`。旧版 `huggingface_hub`
  留下的 `.cache/huggingface/download/*.incomplete` 无法确认内容是否连续，不再复用；
- 进度条显示 已下载/总量、EMA 速度与剩余时间；已下载字节数就是各分段文件的实际总大小，不会
  出现「页面显示 100%、文件却没落地」；任务最多两个并发，可取消（保留已下载部分）或清除；
- 下载完成点「设为当前模型」会把文件路径写进配置页的模型字段并刷新能力提示。

**代理**：页面提供「使用代理」开关 + 地址输入（例如 `http://127.0.0.1:7897`）。留空表示直连；
填了就写进 `HTTPS_PROXY`/`HTTP_PROXY`，并作为 `httpx` 的代理传给下载子进程。选择和地址记进
`settings.json` 的 `hf_proxy`，下次打开保持。

首次运行 `start-launcher.bat` 时 bootstrap 会安装 `fastapi`/`uvicorn`/`httpx`；已有环境里缺依赖时
也会自动补装（import 探测会失败，走一次 pip install）。

清单里的产物全部来自 `zjwan461/*` 这一组自建仓库，不再引用上游作者的仓库：Bonsai 2.5 / Bonsai 2 /
Qwen3.8 int8（带 MTP 与 DFlash2）/ Qwen3.8 + DSpine / GSQ-RCO 三个量化（IQ3_S、IQ3_XXS、IQ2_S）。
每一档产物都有配套的内置预设，按卡型各一份（GSQ 三档 × 三张卡都在内）；只有装在同一目录下的
artifact 才能直接启动，缺哪个就先把对应文件放进模型目录。启动器只覆盖 Bonsai 与 Qwen3.8 这两条线——
Swift 微调、Qwen3.6-35B-A3B（MoE）以及需要 BF16 prefill 的官方产物都不在清单里，需要它们请用
「自定义」填仓库与文件名，参数自行配置。

## 启动前预检

顶栏「启动」左边会显示一条估算：`预检 5.6/6.6 GiB` —— 左边是这次启动大概要预留的**运行时**显存
（不含权重），右边是扣掉权重、`--kv-capacity auto` 的 1 GiB 余量和 512 MiB 安全余量之后还剩多少。
绿色表示够、红色表示不够（鼠标悬停给出差多少以及调小哪些参数的建议）；读不到 artifact 大小时显示
「预检不可用」，不猜。

旁边的 **推荐上下文** 按钮按同一套估算反推出「能启动且尽量大」的 `--max-context`（4096 对齐，
上限取 artifact 声明的 `max_position_embeddings`），点一下就写进表单。

估算用的是一组实测反推的系数，不是引擎的精确规划：固定开销 ~1.36 GiB，再按「每 token × 每序列
8.7 KiB」增长；系数由 27B 混合架构（48 GDN + 16 全注意力）上 32 k×2 = 1.86 GiB、98 k×2 =
2.93 GiB、131 k×2 = 3.46 GiB 三点拟合而来，带投机后端再加 ~0.2 GiB。换架构（MoE、别的 KV 头数）
时它会偏保守或偏乐观，界面始终只当提示、不阻止启动。

## 参数分组

| 组 | 关键参数 |
|---|---|
| 模型 | `--model-id`、`--vision`、`--vision-max-tokens`、`--chat-template` |
| 容量 | `--max-context`、`--kv-capacity`（auto/整数）、`--kv-dtype`、`--max-concurrency`（1–8）、`--max-pending-requests`、`--pending-timeout-ms` |
| 性能与投机解码 | `--prefill-chunk`、`--spec mtp/dflash/dflash2`、`--draft-tokens`、`--lm-head-draft`、`--ngram chain`（及子参数）、`--no-cuda-graph` |
| KV 与会话缓存 | `--device-state-slots`、`--host-state-slots`、`--host-kv-mib`、`--no-prefix-reuse`、长锚点与 Responses 存储上限（高级） |
| 请求默认值 | `--default-max-tokens`、`--default-thinking-budget`、`--preserve-thinking`、`--no-thinking`、采样器覆盖（高级） |
| 网络、日志与媒体 | `--host`、`--port`、`--api-key`、`--cors`、`--log-level`、请求日志、媒体缓存上限（高级） |

参数名与合法值以 `ninfer-serve.exe --help` 为准；已退役的 `--turn-checkpoints` 不出现在界面里。

### 自定义参数

表单没收录的开关（未来的新参数，或一次性的实验 flag）可以在「自定义参数」里逐行添加：
`--flag` + 可选值。它们按界面顺序追加在表单参数之后、`额外参数` 之前，随档案一起保存。

- flag 必须以 `--` 开头且只含字母数字与连字符，否则校验报错；
- 与表单字段重名（例如又写一条 `--port`）会给出警告——命令行里会出现两次，serve 只认最后一条；
- 未知 flag 由 serve 在启动时拒绝（`unknown option`），删掉那一行即可，不会影响其它参数。

界面会做这些校验（阻止启动）：并发必须是 1–8；选了 `--spec` 必须填 `--draft-tokens`（DFlash2 为
1–15）；`--auto-save-evicted` 需要 `--slot-save-path`；`--default-thinking-budget` 不能与
`--no-thinking` 同用。以下只提示不阻止：`--draft-tokens` 没配 `--spec`、n-gram 子参数没开
`chain`、`--vision-max-tokens` 没开 `--vision`、`--greedy` 与 temperature 同时设置。

### artifact 能力校验

`--spec`、`--vision`、`--lm-head-draft` 都要求 `.ninfer` 产物里带对应组件；缺失时引擎在加载阶段
直接 `FATAL ... missing component <name>`，整个启动白跑一次。启动器读产物的目录 JSON（复用
`tools/artifact` 的读取器，不解析权重），在模型文件下方显示组件，并在表单里禁用不可用项：

| 参数 | 需要的组件 |
|---|---|
| `--spec mtp` | `mtp` |
| `--spec dflash` | `dflash`（v1，面向 35B-A3B 产物） |
| `--spec dflash2` | `dflash2` |
| `--vision` | `vision` |
| `--lm-head-draft` | `text` 组件里的 `proposal` 段（不是顶层组件） |

形状示例：`bonsai2-27b.ninfer` 只有 `mtp`/`text`/`vision`，所以 Bonsai 只能
`--spec mtp`；`qwen3_8_27b_a8.ninfer` 带 `mtp` 与 `dflash2`，可用 `--spec dflash2`，但
`--spec dflash` 会被拒绝。`--max-context` 也会对照产物声明的 `max_position_embeddings` 校验，
超过直接报错而不是等 serve 拒绝。

**视觉默认打开**：用户自己换到一个带 vision 组件的产物时，`--vision` 会自动勾上并提示（并从此刻起
让 `--vision-max-tokens` 显现）；用户手动取消过的那一个产物会被记住（按路径），再选回来不会又勾上。
载入预设属于程序改值，不触发这个自动勾选——预设想关就得关。

不支持的能力不是"灰一下"就算：**切换模型时表单会自动纠正**已选的值（例如从 Qwen 的
`--spec dflash2` 切到 Bonsai 会自动改成 `--spec mtp`，并提示原因；`--vision`/`--lm-head-draft`
在不支持的产物上会被取消勾选），避免留下一个"看起来能选、启动必失败"的组合。

## 档案（profile）

- 档案 = 一整套参数（含引擎路径与模型文件），保存在
  `%LOCALAPPDATA%\NInfer-Launcher\profiles.json`；
- 首次运行自动导入内置预设，对应仓库的 `start-*.bat`：
  `Qwen3.8-27B int8 · 4080s/4090`、`Bonsai2.5-27B VL · 4080s/4090/5060Ti`、
  `Bonsai2-27B VL · 4080s/4090/5060Ti`、`GSQ-RCO IQ3_S/IQ3_XXS/IQ2_S · 4080s/4090/5060Ti`
  （DSpine 的两个预设只在装了对应 artifact 时出现）；
- **按卡型过滤预设**：下拉里默认只列本机卡型的内置预设（名字里 `·` 后面那段与
  `/api/profiles` 返回的 `card` 比对），旁边的 **显示全部 / 只看本机** 按钮切换；选择记在浏览器
  localStorage。**自己保存的档案永远显示**，当前选中的档案即使属于别的卡型也会保留（标注「其他卡」）；
  识别不出显卡时按钮禁用、预设全列；状态行会写 `7/19 个档案 · 已隐藏 12 个其他卡型的预设（4090/5060Ti）`；
- **默认有选择**：从没手动选过时，按显卡推荐一个预设并顺手载入（状态行注明「已按显卡自动选择」）；
  之后每次「载入」都会把选择写进 `settings.json` 的 `last_profile`，下次打开界面自动选回同一个档案——
  即使它属于别的卡型，也会作为「其他卡」留在列表里被选中，不会退化成一个空的「（未命名配置）」；
- **卡不在覆盖范围内**：型号没认出来时按显存归到**最接近且更保守**的一档（≤20 GiB → 16 GB 档、
  20–40 GiB → 24 GB 档、≥40 GiB → 32 GB 档；往上归类只会在启动时报显存不足），状态行用琥珀色提示
  「已按显存归到 X 档，启动前建议核对」；显存低于 12 GiB 时改为提示「低于预设覆盖范围」并且
  **不自动套用**预设（那套上下文/并发是按 16 GB 卡算的），由用户自己调 `--max-context` /
  `--max-concurrency`；`nvidia-smi` 读不到时不猜、预设全列、过滤按钮禁用；
- **按显卡自动选预设**：第一次打开（还没有「上次使用」）时读 `nvidia-smi`，先按型号认
  （4080/4090/5060），认不出再按显存分档（≤20 GiB → 16 GB 档，≥40 GiB → 旗舰档，其余按 24 GiB 档），
  然后载入对应的 2.5 预设并提示原因。型号与显存都读不到时不猜，保持原样；用户手动选过之后
  就不再自动切换。
- 支持另存为、删除、恢复内置预设；「导出 .bat」会生成与 `start-*.bat` 同形的脚本，
  可继续用 `NINFER_SERVER` / `%*` 覆盖；
- `start-*.bat` **仍然是独立可用的**：不装 Python、不开 launcher 也能直接起 serve。为了不让
  这两份参数各写各的，`tests/launcher/test_config.py` 里有一条测试把每个脚本的固定参数与对应预设
  逐项比对（顺序不敏感，内容必须一致）——改了一边而忘了另一边会直接测试失败。

## 进程生命周期

```
STOPPED ──启动──▶ STARTING ──/health 通过──▶ READY ──停止──▶ STOPPED
                      └──进程退出非 0──▶ CRASHED
端口已被外部进程占用 ──▶ EXTERNAL（只观测：可看健康与监控，无日志、无停止权）
```

- serve 的 stdout/stderr 直接重定向到 `%LOCALAPPDATA%\NInfer-Launcher\logs\serve-<时间戳>.log`，
  界面通过 SSE 实时展示；launcher 意外退出时 serve 不会因断管报错，日志也已落盘。
- 就绪判定：每秒轮询 `GET /health`；20 GB 的 artifact 首次加载通常需要几十秒，期间显示「加载中」。
- 停止：先 `terminate`，10 秒未退出再用 `taskkill /T /F` 结束进程树并复核 PID 消失；仍未退出时界面报错而不是显示「已停止」，手动停止不会被误记为「崩溃」。
- 若端口被别的 `ninfer-serve.exe` 占用（例如手动跑的 `.bat`），页面会提示占用 PID，
  可以只观测、改端口，或在确认进程名后一键结束它。
- launcher 退出不会杀掉 serve：关掉界面后服务继续提供 API，下次启动自动进入只观测模式。

## 数据与状态

| 路径 | 内容 |
|---|---|
| `%LOCALAPPDATA%\NInfer-Launcher\profiles.json` | 参数档案与上次使用的档案 |
| `%LOCALAPPDATA%\NInfer-Launcher\settings.json` | UI 端口、引擎路径、模型目录、上次启动参数 |
| `%LOCALAPPDATA%\NInfer-Launcher\downloads.json` | 下载作业表（跨重启恢复、断点续传用） |
| `%LOCALAPPDATA%\NInfer-Launcher\logs\serve-*.log` | 每次启动的 serve 原始日志 |
| `%LOCALAPPDATA%\NInfer-Launcher\runtime\python` | 自动下载的绿色版 Python 与依赖 |

## 验证与排查

```bash
# launcher 自身的单元测试（参数构造、校验、档案读写、进程状态机、日志总线）
python -m pytest tests/launcher -q
```

- 界面打不开：确认 8100 未被占用；重复启动只会打开已有实例的页面。
- 依赖装不上：设置 `HTTPS_PROXY` 后重试，或手动
  `"%LOCALAPPDATA%\NInfer-Launcher\runtime\python\python.exe" -m pip install -r tools/launcher/requirements.txt`。
- 想看 serve 到底收到什么命令行：总览页「当前命令行」或配置页「命令行预览」，与
  `logs\serve-*.log` 首行一致。