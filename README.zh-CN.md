# NInfer Windows 版

[English](README.md) | **简体中文**

> [JGamboa/ninfer-4090-windows](https://github.com/JGamboa/ninfer-4090-windows) 的个人分支，
> 维护于 [zjwan461/ninfer-windows](https://github.com/zjwan461/ninfer-windows)。
> 另在 32 GB 的 RTX 4080 SUPER 上做过完整测量：**[NINFER_4080S_BASELINE.md](NINFER_4080S_BASELINE.md)**
> —— decode 74.9 tok/s（MTP k=3）、prefill 3.37k tok/s、262144 上下文占 29.5 GB，并得出「80-SM
> 常量在这张卡上没有可测差异」这一结论。

> 相对上游的改动：目标架构与 SM 数变成构建选项，同一份源码可以构建出 RTX 4090（`sm_89`，128 SM）、
> RTX 4080 SUPER（`sm_89`，80 SM）或 RTX 5060 Ti 16 GB（`sm_120a`，36 SM）的二进制。其余都是继承来的
> 工作，各自的贡献见[血统与致谢](#血统与致谢)。

## 最快上手

预编译二进制 + 一个模型文件 = 一个跑起来的服务。源码构建、其它产物和全部参数见
[快速开始](#快速开始)。

**1. 解压对应显卡的包**（[最新 release](https://github.com/zjwan461/ninfer-windows/releases/latest)）：
RTX 4090 取 `…-sm89-rtx4090-…`，RTX 4080 / 4080 SUPER 取 `…-sm89-rtx4080s-…`，
RTX 5060 Ti 16 GB 取 `…-sm120-rtx5060ti-…`。只需要 NVIDIA 驱动 595 或更新，外加
[VC++ 2015-2022 x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)——CUDA runtime 已经
编进可执行文件里。表里没有的卡可以跑「同一 compute capability 下最接近」的那个包，
`start-launcher.bat` 会自动替你选。

**2. 拿一个模型。** 用 launcher 的下载页，或直接拉：

```bat
:: 24 GB 及以上（RTX 4090 / 4080 SUPER）
hf download zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer qwen3_8_27b_a8.ninfer --local-dir models

:: 16 GB（RTX 5060 Ti）；20 GB 的 int8 产物放不下
hf download zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer --local-dir models
```

**3. 启动。** 两种方式，同一个引擎：

```bat
start-launcher.bat
```

会在 <http://127.0.0.1:8100> 打开本地 WebUI：选一个档案、点「启动」，日志、显存和吞吐实时可见。
机器上没有 Python 时它会自己装一份。也可以跳过 UI 直接起档案：

```bat
start-qwen38-rtx4090.bat models\qwen3_8_27b_a8.ninfer
start-gsqrco-rtx5060ti.bat models\Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer
```

两种方式都会在 <http://127.0.0.1:8080/v1> 提供 OpenAI / Anthropic 兼容接口：

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"qwen3.8-27b\",\"messages\":[{\"role\":\"user\",\"content\":\"用一句话解释 KV 缓存。\"}]}"
```

权重驻留之后 `GET /health` 就会返回；任何可执行文件加 `--help` 都能列出全部参数。

## 概览

一个专为**单张 NVIDIA 卡**写的 C++20/CUDA 推理引擎——RTX 4090（`sm_89`，128 SM）、
RTX 4080 SUPER（`sm_89`，80 SM）或 RTX 5060 Ti 16 GB（`sm_120a`，36 SM），构建时用
`CMAKE_CUDA_ARCHITECTURES` 与 `NINFER_TARGET_SM_COUNT` 选定——原生跑在 **Windows 11** 上
（MSVC + CUDA，不用 WSL、不用 Docker）。它通过 CLI 和 OpenAI / Anthropic 兼容的 HTTP 服务提供
同一套 27B 架构的三个模型：原生 `.ninfer` 产物，以及（0.8.0 起）就地相乘的 llama.cpp GGUF 块，
所以混合 3.5 bit 的 GSQ-RCO 版本能跑在 16 GB 卡上。

| 模型 | 产物 | 体积 | decode（MTP） | 最佳 decode | prefill（`pp2048`） |
|---|---|---:|---:|---:|---:|
| **Ternary Bonsai 2 27B**（Prism ML，三元权重，文本 + 视觉） | [zjwan461/bonsai2-27b-ninfer](https://huggingface.co/zjwan461/bonsai2-27b-ninfer) | 6.56 GiB | **218 tok/s** | **532 tok/s**（MTP + n-gram） | **6,027 tok/s** |
| **Qwen3.8-27B，int8 prefill**（推荐） | [zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer](https://huggingface.co/zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer) | 19.0 GiB | **120 tok/s** | **289 tok/s**（MTP + n-gram） | **5,790 tok/s** |
| **Qwen3.8-27B**，官方产物（上游） | [neroued/Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | 19.0 GiB | 120 tok/s | 289 tok/s；211 tok/s（DFlash2，代码） | 2,762 tok/s |
| **Swift 1.5 Qwen3.8-27B**（UkisAI 微调，思考更少，上游），int8 prefill | [jgamboa/Swift-1.5-Qwen3.8-27B-NInfer-4090](https://huggingface.co/jgamboa/Swift-1.5-Qwen3.8-27B-NInfer-4090) | 19.0 GiB | 与 Qwen3.8 相同 | 难题上每答少用 27 % token，准确率不变 | 与 Qwen3.8 int8 相同 |
| **Qwen3.8-27B GSQ-RCO**（llama.cpp GGUF 块，3.5 bpw，文本 + 视觉 + MTP + proposal head）¹ | [zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer](https://huggingface.co/zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer) | 12.7 GiB | 51.4 tok/s | 51.4 tok/s（MTP 2） | 545 tok/s |

¹ 在 16 GB 的 RTX 5060 Ti 上测得，不是 4090：这个产物存在的意义就是让 27B 模型塞进 16 GB 卡。
表里其它行都是 4090 参考值；另外两张卡单独测量，见下文
[RTX 4080 SUPER](#rtx-4080-super-80-sms-32-gb) 与
[NINFER_5060TI_BASELINE.md](NINFER_5060TI_BASELINE.md)（8192 上下文下，无投机 decode 59.2 tok/s、
MTP k=2 111.5 tok/s；131072 × 2 条 lane 规划占用 8.88 GiB）。4080 SUPER 那份文档还包含逐 Op 的
带宽数据、上下文/并发矩阵，以及测量过程中发现的两个 bug。

两个 Qwen3.8-27B 文件持有逐字节相同的权重；int8-prefill 那个让 prompt 处理跑在 int8 张量核上
（快 1.7-1.9 倍，decode 不变，质量在噪声内相同）。在同一张卡、同一份 Qwen3.8-27B BF16 检查点上与
官方 llama.cpp 对比（Q4_K_M GGUF），NInfer 的 prefill 快 1.8-2.0 倍，无投机时 decode 快 1.1 倍，
MTP 3 下快 1.2-1.3 倍（[对比](#qwen38-27b)）。

Swift 1.5 是 UkisAI 基于 Qwen3.8-27B 的另一个微调，专门训练成「少想一些」。用模型卡给的采样参数、
开启思考时，它在六道难题上比基座 Qwen3.8 少用 27 % token（各三次种子，两者均 18/18 正确），主要
是砍掉了最长的那些推理；decode 略快（129.8 对 121.8 tok/s），因为 MTP 接受率更高。它的许可证对
超过某个营收阈值的商用有限制，详见模型卡与
[WINDOWS_PORT.md](WINDOWS_PORT.md#sampled-comparison-swift-15-against-base-2026-09-26)。

两个模型都能在 24 GB 上跑满 262K 上下文（单个会话）；在 32 GB 卡上同样的 262144 能放两个会话，
而 host 内存溢出相关的开关不计入这个预算。

## 目录

- [最快上手](#最快上手)
- [概览](#概览)
- [快速开始](#快速开始)
- [服务接口](#服务接口)
- [参数选择](#参数选择)
- [性能](#性能)
- [基准测试与验证](#基准测试与验证)
- [工作原理](#工作原理)
- [转换模型](#转换模型)
- [限制](#限制)
- [文档](#文档)
- [血统与致谢](#血统与致谢)
- [许可证](#许可证)

## 快速开始

### 环境要求

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4090（`sm_89`，128 SM，24 GB）、RTX 4080 SUPER（`sm_89`，80 SM，16/32 GB）或 RTX 5060 Ti 16 GB（`sm_120a`，36 SM）。一次构建只服务一张卡：把 `CMAKE_CUDA_ARCHITECTURES` 设为 `89` 或 `120a`，`NINFER_TARGET_SM_COUNT` 设为该卡的 SM 数。 |
| 系统 | Windows 11 x64 |
| 工具链 | Visual Studio Build Tools + MSVC（2026 验证）、CUDA 12.8 或更新（13.4 验证）、CMake 3.28+、Ninja |
| 依赖库 | [vcpkg](https://github.com/microsoft/vcpkg)（`curl`、`ffmpeg`、`pkgconf`，按 manifest 安装） |
| 下载工具 | [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli)（`pip install -U huggingface_hub`）或浏览器 |

### 1. 获取二进制

**预编译（最省事）：** 从[最新 release](https://github.com/zjwan461/ninfer-windows/releases/latest)
下载对应显卡的包并解压。可执行文件、DLL、每个档位一组 launcher 以及许可证都会落在一个文件夹里；
下面第 3、4 步就以那个文件夹为工作目录。

| 压缩包 | 解压后目录 | 显卡 |
|---|---|---|
| `ninfer-windows-sm89-rtx4090-x64-<version>.zip` | `sm128-rtx4090/` | RTX 4090 |
| `ninfer-windows-sm89-rtx4080s-x64-<version>.zip` | `sm80-rtx4080s/` | RTX 4080 SUPER |
| `ninfer-windows-sm120-rtx5060ti-x64-<version>.zip` | `sm36-rtx5060ti/` | RTX 5060 Ti 16 GB |

每张卡一个包，是因为三个档位合起来超过了 GitHub release 单个资产 2 GiB 的上限。二进制只能在
它被编译的目标架构上运行，所以务必取与你的卡匹配的那个包：两个 `sm_89` 与 `sm_120a` 之间不能互换。
RTX 5060 Ti 的包里带 Bonsai 与 GSQ-RCO 两套 launcher，因为 15.9 GiB 的 Qwen3.8-27B 权重重不下 16 GB。
GSQ-RCO 是 0.8.0 随 GGUF 块路径一起进来的，所以 0.7.0 的那张卡包只带 Bonsai 一套；更早的 0.6.1
资产只有两个 `sm_89` 目录，拿着这两者之一的 RTX 5060 Ti 用户要从源码构建：
`-DCMAKE_CUDA_ARCHITECTURES=120a -DNINFER_TARGET_SM_COUNT=36`。

**或者从源码构建。** 在「x64 Native Tools」命令提示符里（或先运行 `vcvars64.bat`），确保 CUDA 在
`PATH` 上：

```bat
git clone https://github.com/zjwan461/ninfer-windows
cd ninfer-windows
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake ^
  -DVCPKG_TARGET_TRIPLET=x64-windows -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
```

产物是 `build\apps\ninfer.exe`（CLI）、`build\apps\ninfer-serve.exe`（HTTP 服务）和
`build\apps\ninfer-perplexity.exe`。加 `-DNINFER_BUILD_BENCHMARKS=ON -DBUILD_TESTING=ON` 会一并
构建基准与测试。运行时需要把 `build\vcpkg_installed\x64-windows\bin` 和 CUDA 的 `bin` 目录放进
`PATH`。构建细节与 Windows 相关的改动见 [WINDOWS_PORT.md](WINDOWS_PORT.md)。一步一步的完整构建
流程（装 vcpkg、载入 VS/CUDA 工具链、按 128 SM（RTX 4090）或 80 SM（作者的 32 GB RTX 4080 SUPER）
配置、跑测试、校验 `NINFER_TARGET_SM_COUNT`、打包两种档位）见
[Windows 源码构建手册](ninfer-windows-build-manual.md)。

### 2. 下载模型

```bat
:: Ternary Bonsai 2 27B：文本 + 视觉 + MTP 头（7.05 GB）
hf download zjwan461/bonsai2-27b-ninfer bonsai2-27b-vl-mtp.ninfer --local-dir E:\LLM

:: Qwen3.8-27B，int8 prefill：文本 + 视觉 + MTP + DFlash2（20.44 GB）
hf download zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer qwen3_8_27b_a8.ninfer --local-dir E:\LLM

:: 或者官方 Qwen3.8-27B 产物（同权重，BF16 prefill）；属于上游，本站未转存
hf download neroued/Qwen3.8-27B-NInfer qwen3_8_27b.ninfer --local-dir E:\LLM

:: Qwen3.8-27B GSQ-RCO：3.5 bpw 的 GGUF 块，文本 + 视觉 + MTP + proposal head（13.67 GB）
hf download zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer --local-dir E:\LLM
```

目录随意，下文示例统一用 `E:\LLM`。这些都是本站自己的仓库，与 launcher 下载页列的一致；官方 BF16
产物没有转存，仍在它的上游仓库。Bonsai 仓库里另外还有 `bonsai2-27b.ninfer`（同权重但没有 indexed
proposal head，需去掉 `--lm-head-draft`），以及 `zjwan461/bonsai2.5-27b-ninfer` 下的 Bonsai 2.5 系列；
体积是 Hugging Face 页面上显示的十进制 GB。下载后请按各自模型卡上的校验和核对。launcher 也能替你
下载、暂停和续传这些文件，见[5. 或用本地 WebUI 配置](#5-或用本地-webui-配置)。

### 3. 命令行运行

预编译包里可执行文件就放在 `start-*.bat` 旁边；源码构建则在 `build\apps\` 下。两者的参数完全相同：

```bat
ninfer.exe E:\LLM\bonsai2-27b-vl-mtp.ninfer ^
  --prompt "写一个合并两个有序链表的 Python 函数。" ^
  --max-context 8192 --max-new 1024 --spec mtp --draft-tokens 2 --lm-head-draft

ninfer.exe E:\LLM\qwen3_8_27b_a8.ninfer ^
  --prompt "写一个合并两个有序链表的 Python 函数。" ^
  --max-context 8192 --max-new 1024 --spec mtp --draft-tokens 3 --lm-head-draft --ngram chain
```

CLI 先打印回答，再打印一段摘要：prefill / decode 速度、MTP 接受率与显存占用。两个模型默认都思考；
加 `--no-thinking` 或 `--reasoning-effort low|medium|xhigh`。多轮历史、图片和视频走
`--messages FILE.json`（示例在 [examples/cli/messages](examples/cli/messages)）。所有参数见
`ninfer.exe --help` 与 [docs/cli.md](docs/cli.md)。

### 4. 运行服务

Ternary Bonsai 2 27B，单请求满 262K 上下文，三路并发，开启视觉：

```bat
ninfer-serve.exe E:\LLM\bonsai2-27b-vl-mtp.ninfer ^
  --host 127.0.0.1 --port 8080 --model-id bonsai-27b ^
  --max-context 262144 --kv-capacity auto --kv-dtype rk4v4-e8 --max-concurrency 3 ^
  --spec mtp --draft-tokens 2 --lm-head-draft --ngram chain --vision
```

Qwen3.8-27B，100K 上下文，三路并发：

```bat
ninfer-serve.exe E:\LLM\qwen3_8_27b_a8.ninfer ^
  --host 127.0.0.1 --port 8080 --model-id qwen3.8-27b ^
  --max-context 100000 --kv-capacity 100000 --kv-dtype rk4v4-e8 --max-concurrency 3 ^
  --max-pending-requests 10 --pending-timeout-ms 600000 --prefill-chunk 1408 ^
  --spec mtp --draft-tokens 3 --lm-head-draft --ngram chain --preserve-thinking ^
  --device-state-slots 3 --host-state-slots 4 --host-kv-mib 4096
```

这两套是作者日常在用的配置。服务在开始监听之前就会校验显存规划，所以放不下的配置在启动阶段就失败，
不会拖到请求时才报错。

- API 根地址：`http://127.0.0.1:8080/v1`（OpenAI Chat Completions 与 Responses）以及
  `http://127.0.0.1:8080/v1/messages`（Anthropic Messages）。要服务局域网用 `--host 0.0.0.0`，
  要鉴权用 `--api-key KEY`。
- 实时监控：浏览器打开 `http://127.0.0.1:8080/monitor`，可看 decode / prefill 速度、草稿接受率、
  前缀缓存复用、KV 占用、槽位与最近请求。
- Prometheus 指标在 `/metrics`，llama.cpp 风格的槽位表在 `/slots`。

PowerShell 里发第一个请求：

```powershell
$body = @{ model = "bonsai-27b"; max_tokens = 512
           messages = @(@{ role = "user"; content = "用三句话解释 CUDA Graph。" }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post `
  -ContentType "application/json" -Body $body | Select-Object -ExpandProperty choices
```

任何 OpenAI / Anthropic 兼容的客户端（OpenCode、经代理的 Claude Code、LiteLLM、Open WebUI、
`openai` Python 包）都只需要改一个 URL。

### 5. 或用本地 WebUI 配置

`start-launcher.bat` 会在 `http://127.0.0.1:8100` 打开一个 WebUI：用表单拼出同样的命令行、启动与
停止 `ninfer-serve.exe`、实时推流日志并显示 monitor 上的各项计数，各 `start-*.bat` 的配置也已经作为
预设导入：

```bat
start-launcher.bat              :: 8100，自动打开浏览器
start-launcher.bat --port 8101  :: 换 UI 端口
```

它还会在首次运行时获取引擎（你那张卡的 release，或同一 compute capability 下最接近的已发布构建），
并支持带暂停/续传的模型下载——所以一台既没有引擎也没有模型的机器也能直接走到跑起来的服务。它需要
Python 3.10+；机器上一份都没有时，launcher 会一次性把 python.org 的 embeddable Python 下到
`%LOCALAPPDATA%\NInfer-Launcher\runtime` 并在那里装依赖，不碰系统 Python（慢网络下会遵循
`HTTPS_PROXY`）。launcher 只监听 `127.0.0.1`，从不修改引擎。细节与完整参数手册见
[docs/launcher.md](docs/launcher.md)。

## 服务接口

- **API。** OpenAI Chat Completions、OpenAI Responses（流式、可存储续写状态）与 Anthropic Messages；
  function tools 会被渲染进 prompt，再把模型的输出解析回 tool call（NInfer 不执行工具）。
- **推理控制。** OpenAI 路由上是 `reasoning_effort`（`low`、`medium`、`xhigh` 或 `none`）与
  `enable_thinking`；Anthropic Messages 上是 `thinking.budget_tokens`，服务级是
  `--default-thinking-budget`。思考内容通过 `reasoning_content` 单独返回。
- **前缀复用。** 延续或编辑既有对话的请求，会从最长可兼容前缀继续。`--auto-long-anchors` 会在
  消息边界自动下长锚点，使被编辑过的历史能从编辑处下方重开，而不是从零开始。
- **会话持久化。** `--slot-save-path DIR` 打开 llama.cpp 风格的
  `POST /slots/{id}?action=save|restore|erase`，长会话可以跨服务重启存活（6.9K token 的会话恢复约
  0.1 s）；`--auto-save-evicted` 会把被驱逐的会话落盘。
- **可观测性。** `/monitor`（浏览器仪表盘）、`/metrics`（Prometheus，名字与 llama.cpp 兼容）、
  `/slots`、每个响应上的 llama.cpp 风格 `timings`，以及带前缀复用决策的逐请求 JSONL 日志
  （`--request-log-jsonl FILE`）。
- **准入。** 超出 lane 数的请求进入有界 FIFO 队列（`--max-pending-requests`、
  `--pending-timeout-ms`）；默认 30 s 的排队期限对深层 prefill 来说偏短。

完整协议参考（含每个字段与错误码）见 [docs/serving.md](docs/serving.md)。

## 参数选择

**投机解码。** 一共四个后端——`--spec mtp`、`dflash`、`dflash2` 与 `dspine`——外加 `--ngram chain`
扩展。每个草稿 token 都会被模型验证，所以输出的分布不变，变的只是速度。

| 模型 | 推荐 | 什么时候改 |
|---|---|---|
| Bonsai | `--spec mtp --draft-tokens 2 --lm-head-draft --ngram chain` | `--draft-tokens 3` 在代码与数学上快最多 18 %，在散文上慢约 10 % |
| Qwen3.8（DSpine） | `--spec dspine --draft-tokens 15` | `--draft-tokens 7` 把草稿工作量减半（每轮接受 6.6 对 10.6 个 token）；`--lm-head-draft` 会被拒绝，因为细化阶段要对全词表候选重新打分 |
| Qwen3.8 | `--spec mtp --draft-tokens 3 --lm-head-draft --ngram chain` | `--spec dflash2 --draft-tokens 6` 在自由散文上更快（经服务 99 对 85 tok/s）；`--draft-tokens 12` 在代码上峰值 211 tok/s。DFlash2 多加载 1.6 GiB 权重；三路并发时 `--no-cuda-graph` 能腾出约 1.1 GiB 的 graph 内存，代价是约 4 % 的 decode 速度 |

`--ngram chain` 用上下文里抄来的文本扩展每个 MTP 提案，所以复现代码、JSON、tool call 或文档的那些
轮次能一次接受 10 个以上 token。代价是第二套 CUDA Graph（约占 KV 池的 2.5 %），在没东西可抄的文本上
毫无变化。[docs/cli.md](docs/cli.md#speculative-decoding) 列出了各个 `--ngram-*` 选项。

在 **RTX 4080 SUPER** 上这张表依然成立，只是当地实测有两点补充：`--draft-tokens 3` 仍是 Qwen3.8 的
最优（散文 74.9 tok/s、代码 86.6，而 k=5 是 64.6 / 63.7）；上下文/并发是 `262144 / 2` 而不是三路，
因为 262144 × 3 放不进 32 GB。DFlash2 与 n-gram 各变体没在那张卡上测过，DSpine 测过（见
[性能](#性能)）。

**KV 缓存。**

| `--kv-dtype` | 适用场景 |
|---|---|
| `rk4v4-e8`（4-bit E8 格点 key，4-bit value） | 默认。带视觉跑满 262K 上下文；检索在 260K 以内精确 |
| `int8` | 最高精度；Qwen3.8 纯文本约能放 168K token |
| `rk2v4-e8` | 262K 下更多余量（2-bit key）；decode 慢约 10 % |

**上下文与并发。** `--max-context` 约束单个请求；`--kv-capacity` 决定所有 lane 共享的 KV 池大小
（`auto` 表示能放多少放多少）。`--max-concurrency`（1 到 8）设定 lane 数；两个模型上测的都是三路。
prefill 一次只跑一个请求，所以一个长 prompt 会推迟其它请求的首 token。

**采样。** 服务采用模型卡的默认值：思考时 `temperature 1.0, top_p 0.95, top_k 20`，不思考时
`temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5`。请求内参数与启动参数
（`--temperature`、`--top-p` 等）会覆盖它们。

### 当 4090 还负责显示输出

如果 RTX 4090 同时驱动你的显示器，Windows 桌面合成器每帧都会从 CUDA 手里抢 GPU。在 3840x2160 桌面
上，这会让每个 MTP decode 轮次在 120 Hz 下多花 18 %、60 Hz 下多花 15 %。想要最好的 decode 速度，
就把显示器接到主板（核显）或另一张显卡上；否则用 60 Hz，并在生成时别让窗口有动画。一块没人用的静态
桌面（4K60 的假负载插头）在 prefill 和 `tg128` 上都测不出代价。比较 tok/s 时只在相同的显示配置之间比。

## 性能

本文所有数字都在 Windows 下测得；每一小节都在表格旁写明它的卡、构建与解码条件。除小节另有说明，
参考机是**默认频率的 RTX 4090** + Core i9-13900K、驱动 595.97、CUDA 13.4，且为贪心解码。
2026-09-27 之后监控接在 CPU 核显上、4090 不接显示器；更早的行会注明当时 4090 是否还驱动桌面，
那会带来最多 15-18 % 的 decode 损失（[见下](#当-4090-还负责显示输出)）。

### RTX 4080 SUPER (80 SMs, 32 GB)

条件：`build-4080s`（`NINFER_TARGET_SM_COUNT=80`）、默认频率的 32 GB AD103、与下面各表同一台
Windows 11 / CUDA 13.4 机器、贪心解码、`--kv-dtype rk4v4-e8`、`--prefill-chunk 1024`、每点三次取
中位数、prefill 用 1972 token 的 prompt。

| 测量项 | Qwen3.8-27B int8 | Ternary Bonsai 2 27B |
|---|---:|---:|
| 权重占显存 | 15.9 GiB | 5.52 GiB |
| decode，无投机 | **37.8 tok/s** | **91.6 tok/s** |
| decode，MTP（Qwen 用 3，Bonsai 用 2——即 launcher 的设置） | **74.8-81.0 tok/s** | **143.4 tok/s** |
| MTP 接受长度 | 2.89 tok/轮 | 2.10 tok/轮 |
| prefill | **3.41k tok/s** | **3.61k tok/s** |
| 实测上下文 / 并发 | 262144 / 2（峰值 29.5 GB） | 未重测；launcher 用 262144 / 3 |

对照下面的 4090 各行：Qwen3.8 上 decode 0.62 倍、prefill 0.59 倍，Bonsai 上 decode 0.66 倍——与
硬件比例（带宽 736/1008 GB/s、SM 80/128）相差几个百分点以内。无投机 decode 在 Qwen3.8 上达到带宽
屋顶的 88 %（按 15.9 GiB ÷ 736 GB/s 的上限 43.1 tok/s，实测 37.8），Bonsai 上 73 %，所以这个档位是
受带宽限制而不是没调好；还有余量的是三元 kernel。

这张卡上真正要紧的：

- `--max-context 262144 --max-concurrency 2`——32 GB 卡能以 29.5 GB 峰值把整个产物的上下文跑成两路，
  且没有 decode 代价；24 GB 档位只能单路达到同样深度。`--max-context 131072 --max-concurrency 4`
  是四会话的替代方案（30.0 GB，聚合 127 tok/s）。`--host-kv-mib` 与 `--host-state-slots` 吃的是
  主机内存而不是显存，不改变 GPU 占用，调小它们什么也腾不出来。
- `--prefill-chunk 1024`——再高就平了（1024 → 3.41k，2048 → 3.40k，4096 → 3.39k tok/s），更低则变慢
  （512 → 3.26k）。超过 4096 会被拒绝。在本分支修好 cooperative 驻留问题之前，prompt 长度一旦超过
  chunk，1792 及以上会在第一次切分时中止（`0xC0000409`，`--prefill-chunk >= 1792`）；修复过程与证据
  在 [NINFER_4080S_BASELINE.md](NINFER_4080S_BASELINE.md) 第 6 节。
- `--draft-tokens 3` 配 `--lm-head-draft`——k=3 是这个 19 GiB 文件在散文与代码上的最优（74.9 / 86.6
  tok/s）；k=5 **更慢**（64.6 / 63.7），因为一个草稿跳的成本超过了多接受的 token 带来的收益。单次运行
  有时会给出相反结论，这也是表里用三次中位数的原因。

更小的产物是 decode 上唯一剩下的杠杆，而这条路在这里基本堵死。官方 NVFP4 文件**更大**（22.09 GiB），
因此更慢；社区那份 3.5 bit 的 IQ3_S 文件用 `gguf_*` 块布局，本引擎拒绝。改在
`iamwavecut/ninfer-all` 那条线上跑它能到 **111.6 对 82.7 tok/s**（1.35 倍，`--draft-tokens 2`，每轮
更便宜所以最优点会移动），但 prefill 慢 2.0-2.4 倍（1.7k 对 3.39k tok/s），所以只有单请求生成超过
约 100 个 token 时才划算。完整对比与移植那些布局的代价见基线文档 9.2-9.3 节。

### Qwen3.8-27B

| 测量项 | 结果 |
|---|---:|
| decode，无投机（`tg128`） | 54.7 tok/s |
| decode，MTP 3，六个混合 prompt 均值，关闭思考 | **120 tok/s** |
| decode，MTP 3，六个混合 prompt 均值，开启思考（2026-09-25） | 107 tok/s |
| decode，MTP 3，代码 prompt，关闭思考（服务） | 149 tok/s |
| decode，DFlash2 草稿 12，代码 prompt，关闭思考 | **211 tok/s** |
| decode，MTP 3 + n-gram，编辑类 prompt，关闭思考 | **289 tok/s** |
| decode，MTP 3 + n-gram，经服务编辑 7K-11K token 的文件，开启思考 | 258 tok/s |
| prefill，`pp512` / `pp2048`，官方产物 / int8 产物 | 2,536 / 2,762 tok/s，**5,339 / 5,790 tok/s** |
| prefill，8K / 64K / 128K token prompt，官方产物（needle 测试，答案精确） | 2.9 s / 27.4-27.6 s / 64.0 s |
| prefill，8K / 64K / 128K token prompt，int8 产物（needle 测试，答案精确） | **1.5 s / 14.8 s / 41.8 s** |
| 困惑度，四语料快速跑，官方 / int8 产物 | 4.8007 / 4.7944 |
| 任务质量，45 个确定性任务（`tools/eval`） | 44/45（2026-09-25）；两个产物均 45/45（2026-09-26） |

**int8 产物**（`qwen3_8_27b_a8.ninfer`）与官方产物持有逐字节相同的权重，只是允许 prefill 的 GEMM
把激活量化成 int8（按 token、按 64 通道）后跑在 int8 张量核上；decode 不变。它可以在几分钟内从官方
文件直接做出来，不需要 BF16 检查点（[转换](#转换模型)）。

在同一台机器上、两个引擎都从官方 Qwen3.8-27B BF16 检查点出发对比（llama.cpp `a894dae`，Q4_K_M
GGUF 15.65 GiB 含其 MTP 层，q8_0 KV 加 flash attention；NInfer 用 int8-prefill 产物、int8 KV；
2026-09-27 测得）：

| 测量项 | llama.cpp | NInfer | 倍数 |
|---|---:|---:|---:|
| prefill `pp512` / `pp2048` | 2,723 / 2,676 tok/s | **4,777 / 5,124 tok/s** | 1.75x / 1.91x |
| prefill，8K / 64K / 128K token prompt | 3.0 / 30.7 / 75.9 s | **1.5 / 16.5 / 41.8 s** | 2.0x / 1.9x / 1.8x |
| decode，无投机（六个 prompt） | 43.0 tok/s | **48.1 tok/s** | 1.12x |
| decode，MTP 3（六个 prompt） | 87.1 tok/s | **106.4 tok/s** | 1.22x |
| decode，MTP 3，30K token 文档 | 66.8 tok/s | **87.2 tok/s** | 1.31x |

两边都是贪心、关闭思考、8-bit KV，且每个 needle 答案都精确。两个引擎在同一场会话里跑，整体比冷而
空闲的卡慢约 10 %：之后单独重跑，NInfer 这套测得 `pp512` / `pp2048` 5,339 / 5,790 tok/s、`tg128`
54.7 tok/s、64K prompt 14.8 s。完整方法、逐 prompt 数据与更早的对比见
[docs/llamacpp-comparison.md](docs/llamacpp-comparison.md)。

### Ternary Bonsai 2 27B

在同一台机器上与 Prism 自己的 llama.cpp fork 对比（build b10709，
`Ternary-Bonsai-2-27B-PTQ1_0.gguf`）：

| 测量项 | NInfer | Prism llama.cpp fork |
|---|---:|---:|
| decode，无投机（`tg128`） | **129 tok/s** | — |
| decode，无投机（`tg128`），2026-09-24，两者监控都在 4090 上 | **101 tok/s** | 77 tok/s |
| decode，MTP 2，六个混合 prompt 均值，关闭思考 | **218 tok/s** | — |
| decode，MTP 2，散文 / 编辑类 prompt | 167 / 250 tok/s | — |
| decode，MTP 2 + n-gram，编辑类 prompt | **532 tok/s** | — |
| decode，三路并发聚合 | **360 tok/s** | — |
| prefill，`pp512` / `pp2048` | **5,793 / 6,027 tok/s** | 1,363 tok/s / — |
| prefill，8K / 64K / 128K token prompt（needle 测试，答案精确） | 1.3 s / 14.4 s / 37.4 s | — |
| 困惑度，wikitext / 代码语料 | 8.087 / 1.895 | 8.178 / 1.899 |
| 任务质量，45 个确定性任务（`tools/eval`） | 43/45 | — |
| 权重占显存（纯文本 / 加视觉） | 6.11 / 6.39 GiB | 5.53 GiB（纯文本） |

- decode 取决于文本内容：输出越可预测，草稿越容易被接受。编辑类 prompt（改一个文件、返回一个 JSON
  列表、在文档上做小修改）会把自己的输入复述一遍。
- Prism 的模型卡说它的 PQ2_0 打包比 PTQ1_0 处理 prompt 更快，所以 prefill 差距有一部分来自文件格式。
- `tg128`、六 prompt MTP 2 与 64K 那几行是 2026-09-27 在 4090 无显示输出的情况下测的（item 32）；
  其它 prefill 行是 2026-09-27（item 26-29）接 4K60 假负载测的，测出来一样。Prism fork 对比、
  散文 / 编辑类两行、n-gram 与并发 decode 来自 2026-09-24/25，当时卡还驱动着一台真实 4K 显示器。
- 来源：[Bonsai 设计笔记](docs/maintainer/bonsai-ternary-design.md) 9.1 节（item 14-32）。

### Qwen3.8-27B GSQ-RCO (16 GB)

按上面的格式，27B 模型要 12-19 GiB，这与一个可用上下文一起塞不进 16 GB 卡。
[ISTA-DASLab 的 GSQ-RCO 发布](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)用一个
混合 3.5 bit 的 llama.cpp 量化解决了它。本引擎**就地**读取这些 GGUF 块——每个量化张量保留文件给它的
块类型（IQ3_S、IQ4_XS、IQ3_XXS、Q4_K、IQ2_S、Q2_K、IQ2_XS、IQ2_XXS、IQ1_S、IQ6_K 等），运行时用
llama.cpp 的整数 MMQ kernel 直接乘这些已存的字节——所以不会有第二次量化：

| 产物 | 体积 | 说明 |
|---|---:|---|
| `Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer` | 12.73 GiB | 默认档，三档里最好 |
| `Qwen3.8-27B-GSQ-RCO-IQ3_XXS.ninfer` | 11.24 GiB | 小约 1.5 GiB，质量略降 |
| `Qwen3.8-27B-GSQ-RCO-IQ2_S.ninfer` | 10.86 GiB | 最小，质量损失看得见 |

每个文件都是完整产物：文本主干、发布包的 Vision 塔、NextN 草稿头与 indexed proposal head，所以
`--spec mtp`、`--lm-head-draft` 与 `--vision` 都能直接用。

RTX 5060 Ti 16 GB（36 SM，`sm_120a`），贪心、关闭思考、2048 token 上下文：

| 测量项 | IQ3_S |
|---|---:|
| decode，无投机 | 31.8 tok/s |
| decode，`--spec mtp --draft-tokens 2` | **51.4 tok/s** |
| prefill | 545 tok/s |
| 权重驻留 | 12.73 GiB |
| 能启动的上下文，两路并发，`--spec mtp`，`rk4v4-e8` | 49 152 token |
| 能启动的上下文，无投机 | 81 920 token |

这里 decode 受带宽限制——每轮 12.7 GiB、31.8 tok/s 相当于 448 GB/s 卡上的 414 GB/s——所以更小的文件
解码更快，也能留出更多上下文。`--ngram chain` 不占权重，在重复性工作上就能回本：验证机上一个逐字
复制任务从 148.8 提到 178.2 tok/s，而散文毫无变化。`--lm-head-draft` 能跑，但在 12 GiB 主干上测出来
在噪声内（一个草稿时 45.8 → 46.1 tok/s），所以预设里是关的。

质量是诚实的取舍：在同一份 GGUF、同一张卡上与 llama.cpp 相比，这条路径在 1k 到 16k token 上落后
1.3-2.3 个困惑度点；不过在 32k 以上 llama.cpp 在 16 GB 卡上根本跑不了这个模型。差距、KV 精度控制项
与 harness 的坑见 [GSQ-RCO 未决问题](docs/maintainer/gsq-rco-open-issues.md)；块格式与 kernel 见
[GGUF 块格式](docs/maintainer/gguf-blocks.md)。

这些产物需要本分支的引擎（0.8.0 或更新）——上游 NInfer 没有 GGUF 块路径，而 `.ninfer` 容器也没有
别的运行时能读。转换同一发布的其它量化：

```bat
python -m tools.convert --model <Qwen3.8 配置目录> --recipe qwen3_8_27b_gguf ^
  --components text,vision,mtp --proposal ^
  --source gguf=<release>.gguf --source mmproj=<release>-mmproj.gguf ^
  --out <name>.ninfer
```

### DSpine 草稿模型

`--spec dspine` 在 `mtp`、`dflash`、`dflash2` 之外加了第四个草稿后端：五层 DSpine 草稿、16 token
块、8192 token 滑动窗口、逐层 code bridge 与串行 last-write 细化。它把每层的残差流压成 1024 项
code，使后面的块行能看到前驱消息，然后用精确的头对十六个全词表候选重新打分，再走贪心或采样链。

在 RTX 4080 SUPER 上配 int8 产物（贪心、关闭思考、`rk4v4-e8`、开 CUDA Graph、每个 prompt 单独跑）：

| prompt | DSpine `--draft-tokens 15` | DFlash2 `--draft-tokens 8` | DFlash2 `--draft-tokens 15` |
|---|---:|---:|---:|
| 合并有序链表函数 | **10.60 tok/轮，233 tok/s** | 7.95 | 10.53 |
| HumanEval 风格补全 | 9.15 | 7.93 | 10.82 |
| 小学应用题 | 5.54 | 5.54 | 6.54 |

`--draft-tokens 15` 就是检查点训练时用的块（16 行：一个锚点加十五个草稿）。同等草稿宽度下两种草稿
很接近；已发布的对比点（DSpine 16 对 DFlash2 8）才是 DSpine 拉开差距的地方，方向与上游表格一致。
DSpine 组件大约 1.8 GiB 权重（产物 19.22 GiB，而 DFlash2 那份是 19.03 GiB，带的是 1.6 GiB 的 DFlash2
草稿），且复用目标头，所以不会多加载一份头。

产物：[zjwan461/Qwen3.8-27B-DSpine-int8-ninfer](https://huggingface.co/zjwan461/Qwen3.8-27B-DSpine-int8-ninfer)。
桥接的取整契约、细化公式、刻意偏差与 host oracle 结果见
[docs/maintainer/dspine.md](docs/maintainer/dspine.md)。

### 按工作负载看投机解码

decode tok/s，KV 用 `rk4v4-e8`：

| 工作负载 | Bonsai MTP 2 | Bonsai MTP 2 + n-gram | Qwen3.8 MTP 3 | Qwen3.8 MTP 3 + n-gram | Qwen3.8 DFlash2 d6 |
|---|---:|---:|---:|---:|---:|
| CLI，编辑类 prompt，关闭思考 | 250 | **532** | 152 | **289** | 215 |
| CLI，散文，关闭思考 | 167 | 167 | 97 | 97 | 96 |
| 服务，编辑类 prompt，开启思考 | 212 | **319** | — | 165 | 169 |
| 服务，编辑 7K-11K token 的文件，开启思考 | 215 | **378** | — | **258** | 139 |

CLI 各行：单请求、贪心、最多 1024 token。服务各行：`ninfer-serve` 用上文 launcher 的参数（三路
并发、采样与思考默认值），一次一个请求。

## 基准测试与验证

用 `-DNINFER_BUILD_BENCHMARKS=ON -DBUILD_TESTING=ON` 构建。先关掉 `ninfer-serve`，A/B 对比时交替
运行两个二进制（旧、新、新、旧），让热与显示效应相互抵消。所有命令都在仓库根目录执行。

**吞吐**（`ninfer_bench`，走公开的 Engine 路由；`pp` = prefill，`tg` = decode）：

```bat
build\bench\ninfer_bench.exe --weights E:\LLM\qwen3_8_27b.ninfer -p 512,2048 -n 128 -r 3 --kv-dtype int8
build\bench\ninfer_bench.exe --weights E:\LLM\bonsai2-27b-vl-mtp.ninfer -n 128 -r 3 ^
  --spec mtp --draft-tokens 2 --lm-head-draft
```

`-o json --output-file FILE` 会写出机器可读的报告；见 [bench/README.md](bench/README.md)。

**真实 prompt 上的 decode**（就是上面那些 decode 均值背后的六 prompt 协议；摘要里读 `decode speed`
与 `mtp acceptance rate`）：

```bat
build\apps\ninfer.exe E:\LLM\qwen3_8_27b.ninfer --prompt "逐步解释一个 transformer 语言模型如何生成文本。" ^
  --max-context 4096 --max-new 512 --greedy --spec mtp --draft-tokens 3 --lm-head-draft
```

**长上下文 prefill 与检索**（大海捞针；答案必须包含 `ORCHID=493817`；prompt 覆盖 8K、64K、128K 与
256K）：

```bat
build\apps\ninfer.exe E:\LLM\bonsai2-27b-vl-mtp.ninfer --messages examples\cli\messages\long_niah_64k.json ^
  --max-context 262144 --prefill-chunk 1024 --kv-dtype rk4v4-e8 --no-thinking --max-new 16 --greedy ^
  --spec mtp --draft-tokens 2 --lm-head-draft
```

**困惑度**（四个语料；`--quick` 每个语料取一条流，约两分钟）：

```bat
build\apps\ninfer-perplexity.exe E:\LLM\qwen3_8_27b.ninfer --corpus eval\corpora\perplexity-1m\manifest.json ^
  --quick --kv-dtype bf16 --output E:\eval\ppl_qwen38
```

完整跑法与长上下文打分见 [docs/perplexity.md](docs/perplexity.md)。

**任务质量**（对运行中的服务跑 45 个确定性任务：tool call、JSON、Python、数学、指令遵循、西班牙语、
4K-32K 检索）：

```powershell
python -m tools.eval run --base-url http://127.0.0.1:8080/v1 --label qwen38 --out E:\eval\qwen38.json --thinking off
python -m tools.eval compare E:\eval\bonsai.json E:\eval\qwen38.json --markdown E:\eval\compare.md
```

见 [tools/eval/README.md](tools/eval/README.md)。

**测试。** `ctest --test-dir build --output-on-failure` 跑全套。每个 CUDA kernel 都对独立的 FP32/FP64
oracle 校验；例如 `build\tests\ninfer_linear_t5_test.exe`（三元 GEMM/GEMV）与
`build\tests\ninfer_softmax_attention_test.exe`（attention，全部 KV 模式）。要加载真实模型的测试是
opt-in 的，见 [tests/README.md](tests/README.md)。

**性能剖析。** 用 `nsys profile --trace=cuda,nvtx` 跑 `ninfer_bench` 或 CLI 可以按 kernel 归因时间；
Nsight Compute（`ncu`）回答单个 kernel 层面的问题。`build\bench\ninfer_*_bench.exe` 下的 Op 基准
（例如 `ninfer_t5_bench`、`ninfer_q4_linear_swiglu_bench`）在真实形状上给单个 kernel 家族计时。

## 工作原理

NInfer 是为一个架构家族从零写的引擎（Qwen3.5/3.6/3.8：27B 上 48 层 Gated DeltaNet 线性注意力加
16 层全注意力）。没有通用图：每一层跑为其权重量身格式选定的显式 kernel，每个 decode 轮次作为一个
CUDA Graph 重放。

- **三元权重（Bonsai）。** Prism 的三元编码以「缩放后的三进制、每字节五个权重」存储，每 128 个权重
  一个 FP16 缩放（`t5_g128_fp16`，1.75 bit/权重）。decode 把激活量化成 int8 并用 `dp4a` 相乘；
  prefill 与多 token 验证走 int8 张量核（`m16n8k32`），高瘦投影用流水线 kernel 把张量核计算与三元
  解码重叠起来。Prism 的 Hadamard 旋转被融进激活量化里。
- **分组权重（Qwen3.8）。** Q4/Q5 编码、每 64 个权重一个 FP16 缩放，在共享内存里反量化后交给 BF16
  张量核 GEMM；DFlash2 的 5-16 token 验证带用 K-split 路由。prefill 跑流水线的「一 CTA 一 SM」GEMM；
  换成 int8 产物后，编码直接喂给 int8 张量核，对应按 token、按 64 通道的 int8 激活。
- **投机解码。** MTP 用模型自带的多 token 预测层（Bonsai 借的是 Qwen3.8 的，架构相同）；DFlash2 是
  独立草稿器；n-gram 池（16 MiB、8 token 的 key）用上下文文本扩展 MTP 草稿，每轮最多 15 个 token。
  线性注意力状态通过 ReplaySSM 记录回滚被拒绝的 token。
- **长上下文。** 分页 KV 用 int8 或 E8 格点 4-bit/2-bit 编码；prompt attention 是 warp 特化 kernel
  （producer warp 打分、worker warp 累加）；decode attention 的切分数按 128 个 SM 的整波来定。
- **服务。** 固定数量的 lane（1 到 8）作为一个 batch 一起解码；前序请求的前缀从显存、主机内存或磁盘
  复用。

三元这条线（转换器、格式、kernel、测量与每个设计决定）记录在
[Bonsai 设计笔记](docs/maintainer/bonsai-ternary-design.md)与
[转换指南](docs/maintainer/bonsai-ternary-conversion.md)。引擎内部结构见
[docs/maintainer/engine-architecture.md](docs/maintainer/engine-architecture.md)。

## 转换模型

转换器是 Python（3.11 或 3.12）写的，依赖 NumPy、safetensors 与 PyTorch；在 Windows 上可用，加
`--device cuda` 时会用 GPU：

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install numpy safetensors
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

**从 Prism 的 GGUF 转 Ternary Bonsai 2 27B。** 从
[prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) 下载
`Ternary-Bonsai-2-27B-PTQ1_0.gguf`，需要图片再加 `Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`；另外还要
`qwen3_8_27b.ninfer`（它提供 tokenizer、chat template 与 MTP 头）。约三分钟：

```bat
python -m tools.convert.bonsai_base --gguf E:\LLM\Ternary-Bonsai-2-27B-PTQ1_0.gguf ^
  --reference E:\LLM\qwen3_8_27b.ninfer ^
  --mmproj E:\LLM\Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf --out E:\LLM\bonsai2-27b-vl
python -m tools.convert --model E:\LLM\bonsai2-27b-vl --recipe bonsai2_27b_mtp_q4q5 ^
  --components text,vision,mtp --source gguf=E:\LLM\Ternary-Bonsai-2-27B-PTQ1_0.gguf ^
  --source mmproj=E:\LLM\Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf ^
  --source mtp=E:\LLM\qwen3_8_27b.ninfer --proposal --name bonsai2-27b ^
  --out E:\LLM\bonsai2-27b-vl-mtp.ninfer --device cuda
```

只要纯文本就省掉 `--mmproj`、`vision` 与 `--source mmproj=...`。这个 recipe 会逐位保留 Prism 的三元
编码。

**从 BF16 safetensors 转 Qwen3.8-27B 微调。** 任何符合 Qwen3.8-27B 配置的检查点都能用官方 recipe
转换，包括它的 MTP 层；想要 `--spec dflash2` 就再加上
[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) 的草稿器。55 GB 的
BF16 检查点约 100 s 转完：

```bat
python -m tools.convert --model E:\LLM\my-qwen38-finetune --recipe qwen3_8_27b ^
  --source dflash2=E:\LLM\dflash2-src --components text,vision,mtp,dflash2 ^
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja --proposal ^
  --name my-qwen38 --out E:\LLM\my_qwen38.ninfer --device cuda
```

请用 NInfer 的 `qwen3_8.jinja` 模板：它补上了 agent 客户端需要的 developer 消息、对话中途的 system
消息以及 tool 结果处理。

**Qwen3.8 int8 prefill 产物。** 现成文件在
[zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer](https://huggingface.co/zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer)。
自己造的话：`qwen3_8_27b_a8` recipe 逐字复制已有的 `qwen3_8_27b.ninfer`，只给 prefill 的 GEMM 授予
int8 激活。它需要一个配置目录（Qwen3.8 的 `config.json` 与 tokenizer/模板文件），CPU 上约四分钟：

```bat
python -m tools.convert --model E:\LLM\qwen38-config --recipe qwen3_8_27b_a8 ^
  --source reference=E:\LLM\qwen3_8_27b.ninfer --source dflash2=E:\LLM\dflash2-src ^
  --components text,vision,mtp,dflash2 --name qwen3.8-27b --out E:\LLM\qwen3_8_27b_a8.ninfer
```

[转换指南](docs/weight-conversion.md)列出了配置目录需要的文件、自定义 recipe 与全部选项。

## 限制

- 一张 GPU、一个进程、一个常驻模型。不做多卡、不做权重卸载、不做请求抢占或优先级。
- prefill 一次只跑一个请求；在此期间其它 lane 的 decode 要等。
- 用官方（BF16 prefill）Qwen3.8 产物时，短 prompt 的 prefill 落后于 llama.cpp；int8 产物在每个长度
  上都领先（[Qwen3.8 性能](#qwen38-27b)）。Bonsai 的 prefill 约是 Prism llama.cpp fork 的 4 倍。
- 长上下文 decode 会随深度变慢：128K 时一个 Bonsai MTP 轮次成本 18.5-20.8 ms，短上下文是 12.8 ms，
  全部花在 attention 上。
- DFlash2 不支持 Bonsai 的三元输出头；请用 MTP。
- NVFP4/W4A4 执行需要 Blackwell 张量核，`sm_89` 上不可用。在 MSVC 构建里它在 `sm_120a` 上也被关闭：
  MSVC 无法传递 128 字节对齐的 `CUtensorMap` 内核参数（C2719），所以 W4A4 的 TMA launcher 被排除
  （`NINFER_BUILD_NVFP4_TMA=OFF`），A4 产物回落到 A16 激活。
- 本分支在 Windows 11 与上面三张消费卡上开发与验证。这三张之外的卡可以跑「同一 compute capability 下
  最接近的已发布构建」（见[最快上手](#最快上手)）：SM 数只影响 attention 的 wave 几何，而 compute
  capability 是硬性运行时门槛。`Dockerfile` 构建的是 Linux `sm_89` 档位，属于继承代码，本分支不做
  验证。RTX 3090 的 `sm_86` 材料属于上游
  [Don-Chad/ninfer-3090](https://github.com/Don-Chad/ninfer-3090) 那条线，不在本分支里：
  `CMakeLists.txt` 只接受 `89` 与 `120a`，所以 `sm_86` 的树连 configure 都过不去。

## 文档

| 主题 | 文档 |
|---|---|
| 全部文档 | [docs/README.md](docs/README.md) |
| 本分支的 release 说明 | [RELEASE_NOTES_0.7.0.md](RELEASE_NOTES_0.7.0.md)、[RELEASE_NOTES_0.6.1.md](RELEASE_NOTES_0.6.1.md) |
| release 构建 CI（Windows 三个档位） | [.github/workflows/windows-release.yml](.github/workflows/windows-release.yml) |
| 一次 release 如何打出与验证 | [docs/maintainer/release-process.md](docs/maintainer/release-process.md) |
| CLI 参数 | [docs/cli.md](docs/cli.md) |
| HTTP 服务与协议 | [docs/serving.md](docs/serving.md) |
| 本地 WebUI（launcher） | [docs/launcher.md](docs/launcher.md) |
| Windows 构建、Qwen3.8 测量与实验 | [WINDOWS_PORT.md](WINDOWS_PORT.md) |
| **RTX 4080 SUPER（80 SM）实测基线、发现的 bug、产物调查** | [NINFER_4080S_BASELINE.md](NINFER_4080S_BASELINE.md) |
| RTX 5060 Ti（36 SM）实测基线 | [NINFER_5060TI_BASELINE.md](NINFER_5060TI_BASELINE.md) |
| 一步步的 Windows 源码构建手册 | [ninfer-windows-build-manual.md](ninfer-windows-build-manual.md) |
| Ternary Bonsai 设计、kernel 与测量 | [docs/maintainer/bonsai-ternary-design.md](docs/maintainer/bonsai-ternary-design.md) |
| Ternary Bonsai 转换与张量映射 | [docs/maintainer/bonsai-ternary-conversion.md](docs/maintainer/bonsai-ternary-conversion.md) |
| 权重转换与自定义 recipe | [docs/weight-conversion.md](docs/weight-conversion.md) |
| 困惑度评测 | [docs/perplexity.md](docs/perplexity.md) |
| 基准与测试 | [bench/README.md](bench/README.md)、[tests/README.md](tests/README.md) |
| 引擎架构 | [docs/maintainer/engine-architecture.md](docs/maintainer/engine-architecture.md) |
| 上下文缓存与调度 | [docs/maintainer/resource-scheduling-and-context-cache.md](docs/maintainer/resource-scheduling-and-context-cache.md) |
| 与 llama.cpp 的对比（同机，以及更早的 Linux 跑分） | [docs/llamacpp-comparison.md](docs/llamacpp-comparison.md) |

## 血统与致谢

本分支出自一条移植链，每一环都为下一环提供了基础：

- [Neroued/ninfer](https://github.com/Neroued/ninfer) —— 引擎本体，面向 RTX 5090（`sm_120a`）。
- [Don-Chad/ninfer-3090](https://github.com/Don-Chad/ninfer-3090) —— `sm_86` 兼容层、ReplaySSM
  集成与 Qwen3.8 运行时支持（[v0.6.1 release 说明](RELEASE_NOTES_0.6.1.md)）。
- [sergiuszm/ninfer-4090](https://github.com/sergiuszm/ninfer-4090) —— `sm_89` 的 RTX 4090 移植：
  Ada 调优的 attention prefill，以及 `/metrics`、`/slots`、槽位保存/恢复、自动长锚点、请求诊断等服务
  特性。
- [UDPSendToFailed/ninfer-4090](https://github.com/UDPSendToFailed/ninfer-4090) —— 旋转与 E8 格点
  KV 模式（`rk8v4`、`rk4v4`、`rk4v4-e8`、`rk2v4-e8`）以及可配置的视觉 scratchpad，cherry-pick
  时保留了作者信息（[对比](docs/udp-fork-comparison.md)）。
- [shantanusingh16/ninfer-4090](https://github.com/shantanusingh16/ninfer-4090) —— chat completions
  上 llama.cpp 风格的 `timings`。
- [JGamboa/ninfer-4090-windows](https://github.com/JGamboa/ninfer-4090-windows) —— 原生 Windows
  构建、Ternary Bonsai 2 27B（转换器、三元格式与 kernel、视觉）、n-gram 投机、并发 lane 与 prefill
  相关工作，以及 Qwen3.8 的 DFlash2 验证路由。
- 本仓库（[zjwan461/ninfer-windows](https://github.com/zjwan461/ninfer-windows)）—— `JGamboa/ninfer-4090-windows`
  的分支，把编译期的目标 SM 数变成 `NINFER_TARGET_SM_COUNT` 构建选项，让同一份 `sm_89` 源码既能构建
  RTX 4090（128 SM）也能构建 RTX 4080 SUPER（80 SM）。此外还加了 `sm_120a` 的 16 GB 档位、GGUF 块
  路径（0.8.0）、DSpine 草稿后端与本地 WebUI launcher。

Ternary Bonsai 2 27B 及其打包方式与 Hadamard 旋转由 [Prism ML](https://huggingface.co/prism-ml)
完成；本分支读取的格式由他们的 [llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) 定义。
[fraserprice/bonsai-vllm](https://github.com/fraserprice/bonsai-vllm) 是 Hadamard kernel 与三元
张量核 GEMM 的 CUDA 参考。Bonsai 移植用 [Claude Code](https://claude.com/claude-code) 开发，每个
kernel 都对 FP64 oracle 校验，每个性能结论都在 RTX 4090 上实测。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)。
