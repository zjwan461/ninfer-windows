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

启动器只负责编排，真正跑推理的是 `ninfer-serve.exe`。`bootstrap.ps1` 在启动界面前会先按下面的
顺序找引擎：**`NINFER_SERVER` → 工程里的本地构建 `build-<本机算力>\apps\ninfer-serve.exe`
（40 系 `build-sm89`、50 系 `build-sm120a`、30 系 `build-sm86`）→ 上次保存的设置 → 下载过的
release（`%LOCALAPPDATA%\NInfer-Launcher\engine\`）→ 脚本旁边 / `build\apps\` /
`dist\*\` / 解压出来的 `ninfer-windows-*\`**。

**本地构建优先**：只要 `build-sm89`（或本机算力对应的那个）里有刚编好的 `ninfer-serve.exe`，就
用它，不会被 `settings.json` 里某个旧的下载产物路径顶掉。载入内置档案时引擎字段也从这里取；
`profiles.json` 不再保存具体的引擎路径（内置档案里存过的一律按本机重新解析）。手动换引擎填
WebUI 的「引擎」字段即可。

**一个都没找到时不再询问**，而是：

1. 读 `nvidia-smi` 的 `name` 与 `compute_cap`；
2. 只支持三个系列：**RTX 30 系（8.6 → sm86）、RTX 40 系（8.9 → sm89）、RTX 50 系（12.0 → sm120a）**。
   其它算力（Hopper 9.0、B200 10.x、更老的卡）直接提示自建，并给出 `cmake -DCMAKE_CUDA_ARCHITECTURES=...`；
3. 自动从 `zjwan461/ninfer-windows` 的 latest release 取本架构的产物
   （`ninfer-windows-x64-cuda<ver>-sm<arch>-<rev>.7z.001`，也兼容旧的
   `ninfer-windows-<arch>-<card>-x64-<ver>.zip`），校验 release 公布的 SHA-256；
4. 自动解压到 `%LOCALAPPDATA%\NInfer-Launcher\engine\<tag>\`：7z/7z.001 优先用 7-Zip
   （`7z x`），没有 7-Zip 时用 Windows 自带的 `tar.exe`，zip 回退 `Expand-Archive`；
5. 把 `--engine` 交给启动器写入设置，随后**自动打开浏览器**到 WebUI（`--no-browser` 可关）。

选择记在 `%LOCALAPPDATA%\NInfer-Launcher\engine-choice.json`。非交互场景设
`NINFER_LAUNCHER_NO_PROMPT=1` 直接跳过这次自动下载。想换引擎：在 WebUI 的「模型 / 引擎」里填，
或设 `NINFER_SERVER`。

| compute capability | 系列 | 发布的产物 |
|---|---|---|
| 8.6 | RTX 30 系 | `sm86` 归档 |
| 8.9 | RTX 40 系 | `sm89` 归档 |
| 12.0 | RTX 50 系 | `sm120a` 归档 |
| 其它 | — | 不发布；自建或自备引擎 |

> compute capability 是硬门槛：引擎加载前会逐位比对，构建不嵌 PTX，跨 capability 的归档跑不起来。
> 一份二进制通过运行期 device profile 适配同架构的所有卡（不再按 SM 数编译）。

## Python 从哪来

启动器需要 Python 3.10+（依赖 fastapi / uvicorn / httpx）。发布归档在
`tools\launcher\runtime\python` 里自带已装好依赖的 CPython 3.11.9 绿色版（见下面的构建说明），
首次启动直接使用它，不联网、不需要系统 Python。`tools/launcher/bootstrap.ps1` 按下面的顺序
找一个可用的解释器：

1. 环境变量 `NINFER_LAUNCHER_PYTHON` 指定的解释器；
2. 归档自带的绿色版（`tools\launcher\runtime\python\python.exe`，只存在于打包后的归档）；
3. 之前自动下载的绿色版（`%LOCALAPPDATA%\NInfer-Launcher\runtime\python`）；
4. Windows 的 `py` 启动器（`py -3.13 / -3.12 / -3.11 / -3.10`）；
5. PATH 上的 `python` / `python3`；
6. 常见安装位置（python.org 安装器、miniconda/anaconda、miniforge、scoop）；
7. PATH 上的 `conda`（`conda info --base` 与其 env 列表）。

**都找不到时自动下载 python.org 官方绿色版**（`python-3.11.9-embed-amd64.zip`，约 11 MB），
解压到 launcher 私有目录、打开 `site-packages`、用 `get-pip.py` 装 pip，再把依赖装进这个私有环境。
系统 Python 不会被改动；这个过程只发生在没有归档自带运行时的源码环境里，且只发生一次。
归档自带运行时损坏时 bootstrap 会明确报错，不会静默退回到系统 Python 或联网安装；可用
`NINFER_LAUNCHER_PYTHON` 指定其他解释器。

发布构建（`scripts/build-launcher-runtime.ps1`，由 Windows release workflow 在打包前调用）
不依赖 CI 的 Python 环境：它下载同一份官方 embeddable Python、校验 SHA256，用这个 `python.exe`
运行 `get-pip.py`，再按 `tools/launcher/requirements.lock.txt`（`requirements.txt` 解析出的
cp311/win_amd64 精确版本 + SHA256 哈希）装进 `Lib\site-packages`，随后移除 pip 并写入
`runtime-info.json`。`scripts/package-release.ps1` 要求这个运行时存在，否则拒绝打包。

## WebUI 前端（Vue 3 + Vite）

界面源码在 `tools/launcher/web/`（Vue 3 + TypeScript + Vite，无 UI 库），构建产物输出到
`tools/launcher/static/`（`index.html` + `assets/`），**不提交到仓库**。首次运行
`start-launcher.bat` 时若 `tools/launcher/static/index.html` 不存在，`bootstrap.ps1` 会用本机的
`npm` 自动执行 `npm install` 与 `npm run build`；没有 Node.js 时 WebUI 会提示手动构建：

```bat
npm --prefix tools/launcher/web install
npm --prefix tools/launcher/web run build
```

开发时先启动 launcher（默认 8100 端口）再 `npm --prefix tools/launcher/web run dev`（Vite 把
`/api` 代理到 `NINFER_LAUNCHER_URL`，默认 `http://127.0.0.1:8100`）。`npm run typecheck` 做
vue-tsc 类型检查。CI 的 `checks.yml` 与 `windows-release.yml` 都会执行 `npm ci` + `typecheck` +
`build`（Node 22）。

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
| 总览 | 状态卡片（已停止/加载中/运行中/已崩溃/外部实例）、当前命令行、显存占用（显卡型号、占用横条超过 75% 转黄、超过 90% 转红）、`/v1` `/monitor` `/metrics` `/health` 链接、prefill/decode 速率（近 2 秒滑动窗口）、KV 页占用与容量、主机 KV、槽位占用、上下文上限/草稿窗口、提示词与生成 tokens、前缀命中率、草稿接受率、实例 PID/端口/运行时长/日志文件、槽位与最近请求 |
| 配置 | 按组生成的参数表单（常规项直出、高级项折叠）、档案管理、命令行预览、校验结果 |
| 下载 | 从 Hugging Face（或镜像）拉取 `.ninfer` 产物：内置官方清单、自定义 `owner/name`、断点续传、进度/速度/剩余时间、完成后一键设为当前模型 |
| 日志 | serve 实时日志（SSE）+ 启动器事件，关键词过滤、暂停、下载 |
| 对话 | 单会话 Agent：SSE 流式显示思考与正文（正文按 Markdown 渲染：标题、列表、表格、引用、代码块、链接）、可折叠的思考过程、工具调用参数/结果摘要（只读：serve 状态、指标、日志、本地模型、下载目录）、`timings`；消息时间与回答/代码一键复制；模型支持视觉时可上传图片；历史保存到 `chat/session.json`，刷新/重启后恢复；可清空 |

启动前会显示**完整命令行预览**；未填写的参数不会出现在命令行里，交给 serve 用自己的缺省值。

## 对话（Agent）

「对话」页把消息发给运行中的 serve（OpenAI 兼容 `/v1/chat/completions`，`stream: true`），并
在模型返回 `tool_calls` 时调用本进程的**只读**工具：`launcher_status`、`launcher_metrics`、
`launcher_logs`、`launcher_models`、`launcher_catalog`，最多 6 轮；serve 不支持 `tools` 时自动
退回普通单轮对话。`POST /api/chat/send` 以 SSE（`text/event-stream`）返回：

| 事件 | 含义 |
|---|---|
| `round` | 开始新一轮请求（`round`、`tools`） |
| `reasoning` / `content` | 思考或正文的增量（`delta`） |
| `tool_call` / `tool_result` | 工具调用开始（`tool`、`args`）与结束（`result_preview`、`ms`） |
| `error` | 本轮失败（`error`） |
| `done` | 最终历史与助手消息（`messages`、`message`，含思考、工具轨迹、`timings`） |

`GET /api/chat/history` 读取历史，`POST /api/chat/clear` 清空。单会话历史保存在 launcher 数据
目录的 `chat/session.json`（原子写，保留最近 200 条；发给模型的是最近 30 条、8 万字符以内），
刷新页面或重启 launcher 后自动恢复。

### 图片输入

图片能力自动检测：`GET /api/chat/capabilities` 读取运行中 serve 的 `/v1/models`
（`modalities.vision` 或 `architecture.input_modalities`）；对 launcher 自己启动的旧版 serve，
还会结合启动参数里的 `--vision` 与 artifact 是否包含 `vision` 组件判断。只有实际可用时才开放
上传按钮；不支持时按钮禁用并显示原因（例如模型无 vision 组件，或启动时没有启用 `--vision`）。

上传通过 `POST /api/chat/send` 的 `images: [{"name": "...", "data_url": "data:image/png;base64,..."}]`
提交；也可以只发图片、不带文字。支持 PNG、JPEG、WebP、GIF、BMP，单条消息最多 4 张、每张 ≤ 8 MiB、
合计 ≤ 16 MiB，服务端会重新校验 base64 与文件头。图片保存在 launcher 数据目录的
`chat/images/<id>.<ext>`，`session.json` 只保存 id/名称/类型/大小；`GET /api/chat/images/{id}`
供界面显示，清空对话、历史裁剪或失败回滚时会删除对应文件。发给 serve 时用户消息转为 OpenAI
兼容的 `text` + `image_url`（base64 data URL）content parts，最多重发最近 8 张历史图片；当前
模型未启用视觉时，历史里的图片附件不会发给模型（文字仍保留）。

界面细节：

- 助手回答用 `marked`（GFM + 换行）渲染，再经 `DOMPurify` 清理后才插入页面：脚本、事件属性和
  `javascript:` 链接会被去掉；链接统一在新标签页打开，代码块带语言标记和复制按钮，表格可横向滚动，
  图片懒加载且不发送 Referer。渲染失败时回退为转义后的纯文本。流式生成的每个增量都会重新渲染，
  思考过程在生成期间自动展开，结束后保留用户手动展开/收起的状态；工具步骤同理。
- 工具步骤显示序号、原始工具名、中文用途、耗时，展开可看格式化后的参数与结果摘要。用户消息与
  助手消息都显示时间；助手回答的「复制」复制 Markdown 原文，代码块复制纯代码；剪贴板 API 不可用
  时回退到隐藏文本框的 `execCommand("copy")`。
- 空会话提供可直接填入输入框的快捷问题；输入框随内容自动增高（最多 220 px）；发送中的计时和
  「回到底部」按钮沿用流式自动跟随逻辑（用户上滚后不再抢滚动）。
- `max_tokens` 默认 8192（可在对话页自行调整）；所有数字输入框不显示浏览器自带的上下箭头。
  输入框下方提供「＋ 图片」按钮、待发送缩略图与移除按钮，用户消息中显示已上传图片的缩略图，
  点击可在新标签页打开原图。

## 下载模型

「下载」页的主下拉只列出**可运行的模型**：上游 `scripts/model-catalog.txt` 里的 80 个模型（含各量化和
官方产物）加上本 fork 自己的 13 个产物（Bonsai 2.5 27B v2、Qwen3.8-27B int8 + DSpine、GSQ-RCO 三档、
Qwen4-35B-A3B IQ4_XS/IQ4_NL 与 Q4/Q5 + Vision、Qwen4-35B-A3B Uncensored 五档）。n-gram/Engram 表、
drafter、loop 适配器（共 17 个上游配套组件）放在下方折叠的「单独下载配套组件」区域，不再和模型并列，
只在需要单独补文件或下载可选组件时使用。

上游部分由 `tools/launcher/generate_upstream_catalog.py` 从 `scripts/model-catalog.txt` 和
`configs/*.ini` 生成到 `tools/launcher/upstream_catalog.py`，**上游同步后要重跑它**；每个模型同时生成
一个内置预设（共 80 个），设置逐项取自该模型的 config（字段映射按 `FIELDS` 的 `cli`），档位
`min_vram_gb` 取自 config 注释里的显卡要求（8/12/16/24/48/96 GB），`qwen3.6-35b-a3b-nvfp4` 标
`arch=sm120a`；需要 host 专家的预设还带 `min_ram_gb`（config 注释里的 pinned 内存，同一模板用于多个
量化时按模型文件大小比例换算，并留 4 GB 系统余量）。每个条目带 `group`（模型族），下拉按族分组；
也可以选「自定义」填任意 `owner/name` + 仓库内文件名。清单与 HF 上各仓库当前的文件一一对应：Bonsai
旧的三档（`bonsai25.ninfer` 等）已从 HF 删除，故不再列出；`jarvis-coder` / `jarvis-coder-min` 是
Transformers 多文件权重、不是 `.ninfer` 容器，也不在下载下拉里。

**必需共享表会自动随模型下载**：80 个上游模型中有 37 个需要独立的 n-gram/Engram 表（表大小
24.98–110.94 GB，由 `scripts/model-catalog.txt` 的 `needs` 列生成 `requires`）。模型下拉只显示
「模型名 + 模型大小」；按系列分组，组标题在适用时标出「共用 / 部分型号需要必需查表权重 · 格式 ·
大小」，混合分组里需要表的具体型号带「需共享表」标记。这样同一张共享表不会在每个模型选项里重复
显示，用户不会误以为每换一个模型都要再配一份 40.96 GB。

选中模型后，「本次下载」清单分开展示模型和每个必需数据文件，并给出该文件在保存目录的实际状态：
未下载、文件不完整、下载中、已存在、排队中或已暂停。状态来自 `/api/downloads` 返回的目录文件记录
（精确字节数）和正在运行的下载任务；同一保存目录中已有完整文件，或已有进行中/暂停的任务时，不计入
本次新增下载、也不重复创建任务。清单同时显示「本次下载合计」「还需下载必需数据」「本目录完整模型包
占用」和保存目录可用空间（不足时给出警告）。例如完整包 62.60 GB 的 Qwen4-35B-A3B 模型，如果表已
存在，就只显示本次下载模型 21.64 GB。必需表未下载完成时不能把主模型「设为当前模型」；共享表已有
完整文件（即使对应任务已清除）也允许使用。完成后点击该按钮会载入同名预设、写入 `artifact`、
`ngram_table`（以及所需的 `draft_model` / `loop_adapter`）并刷新预检。

共享表清单还会解释它的用途和体积：Qwen4-35B-A3B 的 PLE 查表权重有约 205 亿个值（BF16 格式
40.96 GB），是模型必需的权重，不是加速用的小 n-gram 表；运行时可从磁盘按需读取，不必全部放进
显存。Qwen4 的表可在清单中切换行格式：BF16（默认，40.96 GB，推荐）、Q8_0（21.76 GB，磁盘紧张
时使用）、IQ4_NL（11.52 GB，仅在 Q8_0 也放不下时使用）；GSQ-RCO 型号禁用 IQ4_NL。切换表格式
会实时更新清单、下载任务和总大小；已存在的替代格式会在选项上标出。选择会保存在本机浏览器中，
并随任务记录所选的表键，重启后仍能还原。旧版本任务没有表键时仍按默认 BF16 表回退。

点击「开始下载」会为模型和全部未就绪的必需数据各建一个任务（写入同一个保存目录），任务在界面中按
一次下载动作分组：模型文件与必需共享表放在同一个「下载包」卡片下，共享表标注可复用；同一个表被多个
模型共用时不会重复下载。旧版本留下的独立任务仍按单任务显示。单独下载共享表、drafter、适配器的区域
保留在折叠面板中，供已有模型时单独补齐。

GSQ-RCO 的三个产物来自 `zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer`，保留 llama.cpp 的 ggml 块
（IQ3_S/IQ4_XS/IQ3_XXS 混合，3.5 bpw 一档，其余两档更小）。每一档都是**一个全功能文件**：
文本、视觉塔（来自发布包的 mmproj）、MTP 草稿和 indexed proposal head 同在，所以不再有 `-mtp`
或 `-vl` 后缀：`...-IQ3_S.ninfer`（13.67 GB，下载页默认项，带内置预设）、
`...-IQ3_XXS.ninfer`（11.09 GB）、`...-IQ2_S.ninfer`（10.26 GB）。它们需要含 GGUF 块支持的
引擎构建（0.8.0 起合并进 `main`，此前在分支 `feat/gsq-rco`），上游构建载入即报未知格式。

16 GB 卡上 IQ3_S 的实测上限（`--kv-dtype rk4v4-e8`）：加 `--spec mtp` 时 49152 token × 并发 2
是能启动的最大组合；不开投机可以到 81920；加 `--spec mtp --vision` 时 32768 × 并发 1 可启动。
两档更小的产物会多腾出 1.5–1.9 GiB，可以把 `--max-context` 往上抬，具体值在目标卡上实测。
`--kv-capacity auto` 会多留 1 GiB 余量，在这种紧配置下反而起不来，所以预设和脚本都写了显式的
token 数。

Bonsai 2.5 的产物来自 `zjwan461/bonsai2.5-27b-ninfer`，当前引擎用 `bonsai25-VL-MTP-v2.ninfer`
（6.48 GB，文本+视觉+MTP，转换时把 Prism 的 Hadamard 旋转折进了权重）。同仓库的四个旧尺寸
`bonsai25-VL-MTP.ninfer` / `bonsai25-VL.ninfer` / `bonsai25-MTP.ninfer` / `bonsai25.ninfer` 配置里
带 `prism_hadamard`，当前引擎报错不认，只供 2026-12 之前的引擎。下载页的体积一律按 Hugging Face
文件页的十进制 GB 显示（同一文件换成 GiB 会显示成 6.56，容易被当成两个数对不上）。

- **拆分产物**：Q6_K、Q8_0 两档超过 HF 的单文件 50 GB 上限，产物按 artifact 规范拆成入口
  `…Q6_K.ninfer` + 续卷 `…Q6_K.ninfer.part-0001`（`.part-0001` 起的编号见
  `docs/maintainer/artifact-container.md`）。下载开始前启动器先用两次 HTTP `Range` 读入口的
  目录，拿到续卷清单，所以进度条从第一秒起就按「入口 + 全部续卷」的总量显示，速度/剩余时间
  也按这个总量算；入口下完后再按目录自动下载列出的续卷。入口和续卷必须在同一目录，启动引擎
  时只传入口路径；「清除」只删任务记录和分段临时文件，已经下好的续卷不会跟着删；重启后入口在
  而续卷不全的任务不会被认成「已完成」，点「继续」补下续卷；
- 走 `https://huggingface.co/<repo>/resolve/main/<file>`；镜像可选 `hf-mirror.com` 或自定义端点
  （上一次选择会记进 `settings.json` 的 `hf_endpoint`）；
- 传输由启动器自己走 HTTP `Range`（`tools/launcher/transfer.py`，`httpx` 多连接并行）：文件按
  32 MiB 切成分段，默认 8 路连接同时下载，每段写自己的 `<file>.part-<i>`）；字节一落盘就是断点。
  下载页「下载线程」可把每个文件的连接数改成 1–32，记进 `settings.json` 的 `hf_connections`；
  只影响之后新开始的任务，暂停/继续沿用任务开始时定下的连接数。启动器最多同时跑 2 个下载任务；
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

发布归档自带已经装好 `fastapi`/`uvicorn`/`httpx` 的 Python 运行时，首次运行不需要安装依赖。
源码环境（没有 `tools\launcher\runtime\python`）仍由 bootstrap 准备 Python 与依赖：用系统
Python 时缺依赖会自动补装（import 探测失败会走一次 pip install），没有 Python 时下载
embeddable Python 到 `%LOCALAPPDATA%\NInfer-Launcher\runtime\python` 再安装。

清单里的产物全部来自 `zjwan461/*` 这一组自建仓库，不再引用上游作者的仓库：Bonsai 2.5 / Bonsai 2 /
Qwen3.8 int8（带 MTP 与 DFlash2）/ Qwen3.8 + DSpine / GSQ-RCO 三个量化（IQ3_S、IQ3_XXS、IQ2_S）。
每一档产物都有配套的内置预设，按卡型各一份（GSQ 三档 × 三张卡都在内）；只有装在同一目录下的
artifact 才能直接启动，缺哪个就先把对应文件放进模型目录。启动器只覆盖 Bonsai 与 Qwen3.8 这两条线——
Swift 微调、Qwen3.6-35B-A3B（MoE）以及需要 BF16 prefill 的官方产物都不在清单里，需要它们请用
「自定义」填仓库与文件名，参数自行配置。

## 启动前预检

顶栏「启动」左边会显示一条估算：`预检 5.6/6.6 GiB` —— 左边是这次启动大概要预留的**运行时**显存
（不含权重），右边是扣掉常驻显存权重、`--kv-capacity auto` 的 1 GiB 余量和 512 MiB 安全余量之后还
剩多少。若本次启动需要主机内存（host 专家、host embedding、overlay 视觉塔、RAM 驻留的表），后面会再
加一段 `· 内存 X/Y GiB`：X 是常驻主机内存的数据，Y 是当前可用物理内存扣掉 1 GiB 系统余量；两次判定
都通过才显示绿色，任意一项不足显示红色（鼠标悬停给出差多少、改用 `--expert-residency disk`、
`--ngram-residency disk` 或调小 context 的建议）；读不到 artifact 大小时显示「预检不可用」，不猜。

顶栏原来的 **推荐上下文** 按钮已替换为 **自动最佳配置**：它按本机当前空闲显存与可用内存一并选择
专家/embedding/表驻留和最大 `--max-context`，只有点击时才执行（详见下一节）。

估算用的是一组实测反推的系数，不是引擎的精确规划。**模型类型和驻留方式会进入计算**：

- **稠密模型**没有路由专家，所有启用的权重都必须在显存（`text`、`--vision` 时的 `vision`、`--spec`
  对应的投机组件、`--lm-head-draft` 时的 `proposal`）；显存不够时只能缩上下文、换 KV 类型或换更小
  的量化。例外是显式配置的 `--embedding-residency host`：它只把输入 token embedding 表放到
  pinned 主机内存（GPU 按行读取），其他稠密权重仍必须驻留显存。Muse Glimmer 的若干预设就是这样
  让 12 GB 卡跑起 IQ2_XS：文件 14.61 GB，但 2.5 GiB token 表在主机、vision 未启用，官方在
  RTX 3060 12 GB 上实测运行 11.4 GiB 显存（65,536 token、带 DFlash2 草稿），所以预设标 ≥12 GB。
- **MoE 模型**的 routed experts 在 `--expert-residency host` 时放 pinned 主机内存、在 `disk` 时留在
  模型文件（由 OS page cache 读取），都不再计入显存权重；设备上只留非专家权重、KV/工作区和引擎自动
  分配的专家缓存。`--embedding-residency host`、视觉塔的 `vision-residency overlay/cpu`（`auto` 在
  专家不驻留显存时按 overlay 处理）也不计显存。
- **n-gram / Engram 表**（`ngram` 组件或独立的 `--ngram-table`）从不计显存；`--ngram-residency ram`
  会把整张表计入主机内存，`ram-hot` 只计 `--ngram-ram-mib` 预算，`disk` 不计入固定内存。独立的
  `--draft-model`（DSpine 草稿 artifact）仍不计入，按老行为忽略。
- **投机解码**：`--spec` 留空时引擎会自动选择 artifact 自带的 drafter（例如 Muse Glimmer 的
  DFlash2、Qwen4 的 MTP）；预检按自动选择的后端把它的权重与运行时开销计入（显式填了
  `--draft-tokens` 时引擎不会进入自动选择，预检也不计），`--spec none` 显式关闭草稿后端。

主机的账只统计**固定驻留**的数据：host experts（artifact bindings 中 `experts` 段的真实字节）、
host embedding、overlay 视觉塔和 RAM 表；磁盘驻留的数据交给 page cache，不要求固定内存。所以内含
20 GiB n-gram 表的 Qwen4 MoE 产物即使专家在主机内存，也不会按整文件大小算成显存权重。

**运行时**分两种：

- **MoE（`Qwen4ExpForCausalLM`，Qwen4-35B-A3B 等）**：KV 缓冲按模型几何算——全注意力层数 ×
  2（K/V）× KV 头数 × 每头维度 × 每元素字节（各 `--kv-dtype` 的字节数取 Flash-Next 的实测表），
  再加稀疏注意力 indexer 的 FP32 pooled keys（层数 × indexer_head_dim × 4 / 压缩比，每 token 每序列）。
  其余常量在 RTX 4080 SUPER、prefill-chunk 1024、int8/bf16 KV 上实测反推：基础开销 2050 MiB、
  每个并发序列 64 MiB、视觉 ~890 MiB、每个序列的 MTP 投机开销 ~20 MiB。对应实测点：
  8192×2 = 3.18 GiB、16384×2 = 3.36、32768×2 = 3.72、16384×1 = 3.12；关视觉 16384×2 = 2.49；
  开 MTP 16384×2 = 3.40、16384×1 = 3.14；bf16 16384×2 = 3.66。估算对这些点的误差 < 0.02 GiB。
- **其余（含稠密 Qwen3.5/3.8 27B）**：沿用原系数——固定开销 ~1.36 GiB，再按「每 token × 每序列
  8.7 KiB」增长（27B 混合架构 48 GDN + 16 全注意力上的三点拟合），带投机后端再加 ~0.2 GiB。

换架构时估算会偏保守或偏乐观，界面始终只当提示、不阻止启动。

## 自动最佳配置

点击顶栏的 **自动最佳配置** 按钮时，启动器才会调用 `POST /api/plan`，按**当前空闲显存 + 当前可用
物理内存**求一个可启动且 `max_context` 最大的方案，并写进表单。载入预设、刷新页面、下载后「设为
当前模型」都不会自动改写任何参数——高端玩家可以完全手动控制，随时再按自己的需要调整；按钮可反复
点击重新求解（没有模型文件时按钮禁用）。

- 放置优先级：**先保留能装下预设上下文的更快专家放置**（device > host > disk），选定的放置下
  再把 `max_context` 尽量抬高；只有当前放置装不下预设上下文时才自动改用 host/disk 专家。
  `max_concurrency` 保持预设值（host 专家只允许 1 个并发，因此并发 > 1 的预设不会自动改用 host
  专家）。host/disk 专家会为设备专家缓存预留空间：显式 `--expert-cache-mib` 优先，否则取
  1 GiB–4 GiB 之间约 12.5% 的空闲显存，剩余显存才用于 KV/上下文。`max_context` 不超过 artifact 的
  `max_position_embeddings`，也受显式 `kv_capacity` 上限约束。
- MoE 会枚举 experts 的 device / host / disk；支持的架构（Muse Glimmer、Qwen4/Flash-Next/Edge0、
  Hy4-Flash、Mistral 5、Qwen4 dense）还会枚举 input embedding 的 device / host。n-gram 表沿用
  预设的驻留方式（disk / ram / ram-hot）；当 host 专家/embedding 与 RAM 表放不进可用内存时，
  自动把表回退到 disk，确保仍能启动。
- 若显存总容量达到预设声明的 `min_vram_gb` 档位，且原布局在当前空闲显存/内存里按估算能装下，
  则自动方案不会把上下文降到预设值以下——例如 Muse Glimmer IQ2_XS 的 12 GB 档会保留 65,536
  上下文（上游 RTX 3060 12 GB 实测 11.4 GiB，启动器的预检为了保守多留了余量）。换更大的卡时，
  只要估算放得下，就会把上下文继续往上抬到 artifact 上限。只有带实测 KV 几何档案的架构
  （Muse Glimmer 与 Qwen4-35B-A3B/Flash-Next/Edge0 系列）会自动抬高上下文；其他架构只优化
  放置并保持预设上下文，不会用通用系数去猜一个更大的上下文。
- 模型文件不存在或不可解析时不会改任何值；读不到 GPU 空闲显存时也不会猜。自动调整后顶栏
  「预检」显示实际显存/内存两本账；若 12 GB 卡还被桌面占用了一部分显存，预检可能仍提示紧张，
  这时需要减少其他显存占用或降上下文。

## 参数分组

| 组 | 关键参数 |
|---|---|
| 模型 | `--model-id`、`--vision`、`--vision-max-tokens`、`--chat-template` |
| 容量 | `--max-context`、`--kv-capacity`（auto/整数）、`--kv-dtype`、`--max-concurrency`（1–8）、`--max-pending-requests`、`--pending-timeout-ms` |
| 性能与投机解码 | `--prefill-chunk`、`--spec mtp/dmtp/dflash/dflash2/dspark/dspine/dfly2/eagle3`（留空=自动，`none`=显式关闭）、`--draft-tokens`、`--draft-model`（DSpine/DMTP）、`--lm-head-draft`、`--ngram chain`（及子参数）、`--no-cuda-graph` |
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
| `--spec dspine` | 主模型不需要；`--draft-model` 指向的独立 drafter 里要有 `dspine` 组件 |
| `--vision` | `vision` |
| `--lm-head-draft` | `text` 组件里的 `proposal` 段（不是顶层组件） |

DSpine 是外挂草稿：`qwen3_8_27b_a8.ninfer` 本身只有 `mtp`/`dflash2`，没有 `dspine` 组件，所以
`--spec dspine` 不会因为主模型没有该组件而被禁用；校验改看 `--draft-model` 指向的 drafter
（必须存在、含 `dspine` 组件，拆分件的续卷齐全）。

形状示例：`bonsai25-VL-MTP-v2.ninfer` 只有 `mtp`/`text`/`vision`，所以 Bonsai 只能
`--spec mtp`；`qwen3_8_27b_a8.ninfer` 带 `mtp` 与 `dflash2`，可用 `--spec dflash2`，但
`--spec dflash` 会被拒绝。`--max-context` 也会对照产物声明的 `max_position_embeddings` 校验，
超过直接报错而不是等 serve 拒绝。

**视觉默认打开**：用户自己换到一个带 vision 组件的产物时，`--vision` 会自动勾上并提示（并从此刻起
让 `--vision-max-tokens` 显现）；用户手动取消过的那一个产物会被记住（按路径），再选回来不会又勾上。
载入预设属于程序改值，不触发这个自动勾选——预设想关就得关。

不支持的能力不是"灰一下"就算：**切换模型时表单会自动纠正**已选的值（例如从 Qwen 的
`--spec dflash2` 切到 Bonsai 会自动改成 `--spec mtp`，并提示原因；`--vision`/`--lm-head-draft`
在不支持的产物上会被取消勾选），避免留下一个"看起来能选、启动必失败"的组合。

**拆分产物**（入口 `.ninfer` + 续卷 `.part-NNNN`，如无审查 Q6_K / Q8_0）在「模型文件」里只填
入口；入口目录里写明了续卷清单。模型文件下方会标出「拆分产物：入口 + N 个续卷」，续卷缺失或
字节数不符时校验报错并阻止启动；把续卷本身填进模型文件也会被直接指出，提示改成同目录的入口。
模型下拉列出来的只有入口，标注的体积与显存预检按入口 + 全部续卷的总大小算。

## 档案（profile）

- 档案 = 一整套参数（含引擎路径与模型文件），保存在
  `%LOCALAPPDATA%\NInfer-Launcher\profiles.json`；
- 首次运行自动导入内置预设，对应仓库的 `start-*.bat`：
  `Qwen3.8-27B int8 · 4080s/4090`、`Bonsai2.5-27B VL · 4080s/4090/5060Ti`、
  `GSQ-RCO IQ3_S/IQ3_XXS/IQ2_S · 4080s/4090/5060Ti`
  （DSpine 的两个预设只在装了对应 artifact 时出现）；
- 无审查 Qwen4-35B-A3B 另有五档内置预设：AD-IQ2_XS ≥24 GB，AD-IQ3_S / AD-IQ4_XS ≥32 GB，
  AD-Q6_K / AD-Q8_0 ≥48 GB；Q6_K/Q8_0 是拆分产物，预设只写入口；
- **按硬件过滤预设**：内置预设同时声明 `arch`（`sm89` / `sm120a` / 通用）、`min_vram_gb` 与可选的
  `min_ram_gb`。下拉默认只列三项都满足本机的内置预设；旁边的 **显示全部 / 只看本机** 按钮切换，选择
  记在浏览器 localStorage。**自己保存的档案永远显示**。识别不出显卡或内存对应项时不按该项过滤；
  状态行会列出 `显存不足 / 内存不足 / 架构不符` 各隐藏了多少个，并显示本机显存与内存。
- `min_vram_gb` 来自 config 注释的实测卡档（8/12/16/24/48/96 GB），是**该配置的推荐卡档**而不是精确
  的显存需求；精确的显存/内存两本账看顶栏「预检」。因此 host 专家预设可能标 ≥24 GB 但主机内存需要
  100+ GB（有 `min_ram_gb` 的预设会按主机内存过滤）；显存不够时请选 host/disk 配置或手动设置
  `--expert-residency`，仅靠主机内存不会让 device 模式的预设自动变成 host 模式。
- **默认与记忆**：第一次打开且没有「上次使用」时，`suggest_preset` 在满足架构/显存/内存且模型文件
  已在本地的预设里挑档位最高、名字最大的一个（一个本地模型都没有时退回全部候选），自动载入并在
  状态行注明「已按显卡自动选择」。之后每次载入都会写入 `settings.json` 的 `last_profile`，下次打开
  恢复同一个档案；刷新页面时若表单里还没有 artifact，会重新载入该档案的值。
- `nvidia-smi` 读不到时不猜、预设全列、过滤按钮禁用；内存读不到时只跳过内存过滤。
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
| `tools\launcher\runtime\python`（归档内） | 归档预装的 CPython 3.11.9 与依赖（优先使用） |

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
