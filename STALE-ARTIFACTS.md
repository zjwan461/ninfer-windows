# 需要重转的产物：DSpine 与 Bonsai 2.5

这些仓库里的权重是**早期 fork 的产物**，格式对不上当前引擎（引擎代码跟随上游）。两者都能用当前
仓库的转换器重新生成，本文记录原因、命令和上传步骤，供之后执行。

| 产物 | 状态 | 原因 |
|---|---|---|
| `zjwan461/Qwen3.8-27B-DSpine-int8-ninfer` | ❌ 启动失败 | drafter 打包在模型里，当前引擎要求独立 artifact |
| `zjwan461/bonsai2.5-27b-ninfer` | ❌ 启动失败 | 配置里有 `prism_hadamard`，当前引擎不认识 |
| `zjwan461/bonsai2-27b-ninfer` | ⚠️ 同一配方，预计同样失败 | 同上 |
| `zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer` | ✅ 已实测可用 | GGUF 块直拷 |
| `zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer` | ✅ 已实测可用 | MTP 草稿，无额外组件 |
| `zjwan461/Qwen4-35B-A3B-NInfer` / `-UD-IQ4_XS-…` | ✅ 已实测可用 | 见各自 README |

## 1. DSpine：drafter 要独立成文件

## 1. DSpine：drafter 要独立成文件


`zjwan461/Qwen3.8-27B-DSpine-int8-ninfer` 里的 `qwen3_8_27b_dspine.ninfer`（20.64 GB）是本 fork
早期布局：它把 drafter 打包进模型文件，组件是

```
text, vision, mtp, dspine
```

而当前引擎要求 **drafter 是一个独立 artifact**（`docs/maintainer/dspine.md`）：

> NInfer runs a DSpine drafter as its own artifact beside the model: `--spec dspine --draft-model PATH`.
> … converts a checkpoint … into an artifact **whose only component is `dspine`**.

实测（`build-sm89` 的 `ninfer-serve.exe`，2026-12-16）：

| 命令 | 结果 |
|---|---|
| `--spec dspine` | `--spec dspine requires --draft-model PATH, the DSpine drafter artifact` |
| `--spec dspine --draft-model <同一个文件>` | `--spec dspine requires --draft-tokens in [1,15]` |
| 加上 `--draft-tokens 15` | `not a DSpine drafter artifact (its only component must be dspine)` |

所以 launcher 里 `Qwen3.8-27B int8 + DSpine（≥24/≥32 GB）` 两个预设目前**启动会失败**，等新产物
上传后需要改成传 `--draft-model`。

## 恢复步骤

### 1. 准备 DSpine checkpoint

需要 `DFlashDraftModel` 且 `dflash_config` 里带 `selected_prefix_code_bridge` 的权重（Tencent 发布的
那份，或你本地已有的 DSpine checkpoint）。转换器只认这个形状，别的会在 config 校验阶段被拒。

### 2. 转成独立 artifact

```bat
python -m tools.convert --model <DSpine checkpoint 目录> --recipe dspine_q8 --out qwen3_8_27b_dspine-drafter.ninfer
```

- `dspine_q8` / `dspine_bf16` 是两个官方 recipe；`q8` 与上游发布的 drafter 同档。
- 产物**唯一组件是 `dspine`**，体积远小于模型本体（上游发布的 drafter 是 0.5 GiB 级）。
- 转换器会自己拒绝"不是 DSpine drafter"的输入（`tools/convert/dspine.py`），不用先试错。

### 3. 启动方式

```bat
build-sm89\apps\ninfer-serve.exe <模型 artifact> ^
  --spec dspine --draft-model <drafter artifact> --draft-tokens 15 ^
  --max-context 262144 --kv-dtype int8 --max-concurrency 2 ^
  --ngram-residency ram --host 127.0.0.1 --port 8083
```

`--draft-tokens` 取值 1..15（上游在 3090 上用 15）。模型本体仍可用
`zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer`（`qwen3_8_27b_a8.ninfer`，同名权重、不带 drafter），
或直接用 `Qwen3.8-27B-GSQ-RCO-NInfer` 里任一量化。

### 4. 上传

新建一个仓库（不要覆盖旧的，旧的那份至少还能给老引擎用）：

```
zjwan461/Qwen3.8-27B-DSpine-drafter-NInfer-v3
  qwen3_8_27b_dspine-drafter.ninfer
  qwen3_8_27b_dspine-drafter.ninfer.conversion.json
  README.md      （写清 recipe、target、--draft-model 用法）
  SHA256SUMS
```

上传走 `http://localhost:11081` 代理：

```bat
set HF_TOKEN=<token>
set HTTPS_PROXY=http://localhost:11081
python -c "from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj=r'qwen3_8_27b_dspine-drafter.ninfer', path_in_repo='qwen3_8_27b_dspine-drafter.ninfer', repo_id='zjwan461/Qwen3.8-27B-DSpine-drafter-NInfer-v3', repo_type='model')"
```

### 5. 之后要改的地方

| 位置 | 改动 |
|---|---|
| `tools/launcher/config.py` 的 `MODEL_CATALOG` | 新增 drafter 条目（repo、filename、大小、`preset`） |
| `tools/launcher/config.py` 的 `builtin_presets()` | DSpine 预设换成 `draft_model` + `draft_tokens=15`；若预设字段没有 `draft_model`，需要先给 `Field` 加一个 `--draft-model` 映射 |
| 本文档 | 改写成"当前可用"，或删除 |
| 旧仓库 README | 标注"旧布局，仅适用于 2026-12 之前的引擎" |

## 参考

- 上游文档：`docs/maintainer/dspine.md`（drafter 的几何、taps、`--draft-tokens` 范围、实测数据）
- 转换器：`tools/convert/dspine.py`
- 相关错误信息已经在上面表格里，便于核对修复结果

## 2. Bonsai 2.5：`prism_hadamard` 不再是配置项

实测（`dist\...\ninfer-serve.exe`，2026-12-16）：

```
ERROR Qwen3.5 config: text config: unknown member prism_hadamard
```

`bonsai25-VL-MTP.ninfer` 的 text config 里有 `prism_hadamard`（Bonsai 的 Prism 三元权重是把每个投影
做归一化 Walsh–Hadamard 旋转后再量化）。旧 fork 把这个旋转记录在配置里、由引擎在加载时处理；当前
引擎不认识这个成员，改成**转换时就把旋转折叠进权重**：

```bat
python -m tools.convert --model <Qwen3.8-27B base 配置目录> --recipe bonsai2_27b_ternary ^
  --components text,vision,mtp ^
  --source gguf=<PrismML 的 GGUF，带 -mtp 的那个> ^
  --source vision=<mmproj BF16 GGUF> ^
  --out bonsai25-VL-MTP-v2.ninfer
```

- recipe 在 `tools/convert/ternary.py`（`RECIPES = {"bonsai2_27b_ternary": ...}`），它读 GGUF 里的
  `prism.hadamard.*` 元数据并在转换阶段应用；
- 当前 `bonsai25-VL-MTP.ninfer` 是 `recipe: bonsai2_27b`（旧 fork 的配方），所以必然不兼容；
- 上传到同一个仓库的新文件名（例如 `bonsai25-VL-MTP-v2.ninfer`），保留旧文件供老引擎使用；
- 之后改 `tools/launcher/config.py` 的 `MODEL_CATALOG` 与 `builtin_presets()` 指向新文件即可。

## 3. 校验方法

```bat
build-sm89\apps\ninfer-serve.exe <新产物> --max-context 4096 --kv-capacity 4096 --max-concurrency 1
```

出现 `weights ready` 与 `listening on` 即加载成功；随后用 `/v1/chat/completions` 发一条请求确认。
