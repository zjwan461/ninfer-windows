# 已重转的产物：DSpine 与 Bonsai 2.5（2026-12-16 完成）

这些仓库里的权重是**早期 fork 的产物**，格式对不上当前引擎（引擎代码跟随上游）。2026-12-16 已用
当前仓库的转换器重新生成并上传，本文保留记录。

| 产物 | 之前状态 | 现在 |
|---|---|---|
| `zjwan461/Qwen3.8-27B-DSpine-int8-ninfer` | ❌ 启动失败：drafter 打包在模型里 | 仓库已删除；drafter 转为独立 artifact `qwen3_8_27b_dspine-drafter.ninfer`，与 `qwen3_8_27b_a8.ninfer` 同放 `zjwan461/Qwen3.8-27B-NInfer-int8` |
| `zjwan461/Qwen3.8-27B-DFlash2-int8-ninfer` | ✅ 可用 | 仓库已删除，`qwen3_8_27b_a8.ninfer` 原样复制进 `zjwan461/Qwen3.8-27B-NInfer-int8` |
| `zjwan461/bonsai2.5-27b-ninfer` 旧四档 | ❌ 启动失败：配置里有 `prism_hadamard` | 新增 `bonsai25-VL-MTP-v2.ninfer`（recipe `bonsai2_27b_ternary`，Hadamard 折进权重）；**旧四档 2026-12-16 已从 HF 删除** |
| `zjwan461/bonsai2-27b-ninfer` | ❌ 同一旧配方（`bonsai2_27b`，带 `prism_hadamard`） | **仓库已从 HF 删除** |
| `zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer` | ✅ 已实测可用 | 未动 |
| `zjwan461/Qwen4-35B-A3B-NInfer` / `-UD-IQ4_XS-…` | ✅ 已实测可用 | 未动 |

## DSpine

当前引擎要求 drafter 是独立 artifact（`--spec dspine --draft-model PATH`，`--draft-tokens` 1..15）。
转换：

```bash
python -m tools.convert --model <DSpine checkpoint> --recipe dspine_q8 \
  --out qwen3_8_27b_dspine-drafter.ninfer
```

- 源：`tencent/Qwen3.8-27B-DSpine-b16` 的 revision `5f54174d`（`DFlashDraftModel` 形状；该仓库
  现在的 `main` 已改名 `DSpineDraftModel`，转换器只认 `DFlashDraftModel`，所以要指定 revision）。
- 产物唯一组件是 `dspine`，2.43 GB。
- 启动：`ninfer-serve.exe qwen3_8_27b_a8.ninfer --spec dspine --draft-model qwen3_8_27b_dspine-drafter.ninfer --draft-tokens 15`。
- launcher 的 `Qwen3.8-27B int8 + DSpine` 预设已改成 a8 主模型 + `--draft-model`。

## Bonsai 2.5

`bonsai25-VL-MTP.ninfer` 的 text config 里有 `prism_hadamard`，当前引擎不认识。v2 在转换时就把旋转
折进权重：

```bash
python -m tools.convert --model <Qwen3.8-27B base 配置目录> --recipe bonsai2_27b_ternary \
  --components text,vision,mtp \
  --source ternary=<PrismML 的 *-mtp.gguf> --source vision=<mmproj BF16 GGUF> \
  --out bonsai25-VL-MTP-v2.ninfer
```

- 源：`prism-ml/Ternary-Bonsai-2.5-27B-GGUF` 的 `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` 与
  `Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf`；recipe 只认 `ternary` / `vision` 这两个 source 名
  （本文旧版写的 `gguf=` / `--source vision=` 对不上代码）。
- `bonsai25-VL-MTP-v2.ninfer` 6.48 GB，1061 个对象；旧四档 2026-12-16 已从 HF 删除（只留 v2）。
- launcher 预设与下载目录条目已指向 v2。

## 校验

```bash
ninfer-serve.exe <新产物> --max-context 4096 --kv-capacity 4096 --max-concurrency 1
```

出现 `weights ready` 与 `listening on` 即加载成功；随后用 `/v1/chat/completions` 发一条请求确认。
