"""Qwen4-MoE checkpoint mapping (``Qwen4MoeForConditionalGeneration``).

Qwen4 keeps the Qwen3.5 block layout for Gated DeltaNet and the sparse MoE but replaces the
dense residual path with four-stream hyper-connections, adds a block-sparse indexer to every
full-attention layer, and inserts one n-gram PLE layer.  This module maps those additions onto
artifact parameters; the Qwen3.5 roles (``text/layers/N/{input_norm,gdn,attention,mlp,moe}``)
keep their names so the loader and planner code that is shared with Qwen3.5 stays unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .model import Model
from .qwen3_5 import (
    _Builder as _Qwen35Builder,
    _f32,
    _fixed,
    _has_model_config,
    _positive,
    _rope_source,
    vision_config,
)
from .resources import load_resources
from .sources.safetensors import SafetensorsSource

TEXT_ARCH = "Qwen4MoeForConditionalGeneration"
TEXT_MODEL_TYPE = "qwen4_moe_text"
MTP_ARCH = "Qwen4MoeMTP"

# ``ple_layer_ids`` is one-based; artifacts address layers from zero.
_PLE_KEYS = (
    "ngram_size",
    "heads_per_ngram",
    "vocab_size_base",
    "vocab_divisible_by",
    "split_parts",
    "conv_kernel_size",
    "embed_dim",
    "eos_token_id",
)


def _text_prefix(source: dict) -> str:
    return "model.language_model." if "text_config" in source else "model."


def text_config(source: dict, *, mtp: bool) -> dict:
    """Normalize the checkpoint text section into the artifact config Qwen4's loader reads."""
    architectures = source.get("architectures")
    if architectures != [TEXT_ARCH]:
        raise ValueError(f"unsupported Qwen4 text architecture {architectures!r}")
    raw = source.get("text_config", source)
    _fixed(raw, "hidden_act", "silu", "text")
    _fixed(raw, "attention_bias", False, "text")
    result: dict = {"architectures": [TEXT_ARCH], "model_type": TEXT_MODEL_TYPE}
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings"):
        result[key] = _positive(raw.get(key), "text." + key)
    tied = raw.get("tie_word_embeddings", source.get("tie_word_embeddings", False))
    if type(tied) is not bool:
        raise ValueError("text.tie_word_embeddings must be boolean")
    result["tie_word_embeddings"] = tied
    result["rms_norm_eps"] = _f32(raw.get("rms_norm_eps", 1e-6), "text.rms_norm_eps")
    layers = raw.get("layer_types")
    if (
        not isinstance(layers, list)
        or len(layers) != result["num_hidden_layers"]
        or any(kind not in ("full_attention", "linear_attention", "indexed_attention") for kind in layers)
    ):
        raise ValueError("text.layer_types must describe every block")
    layers = ["full_attention" if kind == "indexed_attention" else kind for kind in layers]
    if "full_attention" not in layers:
        raise ValueError("Qwen4 requires full-attention layers for the sparse indexer")
    result["layer_types"] = list(layers)

    for key in ("num_attention_heads", "num_key_value_heads", "head_dim"):
        result[key] = _positive(raw.get(key), "text." + key)
    if result["num_attention_heads"] % result["num_key_value_heads"]:
        raise ValueError("text attention heads must be divisible by KV heads")
    rope = _rope_source(raw, "text")
    _fixed(rope, "mrope_interleaved", True, "text.rope_parameters")
    factor = _f32(
        rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 0.25)),
        "partial_rotary_factor",
    )
    theta = _f32(rope.get("rope_theta", raw.get("rope_theta", 10_000_000)), "rope_theta")
    sections = rope.get("mrope_section")
    if (
        not isinstance(sections, list)
        or len(sections) != 3
        or any(type(v) is not int or v < 0 for v in sections)
    ):
        raise ValueError("mrope_section must contain three nonnegative integers")
    rotary = int(result["head_dim"] * factor)
    if factor > 1 or rotary <= 0 or rotary % 2 or sum(sections) != rotary // 2:
        raise ValueError("MRoPE sections and rotary width disagree")
    axes = [
        1
        if r % 3 == 1 and r < 3 * sections[1]
        else 2 if r % 3 == 2 and r < 3 * sections[2] else 0
        for r in range(rotary // 2)
    ]
    if [axes.count(i) for i in range(3)] != sections:
        raise ValueError("MRoPE sections exceed the interleaved axis ranges")
    result["rope_parameters"] = {
        "rope_theta": theta,
        "partial_rotary_factor": factor,
        "mrope_section": list(sections),
    }

    _fixed(raw, "mamba_ssm_dtype", "float32", "text")
    for key in (
        "linear_num_key_heads",
        "linear_key_head_dim",
        "linear_num_value_heads",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    ):
        result[key] = _positive(raw.get(key), "text." + key)
    if result["linear_num_value_heads"] % result["linear_num_key_heads"]:
        raise ValueError("linear value heads must be divisible by key heads")
    for key in (
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
    ):
        result[key] = _positive(raw.get(key), "text." + key)
    if "intermediate_size" in raw:
        raise ValueError("Qwen4 text config carries a dense FFN width")

    result["hc_count"] = _positive(raw.get("hc_count"), "text.hc_count")
    result["hc_lowrank"] = _positive(raw.get("hc_lowrank"), "text.hc_lowrank")
    for key in (
        "indexer_budget",
        "indexer_compress_ratio",
        "indexer_head_dim",
        "indexer_kv_heads",
        "indexer_n_heads",
    ):
        result[key] = _positive(raw.get(key), "text." + key)
    if result["indexer_budget"] % result["indexer_compress_ratio"]:
        raise ValueError("indexer_budget must be a multiple of the compression ratio")
    gate = raw.get("output_gate_type", "sigmoid")
    if gate not in ("sigmoid", "silu"):
        raise ValueError(f"text.output_gate_type: unsupported gate {gate!r}")
    result["output_gate_type"] = gate
    result["ple"] = _ple(raw, layers, source)

    if mtp:
        block = raw.get("mtp")
        if not isinstance(block, dict):
            raise ValueError("text.mtp must describe the multi-token predictor")
        result["mtp"] = block
    return result


def _ple(raw: dict, layers: list[str], source: dict) -> dict:
    # HF keeps the PLE fields flat in the text config; artifacts group them under ``ple``.
    block = raw.get("ple") if isinstance(raw.get("ple"), dict) else raw
    ids = block.get("ple_layer_ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError("text.ple_layer_ids must list at least one layer")
    mapped = []
    for value in ids:
        if type(value) is not int or not 1 <= value <= len(layers):
            raise ValueError("text.ple_layer_ids must be one-based layer numbers")
        if layers[value - 1] != "linear_attention":
            raise ValueError("text.ple_layer_ids must reference linear-attention layers")
        mapped.append(value - 1)
    result = {"layers": mapped}
    source_keys = {
        "ngram_size": "ngram_size",
        "heads_per_ngram": "heads_per_ngram",
        "vocab_size_base": "ngram_vocab_size_base",
        "vocab_divisible_by": "make_ngram_vocab_size_divisible_by",
        "split_parts": "split_ngram_parts",
        "conv_kernel_size": "ple_conv_kernel_size",
        "embed_dim": "ple_embed_dim",
    }
    for target, name in source_keys.items():
        result[target] = _positive(block.get(name), "text." + name)
    heads = (result["ngram_size"] - 1) * result["heads_per_ngram"]
    if heads <= 0 or result["embed_dim"] % heads:
        raise ValueError("text.ple_embed_dim must split evenly across n-gram heads")
    eos = block.get("eos_token_id", raw.get("eos_token_id", source.get("eos_token_id")))
    if type(eos) is not int:
        raise ValueError("text.eos_token_id must be an integer")
    result["eos_token_id"] = eos
    return result


def _ple_hashing(base: SafetensorsSource, config: dict) -> dict:
    """Read the deterministic n-gram hash metadata (64-bit multipliers as hex strings)."""
    import torch  # noqa: PLC0415 - conversion-only dependency

    prefix = _text_prefix(base.config)
    layer = config["ple"]["layers"][0]
    root = prefix + f"layers.{layer}.ple.ple_embedding."
    multipliers = base.read_flat(root + "layer_multipliers").to(torch.int64).tolist()
    offsets = base.read_flat(root + "ngram_heads_offsets").to(torch.int64).tolist()
    sizes = base.read_flat(root + "ngram_heads_vocab_sizes").to(torch.int64).tolist()
    if not len(multipliers) == config["ple"]["ngram_size"]:
        raise ValueError("ple.layer_multipliers width differs from ngram_size")
    if len(offsets) != len(sizes):
        raise ValueError("ple head offsets and vocab sizes disagree")
    return {
        "multipliers": [f"0x{int(value) & 0xFFFFFFFFFFFFFFFF:016x}" for value in multipliers],
        "offsets": [int(value) for value in offsets],
        "vocab_sizes": [int(value) for value in sizes],
    }


class _Builder(_Qwen35Builder):
    def validate_source(self, selected, original, name):
        # The parent validates Qwen3.5 configs; Qwen4 components only ever come from the same
        # checkpoint, so compare the few fields whose mismatch would silently corrupt roles.
        if selected is original or not _has_model_config(selected):
            return
        actual = text_config(selected.config, mtp=name.startswith("mtp/"))
        expected = self.model.components["text"]["config"]
        fields = {"hidden_size"}
        if name.endswith(("token_embedding", "output_head")):
            fields.add("vocab_size")
        if "/mlp/" in name or "/moe/" in name:
            fields.update(("num_experts", "moe_intermediate_size"))
        if name.endswith("/moe/router"):
            fields.add("num_experts")
        _check = {key: expected.get(key) for key in fields if key in expected}
        for key, value in _check.items():
            if actual.get(key) != value:
                raise ValueError(
                    f"{name}: source {key} {actual.get(key)!r} differs from the artifact {value!r}"
                )
        if "/layers/" in name:
            index = int(name.split("/layers/", 1)[1].split("/", 1)[0])
            compatible = index < len(actual["layer_types"]) and (
                actual["layer_types"][index]
                == self.model.components["text"]["config"]["layer_types"][index]
            )
            if not compatible:
                raise ValueError(f"{name}: source layer topology differs")

    def hyper(self, prefix: str, source_prefix: str, store, config, *, inject: bool) -> None:
        width = config["hc_count"] * config["hidden_size"]
        lowrank = config["hc_lowrank"]
        self.add(prefix + "norm", store, source_prefix + "hc_norm.weight", (width,))
        self.add(
            prefix + "in_down",
            store,
            source_prefix + "input_mix_weight_down.weight",
            (lowrank, width),
            inputs=(prefix + "residual",),
        )
        self.add(
            prefix + "in_up",
            store,
            source_prefix + "input_mix_weight_up.weight",
            (width, lowrank),
            inputs=(prefix + "hyper_lowrank",),
        )
        if inject:
            self.add(
                prefix + "inject",
                store,
                source_prefix + "block_inject_weight.weight",
                (config["hc_count"], width),
                inputs=(prefix + "hyper_normed",),
            )

    def indexer(self, prefix: str, source_prefix: str, store, config) -> None:
        width = config["hidden_size"]
        d = config["indexer_head_dim"]
        query_heads = config["indexer_n_heads"]
        key_width = config["indexer_kv_heads"] * d
        for role, start, count in (
            ("query", 0, query_heads * d),
            ("key", query_heads * d, key_width),
        ):
            self.add(
                prefix + "attention/indexer/" + role,
                store,
                source_prefix + "self_attn.indexer.index_qk_proj.weight",
                (count, width),
                source_shape=((query_heads + config["indexer_kv_heads"]) * d, width),
                rows=((start, start + count),),
                inputs=(prefix + "mixer_input",),
            )
        for role, field in (("query_norm", "q_layernorm"), ("key_norm", "k_layernorm")):
            self.add(
                prefix + "attention/indexer/" + role,
                store,
                source_prefix + "self_attn.indexer." + field + ".weight",
                (d,),
                source_shape=None,
            )

    def ple(self, prefix: str, source_prefix: str, store, config) -> None:
        width = config["hidden_size"]
        ple = config["ple"]
        self.add(
            prefix + "ple/key",
            store,
            source_prefix + "ple.key_proj.weight",
            (config["hc_count"] * width, width),
            inputs=(prefix + "ple_input",),
        )
        self.add(
            prefix + "ple/value",
            store,
            source_prefix + "ple.value_proj.weight",
            (width, width),
            inputs=(prefix + "ple_input",),
        )
        for role, field in (
            ("norm_key", "norm_key"),
            ("norm_query", "norm_query"),
            ("norm_conv", "norm_conv"),
        ):
            self.add(
                prefix + "ple/" + role,
                store,
                source_prefix + "ple." + field + ".weight",
                (config["hc_count"] * width,),
                source_shape=None,
            )
        conv = config["ple"]["conv_kernel_size"]
        self.add(
            prefix + "ple/convolution",
            store,
            source_prefix + "ple.conv1d.weight",
            (conv, config["hc_count"] * width),
            source_shape=(config["hc_count"] * width, 1, conv),
            transpose=(2, 0, 1),
        )
        root = source_prefix + "ple.ple_embedding.ngram_embedding."
        for shard in range(ple["split_parts"]):
            source = root + f"shard_{shard}.weight"
            info = store.describe(source)
            self.add(
                prefix + f"ple/embedding/shard_{shard}",
                store,
                source,
                tuple(info.shape),
                direct="bf16",
            )

    def block(self, prefix: str, source_prefix: str, store, config, mixer) -> None:
        index = int(prefix.split("/")[2])
        self.hyper(prefix + "attn_hyper/", source_prefix + "attn_hyper_connection.", store, config, inject=True)
        if mixer == "full_attention":
            self.attention(prefix, source_prefix, store, config)
            self.indexer(prefix, source_prefix, store, config)
        else:
            self.gdn(prefix, source_prefix, store, config)
        self.hyper(prefix + "mlp_hyper/", source_prefix + "mlp_hyper_connection.", store, config, inject=True)
        self.moe(prefix, source_prefix, store, config)
        if "ple" in config and index in config["ple"]["layers"]:
            self.ple(prefix, source_prefix, store, config)


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    selected = set(components)
    if "text" not in selected or selected - {"text", "vision", "mtp"}:
        raise ValueError("Qwen4 selects text and the optional vision/mtp components")
    del companions  # Qwen4 ships no draft heads
    config = text_config(base.config, mtp="mtp" in selected)
    config["ple"]["hashing"] = _ple_hashing(base, config)
    records: dict = {"text": {"config": config}}
    if "vision" in selected:
        vision = vision_config(base.config, config)
        # The shared builder names the tower after the Qwen3.5 text family; Qwen4's
        # vision tower is the same architecture under its own model_type.
        vision["model_type"] = "qwen4_moe_vision"
        records["vision"] = {"config": vision, "target": "text"}
    if "mtp" in selected:
        records["mtp"] = {"config": {"architectures": [MTP_ARCH]}, "target": "text"}
    refs, resources, count, special = load_resources(
        base.root,
        vocab_size=config["vocab_size"],
        vision_config=records["vision"]["config"] if "vision" in selected else None,
        overrides=resource_overrides,
    )
    for component, resource_refs in refs.items():
        records[component]["resources"] = resource_refs
    model = Model(records, resources=resources, token_count=count, special_token_ids=special)
    builder = _Builder(model)
    width, vocab = config["hidden_size"], config["vocab_size"]
    prefix = _text_prefix(base.config)
    builder.add("text/token_embedding", base, prefix + "embed_tokens.weight", (vocab, width))
    head = prefix + "embed_tokens.weight" if config["tie_word_embeddings"] else "lm_head.weight"
    builder.add(
        "text/output_head",
        base,
        head,
        (vocab, width),
        inputs=("text/final_hidden",) + (("mtp/final_hidden",) if "mtp" in selected else ()),
    )
    # Qwen4 has no top-level RMSNorm: the last hyper-connection mixer is the final normalization,
    # so `text/final_norm` is intentionally absent from the artifact.
    if base.has(prefix + "norm.weight"):
        builder.add("text/final_norm", base, prefix + "norm.weight", (width,))
    for index, kind in enumerate(config["layer_types"]):
        builder.block(f"text/layers/{index}/", prefix + f"layers.{index}.", base, config, kind)
    builder.hyper("text/hyper/mixer/", prefix + "hyper_connection_mixer.", base, config, inject=False)
    if "mtp" in selected:
        builder.add(
            "mtp/fc_embedding",
            base,
            "mtp.fc_embedding.weight",
            (width, width),
            inputs=("mtp/embedding_normed",),
        )
        builder.add(
            "mtp/fc_hidden",
            base,
            "mtp.fc_hidden.weight",
            (width, width),
            inputs=("mtp/mixed_hidden",),
        )
        builder.add(
            "mtp/embedding_norm",
            base,
            "mtp.pre_fc_norm_embedding.weight",
            (width,),
            source_shape=None,
        )
        builder.add(
            "mtp/hidden_norm",
            base,
            "mtp.pre_fc_norm_hidden.weight",
            (config["hc_count"] * width,),
            source_shape=None,
        )
        builder.hyper("mtp/hyper/mixer/", "mtp.hyper_connection_mixer.", base, config, inject=False)
        builder.block("mtp/layers/0/", "mtp.layers.0.", base, config, "full_attention")
    if "vision" in selected:
        builder.vision(base, records["vision"]["config"], width)
    return model
