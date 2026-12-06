from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from tools.convert.qwen4_moe import build_model, text_config
from tools.convert.sources.safetensors import SafetensorsSource

H = 16
VOCAB = 32
HEADS = 2
KV_HEADS = 1
HEAD_DIM = 8
HC = 4
LOWRANK = 8
STREAM = HC * H
EXPERTS = 4
MOE_INTER = 8
SHARED = 4
IDX_HEADS = 2
IDX_KV = 1
IDX_DIM = 4
PLE_SHARDS = 2
PLE_ROWS = 3
PLE_HEADS = 4
PLE_WIDTH = H // PLE_HEADS


def _text() -> dict:
    return {
        "hidden_size": H,
        "vocab_size": VOCAB,
        "num_hidden_layers": 2,
        "max_position_embeddings": 1_048_576,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rope_parameters": {
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
        },
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 2,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 3,
        "num_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": MOE_INTER,
        "shared_expert_intermediate_size": SHARED,
        "hc_count": HC,
        "hc_lowrank": LOWRANK,
        "indexer_budget": 8,
        "indexer_compress_ratio": 2,
        "indexer_head_dim": IDX_DIM,
        "indexer_kv_heads": IDX_KV,
        "indexer_n_heads": IDX_HEADS,
        "output_gate_type": "sigmoid",
        "ple_layer_ids": [1],
        "ngram_size": 3,
        "heads_per_ngram": PLE_HEADS // 2,
        "ngram_vocab_size_base": 16,
        "make_ngram_vocab_size_divisible_by": 8,
        "split_ngram_parts": PLE_SHARDS,
        "ple_conv_kernel_size": 3,
        "ple_embed_dim": H,
        "eos_token_id": 1,
    }


def _config() -> dict:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": _text(),
    }


def _hyper(prefix: str, tensors: dict, counter) -> None:
    tensors[prefix + "hc_norm.weight"] = torch.arange(counter, counter + STREAM).float()
    counter += STREAM
    tensors[prefix + "input_mix_weight_down.weight"] = torch.arange(
        counter, counter + LOWRANK * STREAM
    ).float().reshape(LOWRANK, STREAM)
    counter += LOWRANK * STREAM
    tensors[prefix + "input_mix_weight_up.weight"] = torch.arange(
        counter, counter + STREAM * LOWRANK
    ).float().reshape(STREAM, LOWRANK)
    counter += STREAM * LOWRANK
    tensors[prefix + "block_inject_weight.weight"] = torch.arange(
        counter, counter + HC * STREAM
    ).float().reshape(HC, STREAM)


def _tensors() -> dict:
    tensors: dict = {}
    tensors["model.embed_tokens.weight"] = torch.arange(VOCAB * H).float().reshape(VOCAB, H)
    tensors["lm_head.weight"] = torch.arange(VOCAB * H).float().reshape(VOCAB, H) + 1.0
    tensors["model.hyper_connection_mixer.hc_norm.weight"] = torch.ones(STREAM)
    tensors["model.hyper_connection_mixer.input_mix_weight_down.weight"] = torch.ones(
        LOWRANK, STREAM
    )
    tensors["model.hyper_connection_mixer.input_mix_weight_up.weight"] = torch.ones(
        STREAM, LOWRANK
    )

    qkv = 2 * 4 + 2 * 4
    z = 2 * 4
    for layer in (0, 1):
        prefix = f"model.layers.{layer}."
        _hyper(prefix + "attn_hyper_connection.", tensors, 1.0)
        _hyper(prefix + "mlp_hyper_connection.", tensors, 1000.0)
        tensors[prefix + "mlp.gate.weight"] = torch.arange(EXPERTS * H).float().reshape(
            EXPERTS, H
        )
        tensors[prefix + "mlp.experts.gate_up_proj"] = torch.arange(
            EXPERTS * 2 * MOE_INTER * H
        ).float().reshape(EXPERTS, 2 * MOE_INTER, H)
        tensors[prefix + "mlp.experts.down_proj"] = torch.arange(
            EXPERTS * H * MOE_INTER
        ).float().reshape(EXPERTS, H, MOE_INTER)
        for field, width in (("gate", SHARED), ("up", SHARED)):
            tensors[prefix + f"mlp.shared_expert.{field}_proj.weight"] = torch.arange(
                width * H
            ).float().reshape(width, H)
        tensors[prefix + "mlp.shared_expert.down_proj.weight"] = torch.arange(
            H * SHARED
        ).float().reshape(H, SHARED)
        tensors[prefix + "mlp.shared_expert_gate.weight"] = torch.zeros(1, H)

    tensors["model.layers.0.linear_attn.in_proj_qkv.weight"] = torch.arange(qkv * H).float().reshape(
        qkv, H
    )
    tensors["model.layers.0.linear_attn.in_proj_z.weight"] = torch.arange(z * H).float().reshape(
        z, H
    )
    tensors["model.layers.0.linear_attn.out_proj.weight"] = torch.arange(H * z).float().reshape(
        H, z
    )
    tensors["model.layers.0.linear_attn.in_proj_a.weight"] = torch.arange(2 * H).float().reshape(2, H)
    tensors["model.layers.0.linear_attn.in_proj_b.weight"] = torch.arange(2 * H).float().reshape(2, H)
    tensors["model.layers.0.linear_attn.conv1d.weight"] = torch.arange(qkv * 3).float().reshape(
        qkv, 1, 3
    )
    tensors["model.layers.0.linear_attn.A_log"] = torch.zeros(2)
    tensors["model.layers.0.linear_attn.dt_bias"] = torch.zeros(2)
    tensors["model.layers.0.linear_attn.norm.weight"] = torch.ones(4)

    tensors["model.layers.1.self_attn.q_proj.weight"] = torch.arange(
        HEADS * 2 * HEAD_DIM * H
    ).float().reshape(HEADS * 2 * HEAD_DIM, H)
    tensors["model.layers.1.self_attn.k_proj.weight"] = torch.arange(KV_HEADS * HEAD_DIM * H).float().reshape(
        KV_HEADS * HEAD_DIM, H
    )
    tensors["model.layers.1.self_attn.v_proj.weight"] = torch.arange(KV_HEADS * HEAD_DIM * H).float().reshape(
        KV_HEADS * HEAD_DIM, H
    )
    tensors["model.layers.1.self_attn.o_proj.weight"] = torch.arange(H * HEADS * HEAD_DIM).float().reshape(
        H, HEADS * HEAD_DIM
    )
    tensors["model.layers.1.self_attn.q_norm.weight"] = torch.ones(HEAD_DIM)
    tensors["model.layers.1.self_attn.k_norm.weight"] = torch.ones(HEAD_DIM)
    indexer = (IDX_HEADS + IDX_KV) * IDX_DIM
    tensors["model.layers.1.self_attn.indexer.index_qk_proj.weight"] = torch.arange(
        indexer * H
    ).float().reshape(indexer, H)
    tensors["model.layers.1.self_attn.indexer.q_layernorm.weight"] = torch.ones(IDX_DIM)
    tensors["model.layers.1.self_attn.indexer.k_layernorm.weight"] = torch.ones(IDX_DIM)

    ple = "model.layers.0.ple."
    tensors[ple + "key_proj.weight"] = torch.arange(STREAM * H).float().reshape(STREAM, H)
    tensors[ple + "value_proj.weight"] = torch.arange(H * H).float().reshape(H, H)
    for name in ("norm_key", "norm_query", "norm_conv"):
        tensors[ple + name + ".weight"] = torch.ones(STREAM)
    tensors[ple + "conv1d.weight"] = torch.arange(STREAM * 3).float().reshape(STREAM, 1, 3)
    embedding = ple + "ple_embedding."
    tensors[embedding + "layer_multipliers"] = torch.tensor([3, 5, 7], dtype=torch.int64)
    tensors[embedding + "ngram_heads_offsets"] = torch.tensor([0, 10, 20, 30], dtype=torch.int64)
    tensors[embedding + "ngram_heads_vocab_sizes"] = torch.tensor(
        [10, 10, 10, 10], dtype=torch.int64
    )
    for shard in range(PLE_SHARDS):
        tensors[embedding + f"ngram_embedding.shard_{shard}.weight"] = torch.arange(
            PLE_ROWS * PLE_WIDTH
        ).float().reshape(PLE_ROWS, PLE_WIDTH) + float(shard * 100)
    # The released checkpoint is multimodal: the text tower lives under
    # ``model.language_model.`` while ``lm_head`` stays at the top level.
    return {
        key.replace("model.", "model.language_model.", 1)
        if key.startswith("model.")
        else key: value
        for key, value in tensors.items()
    }


def _checkpoint(path, config: dict, tensors: dict) -> SafetensorsSource:
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    save_file(tensors, path / "model.safetensors")
    for role, value in {
        "tokenizer.json": {"model": {"vocab": {str(i): i for i in range(6)}}},
        "tokenizer_config.json": {},
        "generation_config.json": {},
        "preprocessor_config.json": {"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2},
        "video_preprocessor_config.json": {
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
        },
    }.items():
        (path / role).write_text(json.dumps(value))
    (path / "chat_template.jinja").write_text("{{ messages }}")
    return SafetensorsSource(path)


def test_text_config_keeps_qwen4_structure(tmp_path):
    config = text_config(_config(), mtp=False)
    assert config["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    assert config["max_position_embeddings"] == 1_048_576
    assert config["hc_count"] == HC and config["hc_lowrank"] == LOWRANK
    assert config["indexer_budget"] == 8 and config["indexer_compress_ratio"] == 2
    assert config["output_gate_type"] == "sigmoid"
    assert config["ple"]["layers"] == [0]
    assert config["ple"]["heads_per_ngram"] == PLE_HEADS // 2
    assert "intermediate_size" not in config


def test_ple_layer_must_be_linear(tmp_path):
    config = _config()
    config["text_config"]["ple_layer_ids"] = [2]
    with pytest.raises(ValueError, match="linear-attention"):
        text_config(config, mtp=False)


def test_build_model_maps_hyper_indexer_and_ple(tmp_path):
    source = _checkpoint(tmp_path / "ckpt", _config(), _tensors())
    model = build_model(source)
    roles = set(model.parameters)
    assert {
        "text/token_embedding",
        "text/output_head",
        "text/hyper/mixer/norm",
        "text/hyper/mixer/in_down",
        "text/hyper/mixer/in_up",
        "text/layers/0/attn_hyper/norm",
        "text/layers/0/attn_hyper/inject",
        "text/layers/1/mlp_hyper/inject",
        "text/layers/1/attention/indexer/query",
        "text/layers/1/attention/indexer/key",
        "text/layers/0/ple/key",
        "text/layers/0/ple/convolution",
        "text/layers/0/ple/embedding/shard_1",
    } <= roles
    assert "text/layers/1/attention/indexer/query" in roles
    assert "text/layers/0/ple/embedding/shard_0" in roles
    # Qwen4 normalizes through the final hyper-connection mixer, so no top-level norm exists.
    assert "text/final_norm" not in roles
    assert "mtp/input_projection" not in roles

    parameters = model.parameters
    assert tuple(parameters["text/layers/0/attn_hyper/in_down"].shape) == (LOWRANK, STREAM)
    assert tuple(parameters["text/layers/1/attn_hyper/in_up"].shape) == (STREAM, LOWRANK)
    assert tuple(parameters["text/layers/1/attn_hyper/inject"].shape) == (HC, STREAM)
    assert tuple(parameters["text/layers/1/attention/indexer/query"].shape) == (
        IDX_HEADS * IDX_DIM,
        H,
    )
    assert tuple(parameters["text/layers/1/attention/indexer/key"].shape) == (IDX_KV * IDX_DIM, H)
    assert tuple(parameters["text/layers/0/ple/convolution"].shape) == (3, STREAM)
    assert tuple(parameters["text/layers/0/ple/embedding/shard_0"].shape) == (
        PLE_ROWS,
        PLE_WIDTH,
    )

    indexer = parameters["text/layers/1/attention/indexer/query"]
    source_rows = parameters["text/layers/1/attention/indexer/query"].source.values().reshape(
        IDX_HEADS * IDX_DIM, H
    )
    assert torch.equal(indexer.source.values().reshape(indexer.shape), source_rows)

    conv = parameters["text/layers/0/ple/convolution"]
    conv_values = conv.source.values().reshape(conv.shape)
    expected = _tensors()["model.language_model.layers.0.ple.conv1d.weight"].reshape(STREAM, 3).T
    assert torch.equal(conv_values, expected)

    hashing = model.components["text"]["config"]["ple"]["hashing"]
    assert hashing["multipliers"] == ["0x0000000000000003", "0x0000000000000005", "0x0000000000000007"]
    assert hashing["offsets"] == [0, 10, 20, 30]
    assert hashing["vocab_sizes"] == [10, 10, 10, 10]
