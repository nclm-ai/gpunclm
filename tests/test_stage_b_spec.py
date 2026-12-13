"""Contract checks for the Stage B v0.1 design configuration.

These tests validate the specification only; they do not imply that the
Stage B neural model or training runtime has been implemented.
"""
from __future__ import annotations

import json
from pathlib import Path


CONFIG_PATH = Path(__file__).parents[1] / "configs" / "stage_b_v0_1.json"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_stage_b_is_explicitly_design_only() -> None:
    config = load_config()
    assert config["experiment"] == "stage_b_v0_1"
    assert config["status"] == "design_only"
    assert config["runtime"]["framework_dependency_added"] is False


def test_architecture_preserves_one_unified_shared_model() -> None:
    architecture = load_config()["architecture"]
    assert architecture["one_unified_model"] is True
    assert architecture["one_shared_backbone"] is True
    assert architecture["model_lineage"] == "nclm_unified"
    assert architecture["active_modalities"] == ["text"]
    assert set(architecture["reserved_modalities"]) == {
        "image", "audio", "video"
    }


def test_attention_dimensions_are_consistent() -> None:
    architecture = load_config()["architecture"]
    assert (
        architecture["num_attention_heads"] * architecture["head_dimension"]
        == architecture["hidden_size"]
    )


def test_token_ids_fit_declared_vocabulary() -> None:
    tokenizer = load_config()["architecture"]["tokenizer"]
    special_ids = list(tokenizer["special_tokens"].values())
    assert tokenizer["byte_token_id_min"] == 0
    assert tokenizer["byte_token_id_max"] == 255
    assert len(set(special_ids)) == len(special_ids)
    assert min(special_ids) > tokenizer["byte_token_id_max"]
    assert max(special_ids) < tokenizer["vocab_size"]
    assert tokenizer["vocab_size"] == 259


def test_estimated_parameter_count_matches_declared_dimensions() -> None:
    architecture = load_config()["architecture"]
    width = architecture["hidden_size"]
    vocab = architecture["tokenizer"]["vocab_size"]
    modality_count = architecture["modality_embedding_count"]
    layers = architecture["num_layers"]
    ffn = architecture["feed_forward"]["hidden_size"]

    # Token/modality embeddings + four biased attention projections +
    # SwiGLU gate/up/down projections + two RMSNorm scales per block
    # + final RMSNorm. The output embedding is tied, so it is not counted twice.
    attention_params = 4 * (width * width + width)
    swiglu_params = (
        2 * (width * ffn + ffn)
        + (ffn * width + width)
    )
    per_block_norm_params = 2 * width
    expected = (
        vocab * width
        + modality_count * width
        + layers * (
            attention_params + swiglu_params + per_block_norm_params
        )
        + width
    )
    assert architecture["estimated_parameter_count"] == expected
