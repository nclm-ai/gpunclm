from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from nclm.checkpoints.manager import save_checkpoint
from nclm.curriculum.english import ENGLISH_STAGES, build_english_curriculum
from nclm.neural.tokenizer import ByteTokenizer
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.training.text_data import (
    TextManifestError,
    build_split_sequences,
    load_text_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
V05_CONFIG = ROOT / "configs" / "stage_b_v0_5.json"
V06_CONFIG = ROOT / "configs" / "stage_b_v0_6.json"


def _tokenizer_config() -> dict[str, object]:
    tokenizer = ByteTokenizer()
    return {
        "name": tokenizer.version,
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }


def test_curriculum_build_has_eight_stages_and_is_split_safe(tmp_path: Path) -> None:
    out = tmp_path / "english"
    result = build_english_curriculum(out)
    corpus = load_text_manifest(out / "manifest.jsonl")

    assert len(ENGLISH_STAGES) == 8
    assert result["document_count"] == 92
    assert result["documents_by_split"] == {
        "train": 76, "validation": 8, "test": 8
    }
    assert len(corpus.documents) == 92
    assert all(item.curriculum_stage in range(1, 9) for item in corpus.documents)
    assert all(item.source and item.license and item.permission_basis for item in corpus.documents)

    groups = {
        split: {item.source_group for item in corpus.split_documents(split)}
        for split in ("train", "validation", "test")
    }
    assert groups["train"].isdisjoint(groups["validation"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])


def test_curriculum_documents_contain_alphabet_and_later_language_skills(tmp_path: Path) -> None:
    out = tmp_path / "english"
    build_english_curriculum(out)
    corpus = load_text_manifest(out / "manifest.jsonl")
    train_text = "\n".join(item.text.lower() for item in corpus.split_documents("train"))
    assert "uppercase form a" in train_text and "uppercase form z" in train_text
    assert "cat, hat, and mat" in train_text
    assert "subject, verb, and object" in train_text
    assert "simple present" in train_text
    assert "questions:" in train_text
    assert "conversation" in train_text


def test_through_stage_filter_replays_all_earlier_stages(tmp_path: Path) -> None:
    out = tmp_path / "english"
    build_english_curriculum(out)
    corpus = load_text_manifest(out / "manifest.jsonl")

    stage_one = build_split_sequences(
        corpus, "train", context_length=128, through_stage=1
    )
    through_two = build_split_sequences(
        corpus, "train", context_length=128, through_stage=2
    )
    assert stage_one
    assert through_two
    assert {item.curriculum_stage for item in stage_one} == {1}
    assert {item.curriculum_stage for item in through_two} == {1, 2}
    assert len(through_two) > len(stage_one)

    validation = build_split_sequences(
        corpus, "validation", context_length=128, through_stage=2
    )
    test = build_split_sequences(
        corpus, "test", context_length=128, through_stage=2
    )
    assert validation and all(item.split == "validation" for item in validation)
    assert test and all(item.split == "test" for item in test)


def test_through_stage_requires_curriculum_metadata() -> None:
    corpus = load_text_manifest(ROOT / "datasets" / "text_sample" / "manifest.jsonl")
    with pytest.raises(ValueError, match="curriculum_stage metadata"):
        build_split_sequences(
            corpus, "train", context_length=128, through_stage=1
        )


def test_curriculum_stage_must_be_positive_integer(tmp_path: Path) -> None:
    data = tmp_path / "corpus"
    (data / "texts").mkdir(parents=True)
    (data / "texts" / "train.txt").write_text("training document", encoding="utf-8")
    (data / "texts" / "validation.txt").write_text("validation document", encoding="utf-8")
    rows = [
        {"document_id": "t", "text_file": "texts/train.txt", "split": "train",
         "source_group": "g1", "source": "local", "license": "MIT",
         "permission_basis": "authored", "curriculum_stage": True},
        {"document_id": "v", "text_file": "texts/validation.txt", "split": "validation",
         "source_group": "g2", "source": "local", "license": "MIT",
         "permission_basis": "authored", "curriculum_stage": 1},
    ]
    manifest = data / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(TextManifestError, match="curriculum_stage.*positive integer"):
        load_text_manifest(manifest)


def test_v06_keeps_v05_unified_transformer_architecture() -> None:
    model_v05 = TransformerConfig.from_json(V05_CONFIG)
    model_v06 = TransformerConfig.from_json(V06_CONFIG)
    assert asdict(model_v05) == asdict(model_v06)
    model = NCLMUnifiedTransformer(model_v06)
    assert model.config.model_lineage == "nclm_unified"
    assert model.parameter_count == 1_090_048


def test_v05_checkpoint_weights_can_warm_start_v06(tmp_path: Path) -> None:
    model_config = TransformerConfig.from_json(V05_CONFIG)
    model = NCLMUnifiedTransformer(model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    checkpoint = tmp_path / "v05.pt"
    save_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        progress={"global_step": 4, "epoch": 1, "batch_in_epoch": 0},
        model_config=asdict(model.config),
        tokenizer_config=_tokenizer_config(),
        dataset_fingerprint="b" * 64,
        training_signature={"seed": 7},
        scheduler_state={
            "name": "linear_warmup", "warmup_steps": 1,
            "last_step": 4, "last_learning_rate": 1e-4,
        },
        training_history=[],
        validation_history=[],
    )

    from nclm.cli import _load_neural_checkpoint_for_inference

    warmed_model, metadata = _load_neural_checkpoint_for_inference(
        str(checkpoint), str(V06_CONFIG)
    )
    assert metadata["model_lineage"] == "nclm_unified"
    assert metadata["global_step"] == 4
    assert warmed_model.parameter_count == model.parameter_count
    for expected, actual in zip(model.parameters(), warmed_model.parameters()):
        assert torch.equal(expected, actual)


def test_through_stage_cannot_exceed_curriculum(tmp_path: Path) -> None:
    out = tmp_path / "english"
    build_english_curriculum(out)
    corpus = load_text_manifest(out / "manifest.jsonl")
    with pytest.raises(ValueError, match="exceeds the maximum curriculum stage"):
        build_split_sequences(corpus, "train", context_length=128, through_stage=9)
