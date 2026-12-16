"""Tests for the NCLM v0.3 optimizer and training loop."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nclm.neural.tokenizer import ByteTokenizer, PAD_TOKEN_ID
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.training.loop import (
    TrainingConfig,
    iter_padded_batches,
    run_training,
    write_training_metrics,
)
from nclm.training.text_data import SequenceExample, build_split_sequences, load_text_manifest


ROOT = Path(__file__).parents[1]
SAMPLE_MANIFEST = ROOT / "datasets" / "text_sample" / "manifest.jsonl"


@pytest.fixture()
def small_model() -> NCLMUnifiedTransformer:
    return NCLMUnifiedTransformer(TransformerConfig(
        vocab_size=259,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        head_dimension=8,
        feed_forward_hidden_size=64,
        context_length=64,
        modality_embedding_count=4,
        dropout=0.0,
        pad_token_id=PAD_TOKEN_ID,
    ))


def _examples():
    tokenizer = ByteTokenizer()
    return (
        [
            SequenceExample(tuple(tokenizer.encode("NCLM learns text patterns.")), "train-a", "group-a", "train"),
            SequenceExample(tuple(tokenizer.encode("Shared parameters are updated.")), "train-b", "group-b", "train"),
            SequenceExample(tuple(tokenizer.encode("Training uses token prediction.")), "train-c", "group-c", "train"),
        ],
        [
            SequenceExample(tuple(tokenizer.encode("Validation checks generalization.")), "validation-a", "group-v", "validation"),
        ],
    )


def test_padded_batches_make_masks_and_respect_seed() -> None:
    train, _ = _examples()
    first = list(iter_padded_batches(
        train, batch_size=2, pad_token_id=PAD_TOKEN_ID, seed=19, shuffle=True
    ))
    second = list(iter_padded_batches(
        train, batch_size=2, pad_token_id=PAD_TOKEN_ID, seed=19, shuffle=True
    ))
    assert len(first) == len(second)
    for (ids_a, mask_a), (ids_b, mask_b) in zip(first, second):
        assert torch.equal(ids_a, ids_b)
        assert torch.equal(mask_a, mask_b)
        assert ids_a.shape == mask_a.shape
        assert mask_a.dtype == torch.bool


def test_training_updates_the_existing_unified_model_and_reports_metrics(
    small_model: NCLMUnifiedTransformer, tmp_path: Path
) -> None:
    train, validation = _examples()
    original = [parameter.detach().clone() for parameter in small_model.parameters()]
    log_path = tmp_path / "training.jsonl"
    config = TrainingConfig(
        learning_rate=0.002,
        weight_decay=0.0,
        batch_size_sequences=2,
        gradient_accumulation_steps=2,
        gradient_clip_norm=1.0,
        warmup_steps=1,
        max_steps=2,
        validation_interval_steps=1,
        seed=123,
    )

    result = run_training(
        small_model,
        train,
        validation,
        config,
        dataset_metadata={"manifest_sha256": "test-hash"},
        log_path=log_path,
    )

    assert result.status == "completed"
    assert result.optimizer_steps == 2
    assert result.parameter_count == small_model.parameter_count
    assert result.model_lineage == "nclm_unified"
    assert result.checkpoint_saved is False
    assert len(result.training_loss_history) == 2
    assert len(result.validation_history) == 2
    assert all(torch.isfinite(parameter).all() for parameter in small_model.parameters())
    assert any(
        not torch.equal(before, after.detach())
        for before, after in zip(original, small_model.parameters())
    )
    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert events[0]["event"] == "neural_training_started"
    assert any(event["event"] == "neural_training_step" for event in events)
    assert events[-1]["event"] == "neural_training_completed"

    report = write_training_metrics(result, tmp_path / "metrics" / "run.json")
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["checkpoint_saved"] is False
    assert payload["model_lineage"] == "nclm_unified"
    assert "parameter_count" in payload


def test_training_rejects_examples_from_wrong_split(small_model: NCLMUnifiedTransformer) -> None:
    train, validation = _examples()
    train.append(validation[0])
    with pytest.raises(ValueError, match="only from the train split"):
        run_training(small_model, train, validation, TrainingConfig(max_steps=1))


def test_training_requires_validation_examples(small_model: NCLMUnifiedTransformer) -> None:
    train, _ = _examples()
    with pytest.raises(ValueError, match="validation examples cannot be empty"):
        run_training(small_model, train, [], TrainingConfig(max_steps=1))


def test_training_config_accepts_cpu_auto_and_cuda_device_selectors() -> None:
    assert TrainingConfig(device="cpu").device == "cpu"
    assert TrainingConfig(device="auto").device == "auto"
    assert TrainingConfig(device="cuda").device == "cuda"
    assert TrainingConfig(device="cuda:0").device == "cuda:0"
    with pytest.raises(ValueError, match="device must be"):
        TrainingConfig(device="mps")


def test_default_config_matches_cpu_first_low_step_setup() -> None:
    from nclm.training.loop import TrainingConfig as Config

    config = Config.from_json(ROOT / "configs" / "nclm_v0_3.json")
    model_config = TransformerConfig.from_json(ROOT / "configs" / "nclm_v0_3.json")
    assert config.device == "cpu"
    assert config.batch_size_sequences == 2
    assert config.max_steps == 10
    assert model_config.architecture_version == "0.2.0"
    assert model_config.model_lineage == "nclm_unified"


def test_sample_text_manifest_builds_train_and_validation_sequences() -> None:
    corpus = load_text_manifest(SAMPLE_MANIFEST)
    config = TransformerConfig.from_json(ROOT / "configs" / "nclm_v0_3.json")
    train = build_split_sequences(corpus, "train", context_length=config.context_length)
    validation = build_split_sequences(corpus, "validation", context_length=config.context_length)
    assert train and validation
    assert all(item.split == "train" for item in train)
    assert all(item.split == "validation" for item in validation)
