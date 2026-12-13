from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from nclm.checkpoints.manager import load_model_weights, save_checkpoint
from nclm.evaluation.neural_lm import evaluate_language_model
from nclm.neural.generation import generate_text
from nclm.neural.tokenizer import ByteTokenizer
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.training.loop import TrainingConfig, run_training
from nclm.training.text_data import build_split_sequences, load_text_manifest


ROOT = Path(__file__).resolve().parents[1]


def _model():
    torch.manual_seed(11)
    return NCLMUnifiedTransformer(TransformerConfig(dropout=0.0))


def _tokenizer_config():
    tok = ByteTokenizer()
    return {
        "name": tok.version,
        "vocab_size": tok.vocab_size,
        "pad_token_id": tok.pad_token_id,
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
    }


def _checkpoint(path: Path):
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        progress={"global_step": 0, "epoch": 0, "batch_in_epoch": 0},
        model_config=vars(model.config),
        tokenizer_config=_tokenizer_config(),
        dataset_fingerprint="a" * 64,
        training_signature={"seed": 1},
        scheduler_state={"name": "linear_warmup", "warmup_steps": 0,
                         "last_step": 0, "last_learning_rate": 1e-4},
        training_history=[],
        validation_history=[],
    )
    return model


def test_checkpoint_model_weights_load_without_optimizer(tmp_path):
    path = tmp_path / "model.pt"
    original = _checkpoint(path)
    restored = _model()
    result = load_model_weights(
        path, model=restored, expected_model_config=vars(restored.config),
        expected_tokenizer_config=_tokenizer_config(),
    )
    assert result["status"] == "loaded"
    for left, right in zip(original.parameters(), restored.parameters()):
        assert torch.equal(left, right)


def test_generation_greedy_is_deterministic_and_nonempty():
    model = _model()
    first = generate_text(model, "NCLM", max_new_tokens=5)
    second = generate_text(model, "NCLM", max_new_tokens=5)
    assert first == second
    assert first.startswith("NCLM")


def test_sampling_generation_is_reproducible_with_seed():
    model = _model()
    first = generate_text(model, "NCLM", max_new_tokens=5, temperature=0.8, top_k=20, seed=99)
    second = generate_text(model, "NCLM", max_new_tokens=5, temperature=0.8, top_k=20, seed=99)
    assert first == second


def test_generation_rejects_invalid_settings():
    with pytest.raises(ValueError):
        generate_text(_model(), "hello", max_new_tokens=0)
    with pytest.raises(ValueError):
        generate_text(_model(), "hello", temperature=-1)


def test_evaluation_only_accepts_validation_or_test():
    corpus = load_text_manifest(ROOT / "datasets/text_sample/manifest.jsonl")
    examples = build_split_sequences(corpus, "test", context_length=128)
    result = evaluate_language_model(_model(), examples)
    assert result["split"] == "test"
    assert result["target_tokens"] > 0
    assert result["average_cross_entropy_loss"] > 0
    assert result["perplexity"] >= 1.0


def test_evaluation_rejects_training_split():
    from nclm.training.text_data import SequenceExample
    example = SequenceExample((257, 65, 258), "x", "g", "train")
    with pytest.raises(ValueError):
        evaluate_language_model(_model(), [example])


def test_generation_uses_loaded_checkpoint_weights(tmp_path):
    path = tmp_path / "model.pt"
    original = _checkpoint(path)
    restored = _model()
    load_model_weights(
        path, model=restored, expected_model_config=vars(restored.config),
        expected_tokenizer_config=_tokenizer_config(),
    )
    assert all(torch.equal(a, b) for a, b in zip(original.parameters(), restored.parameters()))
