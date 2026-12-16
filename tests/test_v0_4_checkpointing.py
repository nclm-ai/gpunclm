"""NCLM v0.4 checkpoint integrity, compatibility, and resume tests."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

import nclm.checkpoints.manager as checkpoint_manager
from nclm.checkpoints.manager import CheckpointError, inspect_checkpoint, load_checkpoint
from nclm.neural.tokenizer import ByteTokenizer, PAD_TOKEN_ID
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.training.loop import TrainingConfig, run_training, seed_training
from nclm.training.text_data import SequenceExample


def _model() -> NCLMUnifiedTransformer:
    return NCLMUnifiedTransformer(TransformerConfig(
        vocab_size=259,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        head_dimension=8,
        feed_forward_hidden_size=64,
        context_length=64,
        modality_embedding_count=4,
        dropout=0.15,
        pad_token_id=PAD_TOKEN_ID,
    ))


def _examples():
    tokenizer = ByteTokenizer()
    train = [
        SequenceExample(tuple(tokenizer.encode("NCLM learns persistent parameters.")), "train-a", "group-a", "train"),
        SequenceExample(tuple(tokenizer.encode("The same model can resume learning.")), "train-b", "group-b", "train"),
        SequenceExample(tuple(tokenizer.encode("Checkpoints preserve optimizer progress.")), "train-c", "group-c", "train"),
    ]
    validation = [
        SequenceExample(tuple(tokenizer.encode("Validation checks resumed training.")), "validation-a", "group-v", "validation"),
    ]
    return train, validation


def _config(max_steps: int) -> TrainingConfig:
    return TrainingConfig(
        learning_rate=0.002,
        weight_decay=0.0,
        batch_size_sequences=1,
        gradient_accumulation_steps=1,
        gradient_clip_norm=1.0,
        warmup_steps=2,
        max_steps=max_steps,
        validation_interval_steps=1,
        seed=54321,
    )


def _load_state(model, state):
    model.load_state_dict(state)


def test_checkpoint_round_trip_and_metadata(tmp_path: Path) -> None:
    train, validation = _examples()
    model = _model()
    checkpoint = tmp_path / "checkpoints" / "latest.pt"
    result = run_training(
        model,
        train,
        validation,
        _config(2),
        dataset_metadata={"manifest_sha256": "a" * 64},
        checkpoint_path=checkpoint,
        save_every_steps=1,
    )

    assert result.checkpoint_saved is True
    assert result.optimizer_steps == 2
    assert checkpoint.is_file()
    info = inspect_checkpoint(checkpoint)
    assert info["status"] == "valid"
    assert info["global_step"] == 2
    assert info["model_lineage"] == "nclm_unified"
    assert info["parameter_count"] == model.parameter_count
    assert len(info["integrity_sha256"]) == 64


def test_resume_matches_uninterrupted_training(tmp_path: Path) -> None:
    train, validation = _examples()
    seed_training(987)
    initial_model = _model()
    initial_state = deepcopy(initial_model.state_dict())

    # Reference: one uninterrupted two-step run.
    uninterrupted = _model()
    _load_state(uninterrupted, initial_state)
    uninterrupted_result = run_training(
        uninterrupted, train, validation, _config(2),
        dataset_metadata={"manifest_sha256": "b" * 64},
    )

    # Interrupted: save after step 1, then reload and continue to total step 2.
    interrupted = _model()
    _load_state(interrupted, initial_state)
    checkpoint = tmp_path / "resume.pt"
    first = run_training(
        interrupted, train, validation, _config(1),
        dataset_metadata={"manifest_sha256": "b" * 64},
        checkpoint_path=checkpoint,
        save_every_steps=1,
    )
    assert first.optimizer_steps == 1

    resumed = _model()
    _load_state(resumed, initial_state)
    second = run_training(
        resumed, train, validation, _config(2),
        dataset_metadata={"manifest_sha256": "b" * 64},
        checkpoint_path=checkpoint,
        resume_from=checkpoint,
        save_every_steps=1,
    )
    assert second.resumed_from_step == 1
    assert second.optimizer_steps == 2
    assert second.training_loss_history == uninterrupted_result.training_loss_history
    assert second.validation_history == uninterrupted_result.validation_history
    for expected, actual in zip(uninterrupted.parameters(), resumed.parameters()):
        assert torch.equal(expected, actual)


def test_resume_rejects_changed_dataset_before_mutating_model(tmp_path: Path) -> None:
    train, validation = _examples()
    model = _model()
    checkpoint = tmp_path / "resume.pt"
    run_training(
        model, train, validation, _config(1),
        dataset_metadata={"manifest_sha256": "c" * 64},
        checkpoint_path=checkpoint,
        save_every_steps=1,
    )

    changed_train = list(train)
    changed_train[0] = SequenceExample(
        tuple(ByteTokenizer().encode("Different training content.")),
        "train-a", "group-a", "train",
    )
    target = _model()
    before = [parameter.detach().clone() for parameter in target.parameters()]
    with pytest.raises(CheckpointError, match="dataset fingerprint"):
        run_training(
            target, changed_train, validation, _config(2),
            dataset_metadata={"manifest_sha256": "c" * 64},
            checkpoint_path=checkpoint,
            resume_from=checkpoint,
        )
    for old, current in zip(before, target.parameters()):
        assert torch.equal(old, current)


def test_resume_rejects_changed_optimizer_settings(tmp_path: Path) -> None:
    train, validation = _examples()
    model = _model()
    checkpoint = tmp_path / "resume.pt"
    run_training(
        model, train, validation, _config(1),
        checkpoint_path=checkpoint,
        save_every_steps=1,
    )
    incompatible = TrainingConfig(
        learning_rate=0.003, weight_decay=0.0,
        batch_size_sequences=1, gradient_accumulation_steps=1,
        gradient_clip_norm=1.0, warmup_steps=2, max_steps=2,
        validation_interval_steps=1, seed=54321,
    )
    with pytest.raises(CheckpointError, match="training configuration"):
        run_training(
            _model(), train, validation, incompatible,
            checkpoint_path=checkpoint, resume_from=checkpoint,
        )


def test_resume_rejects_target_not_greater_than_saved_step(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "resume.pt"
    run_training(
        _model(), train, validation, _config(2),
        checkpoint_path=checkpoint, save_every_steps=1,
    )
    with pytest.raises(ValueError, match="must be greater than the checkpoint step"):
        run_training(
            _model(), train, validation, _config(2),
            checkpoint_path=checkpoint, resume_from=checkpoint,
        )


def test_corrupted_checkpoint_is_rejected(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "corrupt.pt"
    run_training(
        _model(), train, validation, _config(1),
        checkpoint_path=checkpoint, save_every_steps=1,
    )
    data = bytearray(checkpoint.read_bytes())
    data[-8] ^= 0x55
    checkpoint.write_bytes(data)
    with pytest.raises(CheckpointError, match="integrity check failed"):
        inspect_checkpoint(checkpoint)


def test_resume_rejects_architecture_mismatch(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "resume.pt"
    run_training(
        _model(), train, validation, _config(1),
        checkpoint_path=checkpoint, save_every_steps=1,
    )
    changed = NCLMUnifiedTransformer(TransformerConfig(
        vocab_size=259, hidden_size=32, num_layers=2,
        num_attention_heads=4, head_dimension=8,
        feed_forward_hidden_size=64, context_length=64,
        modality_embedding_count=4, dropout=0.15,
        pad_token_id=PAD_TOKEN_ID,
    ))
    with pytest.raises(CheckpointError, match="architecture configuration"):
        run_training(
            changed, train, validation, _config(2),
            checkpoint_path=checkpoint, resume_from=checkpoint,
        )


def test_new_run_does_not_silently_overwrite_existing_checkpoint(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "existing.pt"
    run_training(
        _model(), train, validation, _config(1),
        checkpoint_path=checkpoint, save_every_steps=1,
    )
    with pytest.raises(FileExistsError, match="checkpoint output already exists"):
        run_training(
            _model(), train, validation, _config(1),
            checkpoint_path=checkpoint, save_every_steps=1,
        )


def test_explicit_overwrite_is_supported(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "replace.pt"
    run_training(
        _model(), train, validation, _config(1),
        checkpoint_path=checkpoint, save_every_steps=1,
    )
    result = run_training(
        _model(), train, validation, _config(1),
        checkpoint_path=checkpoint, save_every_steps=1,
        overwrite_checkpoint=True,
    )
    assert result.checkpoint_saved is True
    assert inspect_checkpoint(checkpoint)["global_step"] == 1


def test_cli_resume_works_across_fresh_processes(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    checkpoint = tmp_path / "fresh-process.pt"
    first_metrics = tmp_path / "first_metrics.json"
    second_metrics = tmp_path / "second_metrics.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")

    first = subprocess.run(
        [
            sys.executable, "-m", "nclm.cli", "train-neural",
            "--config", "configs/nclm_v0_3.json",
            "--manifest", "datasets/text_sample/manifest.jsonl",
            "--max-steps", "1",
            "--checkpoint", str(checkpoint),
            "--metrics", str(first_metrics),
            "--logs", str(tmp_path / "first.jsonl"),
        ],
        cwd=root, env=env, check=True, capture_output=True, text=True,
    )
    first_result = json.loads(first.stdout)
    assert first_result["optimizer_steps_total"] == 1
    assert first_result["checkpoint_saved"] is True

    second = subprocess.run(
        [
            sys.executable, "-m", "nclm.cli", "train-neural",
            "--config", "configs/nclm_v0_3.json",
            "--manifest", "datasets/text_sample/manifest.jsonl",
            "--max-steps", "2",
            "--resume", str(checkpoint),
            "--checkpoint", str(checkpoint),
            "--metrics", str(second_metrics),
            "--logs", str(tmp_path / "second.jsonl"),
        ],
        cwd=root, env=env, check=True, capture_output=True, text=True,
    )
    second_result = json.loads(second.stdout)
    assert second_result["resumed_from_step"] == 1
    assert second_result["optimizer_steps_total"] == 2
    assert second_result["checkpoint_saved"] is True
    assert checkpoint.is_file()


def _create_checkpoint(path: Path) -> tuple[list, list]:
    train, validation = _examples()
    run_training(
        _model(), train, validation, _config(1),
        dataset_metadata={"manifest_sha256": "d" * 64},
        checkpoint_path=path,
        save_every_steps=1,
    )
    return train, validation


def test_missing_checkpoint_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        inspect_checkpoint(tmp_path / "missing.pt")


def test_truncated_checkpoint_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "truncated.pt"
    _create_checkpoint(checkpoint)
    checkpoint.write_bytes(checkpoint.read_bytes()[:24])
    with pytest.raises(CheckpointError):
        inspect_checkpoint(checkpoint)


def test_schema_incompatible_checkpoint_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "schema-invalid.pt"
    _create_checkpoint(checkpoint)
    payload, _ = checkpoint_manager._read_payload(checkpoint)
    payload.pop("optimizer_state")
    checkpoint.write_bytes(checkpoint_manager._serialize_payload(payload))
    with pytest.raises(CheckpointError, match="schema is incomplete"):
        inspect_checkpoint(checkpoint)


def test_tokenizer_mismatch_is_rejected_before_restore(tmp_path: Path) -> None:
    checkpoint = tmp_path / "tokenizer-mismatch.pt"
    train, validation = _create_checkpoint(checkpoint)
    payload, _ = checkpoint_manager._read_payload(checkpoint)
    target = _model()
    optimizer = torch.optim.AdamW(target.parameters(), lr=0.002)
    wrong_tokenizer = dict(payload["tokenizer_config"])
    wrong_tokenizer["name"] = "different-tokenizer"
    with pytest.raises(CheckpointError, match="tokenizer configuration"):
        load_checkpoint(
            checkpoint,
            model=target,
            optimizer=optimizer,
            expected_model_config=target.config.__dict__,
            expected_tokenizer_config=wrong_tokenizer,
            expected_dataset_fingerprint=payload["dataset_fingerprint"],
            expected_training_signature=payload["training_signature"],
        )


def test_atomic_write_failure_preserves_previous_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "atomic.pt"
    train, validation = _create_checkpoint(checkpoint)
    previous_bytes = checkpoint.read_bytes()

    def fail_replace(_source, _destination):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(checkpoint_manager.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        run_training(
            _model(), train, validation, _config(1),
            dataset_metadata={"manifest_sha256": "d" * 64},
            checkpoint_path=checkpoint,
            save_every_steps=1,
            overwrite_checkpoint=True,
        )

    assert checkpoint.read_bytes() == previous_bytes
    assert inspect_checkpoint(checkpoint)["status"] == "valid"
    assert not list(tmp_path.glob(".atomic.pt.*.tmp"))
