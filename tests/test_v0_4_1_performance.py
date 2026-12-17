"""Coverage for the v0.4.1 performance and dashboard additions."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nclm.checkpoints.manager import _read_payload, _serialize_payload, inspect_checkpoint
from nclm.neural.tokenizer import ByteTokenizer, PAD_TOKEN_ID
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.observability.training_dashboard import format_dashboard, query_gpu_telemetry
from nclm.training.loop import TrainingConfig, run_training
from nclm.training.text_data import SequenceExample

ROOT = Path(__file__).resolve().parents[1]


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
        dropout=0.0,
        pad_token_id=PAD_TOKEN_ID,
    ))


def _examples():
    tokenizer = ByteTokenizer()
    train = [
        SequenceExample(tuple(tokenizer.encode("A small batch tests the NCLM training loop.")), "tr-1", "g1", "train"),
        SequenceExample(tuple(tokenizer.encode("Gradient accumulation sums token-weighted losses.")), "tr-2", "g2", "train"),
        SequenceExample(tuple(tokenizer.encode("Partial accumulation groups must still update.")), "tr-3", "g3", "train"),
    ]
    validation = [
        SequenceExample(tuple(tokenizer.encode("Validation keeps model state unchanged.")), "va-1", "gv", "validation"),
    ]
    return train, validation


def _config(**kwargs) -> TrainingConfig:
    base = TrainingConfig(
        learning_rate=0.001,
        weight_decay=0.0,
        batch_size_sequences=2,
        gradient_accumulation_steps=2,
        gradient_clip_norm=1.0,
        warmup_steps=1,
        max_steps=2,
        validation_interval_steps=1,
        seed=4567,
        device="cpu",
        precision="fp32",
        dashboard_interval_steps=1,
        monitor_gpu=False,
    )
    return replace(base, **kwargs)


def test_v0_4_1_config_loads_amp_and_transfer_settings() -> None:
    config = TrainingConfig.from_json(ROOT / "configs" / "nclm_v0_4_1.json")
    assert config.precision == "fp32"
    assert config.pin_memory is True
    assert config.non_blocking_transfer is True
    assert config.dashboard_interval_steps == 10
    assert config.monitor_gpu is True


def test_invalid_precision_is_rejected() -> None:
    with pytest.raises(ValueError, match="precision"):
        TrainingConfig(precision="bf16")


def test_fp16_cpu_training_fails_with_actionable_error() -> None:
    train, validation = _examples()
    with pytest.raises(ValueError, match="FP16 mixed precision requires CUDA"):
        run_training(_model(), train, validation, _config(precision="fp16"))


def test_batch_size_and_partial_accumulation_work_on_cpu(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "batch-accumulation.pt"
    result = run_training(
        _model(), train, validation,
        _config(batch_size_sequences=2, gradient_accumulation_steps=2, max_steps=1),
        checkpoint_path=checkpoint,
        save_every_steps=5,
    )
    assert result.optimizer_steps == 1
    assert result.training_loss_history[0]["target_tokens"] > 0
    assert result.performance["sequences_processed_this_run"] == len(train)
    assert result.performance["last_checkpoint_step"] == 1
    assert inspect_checkpoint(checkpoint)["global_step"] == 1


def test_training_metrics_include_real_rate_and_duration_fields(tmp_path: Path) -> None:
    train, validation = _examples()
    log_path = tmp_path / "training.jsonl"
    result = run_training(
        _model(), train, validation, _config(max_steps=2),
        log_path=log_path,
        save_every_steps=10,
    )
    assert result.performance["steps_per_second"] > 0
    assert result.performance["tokens_per_second"] > 0
    assert result.performance["average_optimizer_step_seconds"] > 0
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    step_events = [event for event in events if event["event"] == "neural_training_step"]
    assert len(step_events) == 2
    assert all(event["optimizer_step_seconds"] > 0 for event in step_events)
    assert any(event["event"] == "neural_training_dashboard" for event in events)
    assert any(event["event"] == "neural_training_completed" for event in events)


def test_dashboard_renders_unavailable_telemetry_without_fabricating_values() -> None:
    telemetry = query_gpu_telemetry(torch.device("cpu"))
    unavailable_cuda_telemetry = query_gpu_telemetry(torch.device("cuda"))
    assert unavailable_cuda_telemetry["gpu_utilization_percent"] is None
    assert telemetry["gpu_name"] is None
    assert telemetry["gpu_utilization_percent"] is None
    text = format_dashboard({
        "current_step": 3,
        "target_steps": 10,
        "progress_percent": 30.0,
        "training_loss": 1.23,
        "validation_loss": None,
        "learning_rate": 1e-4,
        "last_checkpoint_step": 2,
        "elapsed_human": "00:12",
        "eta_human": "00:28",
        "steps_per_second": 0.25,
        "tokens_per_second": None,
        "sequences_per_second": None,
        "average_step_seconds": 4.0,
        "training_errors": "none",
        **telemetry,
    })
    assert "step 3 / 10" in text
    assert "checkpoint step 2" in text
    assert "utilization: unavailable" in text
    assert "Training errors: none" in text


def test_v0_4_checkpoint_without_optional_scaler_field_remains_readable(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "legacy-format-v1.pt"
    run_training(_model(), train, validation, _config(max_steps=1), checkpoint_path=checkpoint, save_every_steps=1)
    payload, _digest = _read_payload(checkpoint)
    payload.pop("scaler_state", None)
    checkpoint.write_bytes(_serialize_payload(payload))
    metadata = inspect_checkpoint(checkpoint)
    assert metadata["status"] == "valid"
    assert metadata["global_step"] == 1

    # The legacy signature intentionally omits precision, exactly as the
    # v0.4.0 implementation did. Resume remains possible with the same settings.
    second = run_training(
        _model(), train, validation, _config(max_steps=2),
        checkpoint_path=checkpoint, resume_from=checkpoint, save_every_steps=1,
    )
    assert second.resumed_from_step == 1
    assert second.optimizer_steps == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for FP16 autocast and GradScaler")
def test_fp16_cuda_training_and_scaler_checkpoint_resume(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "amp-checkpoint.pt"
    first = run_training(
        _model(), train, validation,
        _config(device="cuda", precision="fp16", max_steps=1),
        checkpoint_path=checkpoint,
        save_every_steps=1,
    )
    assert first.optimizer_steps == 1
    payload, _digest = _read_payload(checkpoint)
    assert isinstance(payload.get("scaler_state"), dict)
    second = run_training(
        _model(), train, validation,
        _config(device="cuda", precision="fp16", max_steps=2),
        checkpoint_path=checkpoint,
        resume_from=checkpoint,
        save_every_steps=1,
    )
    assert second.optimizer_steps == 2
    assert all(torch.isfinite(torch.tensor(row["train_loss"])) for row in second.training_loss_history)
