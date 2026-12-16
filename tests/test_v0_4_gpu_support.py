"""Device-selection and optional CUDA coverage for the integrated LV0 trainer."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nclm.checkpoints.manager import inspect_checkpoint, load_model_weights
from nclm.neural.tokenizer import ByteTokenizer, PAD_TOKEN_ID
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.training.device import resolve_device
from nclm.training.loop import TrainingConfig, _training_signature, evaluate_loss, run_training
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
        dropout=0.0,
        pad_token_id=PAD_TOKEN_ID,
    ))


def _examples():
    tokenizer = ByteTokenizer()
    train = [
        SequenceExample(tuple(tokenizer.encode("Neural models learn token patterns.")), "train-1", "lv0", "train"),
        SequenceExample(tuple(tokenizer.encode("Checkpoints preserve model state.")), "train-2", "lv0", "train"),
    ]
    validation = [
        SequenceExample(tuple(tokenizer.encode("Validation checks next-token loss.")), "validation-1", "lv0", "validation"),
    ]
    return train, validation


def _config(steps: int, device: str = "cpu") -> TrainingConfig:
    return TrainingConfig(
        learning_rate=0.001,
        weight_decay=0.0,
        batch_size_sequences=1,
        gradient_accumulation_steps=1,
        gradient_clip_norm=1.0,
        warmup_steps=1,
        max_steps=steps,
        validation_interval_steps=1,
        seed=12345,
        device=device,
    )


def test_auto_device_prefers_cuda_when_available_else_cpu() -> None:
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert str(resolve_device("auto")) == expected


def test_explicit_cpu_selection() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


def test_invalid_device_is_rejected() -> None:
    with pytest.raises(ValueError, match="device must be"):
        resolve_device("mps")
    with pytest.raises(ValueError, match="device must be"):
        TrainingConfig(device="cuda:not-a-number")


def test_explicit_cuda_request_fails_clearly_when_unavailable(monkeypatch) -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available in this test environment")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        resolve_device("cuda")


def test_validation_runs_on_model_device() -> None:
    train, validation = _examples()
    del train
    model = _model().to(resolve_device("auto"))
    loss, count = evaluate_loss(
        model, validation, batch_size=1, pad_token_id=model.config.pad_token_id
    )
    assert count > 0
    assert loss >= 0.0


def test_device_does_not_block_training_signature_compatibility() -> None:
    assert _training_signature(_config(3, "cpu")) == _training_signature(_config(3, "cuda"))
    assert _training_signature(_config(3, "auto")) == _training_signature(_config(3, "cpu"))


def test_auto_training_records_the_resolved_device(tmp_path: Path) -> None:
    train, validation = _examples()
    result = run_training(_model(), train, validation, _config(1, "auto"))
    assert result.config["requested_device"] == "auto"
    assert result.config["device"] == str(resolve_device("auto"))


def test_v0_4_config_defaults_to_automatic_device_selection() -> None:
    root = Path(__file__).resolve().parents[1]
    config = TrainingConfig.from_json(root / "configs" / "nclm_v0_4.json")
    assert config.device == "auto"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA-enabled PyTorch runtime")
def test_cpu_checkpoint_can_resume_on_cuda_and_load_back_to_cpu(tmp_path: Path) -> None:
    train, validation = _examples()
    checkpoint = tmp_path / "cpu-to-cuda.pt"

    first = run_training(
        _model(), train, validation, _config(1, "cpu"),
        checkpoint_path=checkpoint, save_every_steps=1,
    )
    assert first.config["device"] == "cpu"

    resumed_model = _model()
    second = run_training(
        resumed_model, train, validation, _config(2, "cuda"),
        checkpoint_path=checkpoint, resume_from=checkpoint, save_every_steps=1,
    )
    assert second.resumed_from_step == 1
    assert second.optimizer_steps == 2
    assert second.config["device"].startswith("cuda")
    assert inspect_checkpoint(checkpoint)["global_step"] == 2

    cpu_model = _model()
    from dataclasses import asdict
    tokenizer = ByteTokenizer()
    tokenizer_config = {
        "name": tokenizer.version,
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    load_model_weights(
        checkpoint,
        model=cpu_model,
        expected_model_config=asdict(cpu_model.config),
        expected_tokenizer_config=tokenizer_config,
    )
    assert next(cpu_model.parameters()).device.type == "cpu"
