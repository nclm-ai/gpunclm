"""Integrity-checked, atomic checkpoints for the one unified NCLM model.

Checkpoint files contain tensors and primitive Python containers only. Loading
uses PyTorch's restricted ``weights_only=True`` unpickler; arbitrary pickle
execution is never enabled by this module.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import io
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Mapping

import torch


CHECKPOINT_FORMAT_VERSION = 1
_MAGIC = b"NCLM-CHECKPOINT-V1\n"


class CheckpointError(ValueError):
    """Raised when a checkpoint is corrupt, incompatible, or incomplete."""


def _plain_mapping(value: Any, label: str) -> dict[str, Any]:
    if is_dataclass(value):
        value = asdict(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping or dataclass")
    return dict(value)


def _serialize_payload(payload: dict[str, Any]) -> bytes:
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    serialized = buffer.getvalue()
    digest = hashlib.sha256(serialized).hexdigest().encode("ascii")
    return _MAGIC + digest + b"\n" + serialized


def _read_payload(path: str | Path) -> tuple[dict[str, Any], str]:
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"NCLM checkpoint not found: {source}")
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise CheckpointError(f"Could not read checkpoint: {source}") from exc

    if not raw.startswith(_MAGIC):
        raise CheckpointError("Not a supported NCLM checkpoint file")
    digest_start = len(_MAGIC)
    digest_end = raw.find(b"\n", digest_start)
    if digest_end < 0:
        raise CheckpointError("Checkpoint header is incomplete")
    expected_digest = raw[digest_start:digest_end].decode("ascii", errors="ignore")
    serialized = raw[digest_end + 1:]
    actual_digest = hashlib.sha256(serialized).hexdigest()
    if len(expected_digest) != 64 or actual_digest != expected_digest:
        raise CheckpointError("Checkpoint integrity check failed (SHA-256 mismatch)")

    try:
        payload = torch.load(
            io.BytesIO(serialized),
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise CheckpointError(f"Checkpoint payload could not be safely decoded: {exc}") from exc
    if not isinstance(payload, dict):
        raise CheckpointError("Checkpoint payload must be a dictionary")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointError(
            f"Unsupported checkpoint format version: {payload.get('format_version')}"
        )
    _validate_payload_schema(payload)
    return payload, actual_digest


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor = -1
    temporary_name: str | None = None
    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        with os.fdopen(file_descriptor, "wb") as stream:
            file_descriptor = -1
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
        # Best-effort directory fsync makes the rename durable on POSIX filesystems.
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        if file_descriptor >= 0:
            os.close(file_descriptor)
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _validate_progress(progress: Mapping[str, Any]) -> dict[str, int]:
    if not isinstance(progress, Mapping):
        raise CheckpointError("Checkpoint progress must be a mapping")
    result: dict[str, int] = {}
    for key in ("global_step", "epoch", "batch_in_epoch"):
        value = progress.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"checkpoint progress '{key}' must be a non-negative integer")
        result[key] = value
    return result


def _validate_payload_schema(payload: Mapping[str, Any]) -> None:
    """Reject incomplete or malformed payloads before inspection or restore."""
    required = {
        "format_version", "created_at", "model_lineage", "architecture_version",
        "parameter_count", "total_parameter_count", "model_config",
        "tokenizer_config", "dataset_fingerprint", "training_signature",
        "model_state", "optimizer_state", "progress", "scheduler_state",
        "training_history", "validation_history", "rng_state",
    }
    missing = sorted(required.difference(payload.keys()))
    if missing:
        raise CheckpointError(
            "Checkpoint schema is incomplete; missing fields: " + ", ".join(missing)
        )

    for field in ("created_at", "model_lineage", "architecture_version"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise CheckpointError(f"Checkpoint field '{field}' must be a non-empty string")

    for field in ("parameter_count", "total_parameter_count"):
        value = payload[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CheckpointError(f"Checkpoint field '{field}' must be a positive integer")

    for field in ("model_config", "tokenizer_config", "training_signature", "scheduler_state", "optimizer_state"):
        if not isinstance(payload[field], dict):
            raise CheckpointError(f"Checkpoint field '{field}' must be a dictionary")

    fingerprint = payload["dataset_fingerprint"]
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise CheckpointError("Checkpoint dataset fingerprint must be a SHA-256 digest")
    try:
        int(fingerprint, 16)
    except ValueError as exc:
        raise CheckpointError("Checkpoint dataset fingerprint is not hexadecimal") from exc

    model_state = payload["model_state"]
    if not isinstance(model_state, dict) or not model_state:
        raise CheckpointError("Checkpoint model_state must be a non-empty dictionary")
    if not all(isinstance(value, torch.Tensor) for value in model_state.values()):
        raise CheckpointError("Checkpoint model_state contains a non-tensor value")

    _validate_progress(payload["progress"])

    for field in ("training_history", "validation_history"):
        history = payload[field]
        if not isinstance(history, list) or not all(isinstance(row, dict) for row in history):
            raise CheckpointError(f"Checkpoint field '{field}' must be a list of dictionaries")

    rng_state = payload["rng_state"]
    if not isinstance(rng_state, dict):
        raise CheckpointError("Checkpoint rng_state must be a dictionary")
    if not isinstance(rng_state.get("python"), tuple):
        raise CheckpointError("Checkpoint Python RNG state is invalid")
    if not isinstance(rng_state.get("torch_cpu"), torch.Tensor):
        raise CheckpointError("Checkpoint PyTorch CPU RNG state is invalid")
    cuda_states = rng_state.get("torch_cuda", [])
    if not isinstance(cuda_states, list) or not all(
        isinstance(state, torch.Tensor) for state in cuda_states
    ):
        raise CheckpointError("Checkpoint PyTorch CUDA RNG state is invalid")


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    progress: Mapping[str, Any],
    model_config: Mapping[str, Any] | Any,
    tokenizer_config: Mapping[str, Any],
    dataset_fingerprint: str,
    training_signature: Mapping[str, Any],
    scheduler_state: Mapping[str, Any],
    training_history: list[dict[str, Any]],
    validation_history: list[dict[str, Any]],
    scaler_state: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save model, optimizer, progress, configuration, and RNG state.

    ``scaler_state`` is optional so format-v1 v0.4.0 checkpoints remain valid.
    """
    if not isinstance(dataset_fingerprint, str) or len(dataset_fingerprint) != 64:
        raise ValueError("dataset_fingerprint must be a SHA-256 hex digest")
    progress_data = _validate_progress(progress)
    model_config_data = _plain_mapping(model_config, "model_config")
    tokenizer_config_data = _plain_mapping(tokenizer_config, "tokenizer_config")
    training_signature_data = _plain_mapping(training_signature, "training_signature")
    scheduler_state_data = _plain_mapping(scheduler_state, "scheduler_state")

    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    cuda_rng_states = (
        [state.cpu().clone() for state in torch.cuda.get_rng_state_all()]
        if model_device.type == "cuda" and torch.cuda.is_available()
        else []
    )

    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_lineage": model_config_data.get("model_lineage"),
        "architecture_version": model_config_data.get("architecture_version"),
        "parameter_count": int(getattr(
            model, "parameter_count",
            sum(parameter.numel() for parameter in model.parameters()),
        )),
        "total_parameter_count": int(getattr(
            model, "total_parameter_count",
            sum(parameter.numel() for parameter in model.parameters()),
        )),
        "model_config": model_config_data,
        "tokenizer_config": tokenizer_config_data,
        "dataset_fingerprint": dataset_fingerprint,
        "training_signature": training_signature_data,
        "model_state": {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        },
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": dict(scaler_state) if scaler_state is not None else None,
        "progress": progress_data,
        "scheduler_state": scheduler_state_data,
        "training_history": list(training_history),
        "validation_history": list(validation_history),
        "rng_state": {
            "python": random.getstate(),
            "torch_cpu": torch.get_rng_state().cpu().clone(),
            "torch_cuda": cuda_rng_states,
        },
    }
    destination = Path(path).expanduser()
    _atomic_write(destination, _serialize_payload(payload))
    return destination


def _require_match(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise CheckpointError(f"Checkpoint {label} does not match the current run")


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    expected_model_config: Mapping[str, Any] | Any,
    expected_tokenizer_config: Mapping[str, Any],
    expected_dataset_fingerprint: str,
    expected_training_signature: Mapping[str, Any],
    restore_rng: bool = True,
    allow_device_migration: bool = False,
) -> dict[str, Any]:
    """Validate compatibility, then restore model, optimizer, and optional RNG."""
    payload, _ = _read_payload(path)
    actual_training_signature = _plain_mapping(
        payload.get("training_signature", {}), "checkpoint training_signature"
    )
    expected_training_signature_data = _plain_mapping(
        expected_training_signature, "expected_training_signature"
    )
    if allow_device_migration:
        # Device is an execution location rather than an optimizer/data
        # hyperparameter, so ignore it only for callers that explicitly opt
        # into cross-device resume (including older checkpoints that stored it).
        actual_training_signature.pop("device", None)
        expected_training_signature_data.pop("device", None)
    checks = (
        (payload.get("model_config"), _plain_mapping(expected_model_config, "expected_model_config"), "architecture configuration"),
        (payload.get("tokenizer_config"), _plain_mapping(expected_tokenizer_config, "expected_tokenizer_config"), "tokenizer configuration"),
        (payload.get("dataset_fingerprint"), expected_dataset_fingerprint, "dataset fingerprint"),
        (actual_training_signature, expected_training_signature_data, "training configuration"),
    )
    for actual, expected, label in checks:
        _require_match(actual, expected, label)

    progress = _validate_progress(payload.get("progress", {}))
    model_state = payload.get("model_state")
    optimizer_state = payload.get("optimizer_state")
    if not isinstance(model_state, dict) or not isinstance(optimizer_state, dict):
        raise CheckpointError("Checkpoint is missing model or optimizer state")
    scaler_state = payload.get("scaler_state")
    if scaler_state is not None and not isinstance(scaler_state, dict):
        raise CheckpointError("Checkpoint AMP scaler state is invalid")

    rng_state = payload.get("rng_state")
    if not isinstance(rng_state, dict):
        raise CheckpointError("Checkpoint is missing random-number generator state")
    if restore_rng and (
        not isinstance(rng_state.get("python"), tuple)
        or not isinstance(rng_state.get("torch_cpu"), torch.Tensor)
    ):
        raise CheckpointError("Checkpoint random-number generator state is invalid")

    try:
        model.load_state_dict(model_state, strict=True)
        optimizer.load_state_dict(optimizer_state)
    except Exception as exc:
        raise CheckpointError(f"Checkpoint state is incompatible with this model: {exc}") from exc

    if restore_rng:
        try:
            random.setstate(rng_state["python"])
            torch.set_rng_state(rng_state["torch_cpu"].cpu())
            cuda_states = rng_state.get("torch_cuda", [])
            try:
                model_device = next(model.parameters()).device
            except StopIteration:
                model_device = torch.device("cpu")
            if (
                model_device.type == "cuda"
                and torch.cuda.is_available()
                and isinstance(cuda_states, list)
                and cuda_states
            ):
                if len(cuda_states) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
                else:
                    # Runtime GPU count may change between Colab sessions. Restore
                    # the first saved stream on the current default CUDA device.
                    torch.cuda.set_rng_state(cuda_states[0].cpu(), device=torch.cuda.current_device())
        except Exception as exc:
            raise CheckpointError(f"Could not restore random-number generator state: {exc}") from exc

    return {
        "progress": progress,
        "scheduler_state": payload.get("scheduler_state", {}),
        "scaler_state": scaler_state,
        "training_history": payload.get("training_history", []),
        "validation_history": payload.get("validation_history", []),
        "created_at": payload.get("created_at"),
        "model_lineage": payload.get("model_lineage"),
        "architecture_version": payload.get("architecture_version"),
        "parameter_count": payload.get("parameter_count"),
    }



def load_model_weights(
    path: str | Path,
    *,
    model: torch.nn.Module,
    expected_model_config: Mapping[str, Any] | Any,
    expected_tokenizer_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Integrity-check and load model weights for inference without an optimizer."""
    payload, digest = _read_payload(path)
    _require_match(
        payload.get("model_config"),
        _plain_mapping(expected_model_config, "expected_model_config"),
        "architecture configuration",
    )
    _require_match(
        payload.get("tokenizer_config"),
        _plain_mapping(expected_tokenizer_config, "expected_tokenizer_config"),
        "tokenizer configuration",
    )
    if payload.get("model_lineage") != "nclm_unified":
        raise CheckpointError("Checkpoint does not belong to the nclm_unified lineage")
    state = payload.get("model_state")
    if not isinstance(state, dict):
        raise CheckpointError("Checkpoint is missing model parameters")
    try:
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise CheckpointError(f"Checkpoint model parameters are incompatible: {exc}") from exc
    progress = _validate_progress(payload.get("progress", {}))
    return {
        "status": "loaded",
        "model_lineage": payload.get("model_lineage"),
        "architecture_version": payload.get("architecture_version"),
        "parameter_count": payload.get("parameter_count"),
        "global_step": progress["global_step"],
        "integrity_sha256": digest,
    }


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read safe checkpoint metadata and verify integrity without loading a model."""
    payload, digest = _read_payload(path)
    progress = _validate_progress(payload.get("progress", {}))
    return {
        "status": "valid",
        "format_version": payload["format_version"],
        "created_at": payload.get("created_at"),
        "model_lineage": payload.get("model_lineage"),
        "architecture_version": payload.get("architecture_version"),
        "parameter_count": payload.get("parameter_count"),
        "global_step": progress["global_step"],
        "epoch": progress["epoch"],
        "batch_in_epoch": progress["batch_in_epoch"],
        "dataset_fingerprint": payload.get("dataset_fingerprint"),
        "integrity_sha256": digest,
        "path": str(Path(path).expanduser().resolve()),
    }


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "CheckpointError",
    "inspect_checkpoint",
    "load_checkpoint",
    "load_model_weights",
    "save_checkpoint",
]
