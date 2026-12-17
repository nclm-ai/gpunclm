"""CPU/CUDA text-training orchestration for the NCLM unified Transformer."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import hashlib
import math
from pathlib import Path
import random
import time
from contextlib import nullcontext
from typing import Any, Iterator, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from nclm.neural.transformer import NCLMUnifiedTransformer
from nclm.observability.event_logger import EventLogger
from nclm.training.text_data import SequenceExample
from nclm.training.device import resolve_device


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    batch_size_sequences: int = 2
    gradient_accumulation_steps: int = 2
    gradient_clip_norm: float = 1.0
    warmup_steps: int = 1
    max_steps: int = 10
    validation_interval_steps: int = 5
    seed: int = 20261210
    device: str = "cpu"
    precision: str = "fp32"
    pin_memory: bool = True
    non_blocking_transfer: bool = True
    dashboard_interval_steps: int = 10
    monitor_gpu: bool = True

    def __post_init__(self) -> None:
        for field_name in (
            "batch_size_sequences",
            "gradient_accumulation_steps",
            "max_steps",
            "validation_interval_steps",
            "dashboard_interval_steps",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int):
            raise ValueError("warmup_steps must be an integer")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        for field_name in ("learning_rate", "weight_decay", "gradient_clip_norm"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{field_name} must be a finite number")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("device must be 'auto', 'cpu', 'cuda', or 'cuda:N'")
        if not isinstance(self.precision, str) or self.precision.strip().lower() not in {"fp32", "float32", "fp16"}:
            raise ValueError("precision must be 'fp32'/'float32' or 'fp16'")
        normalized_precision = self.precision.strip().lower()
        object.__setattr__(self, "precision", "fp32" if normalized_precision == "float32" else normalized_precision)
        for field_name in ("pin_memory", "non_blocking_transfer", "monitor_gpu"):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"{field_name} must be a boolean")
        normalized_device = self.device.strip().lower()
        if normalized_device not in {"auto", "cpu", "cuda"} and not (
            normalized_device.startswith("cuda:")
            and normalized_device[5:].isdigit()
        ):
            raise ValueError("device must be 'auto', 'cpu', 'cuda', or 'cuda:N'")

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainingConfig":
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"NCLM training configuration not found: {source}")
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
            training = payload["training"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid NCLM training configuration: {source}") from exc
        runtime = payload.get("runtime", {})
        if not isinstance(runtime, dict):
            raise ValueError(f"Invalid NCLM runtime settings in {source}: runtime must be an object")
        def runtime_bool(name: str, default: bool) -> bool:
            value = runtime.get(name, default)
            if not isinstance(value, bool):
                raise ValueError(f"runtime.{name} must be a JSON boolean")
            return value
        try:
            return cls(
                learning_rate=float(training.get("learning_rate", 1e-4)),
                weight_decay=float(training.get("weight_decay", 0.01)),
                batch_size_sequences=int(training.get("batch_size_sequences", 2)),
                gradient_accumulation_steps=int(
                    training.get("gradient_accumulation_steps", 2)
                ),
                gradient_clip_norm=float(training.get("gradient_clip_norm", 1.0)),
                warmup_steps=int(training.get("warmup_steps", 1)),
                max_steps=int(training.get("max_steps", 10)),
                validation_interval_steps=int(
                    training.get("validation_interval_steps", 5)
                ),
                seed=int(training.get("seed", 20261210)),
                device=str(runtime.get("device", "cpu")),
                precision=str(runtime.get("precision", "fp32")),
                pin_memory=runtime_bool("pin_memory", True),
                non_blocking_transfer=runtime_bool("non_blocking_transfer", True),
                dashboard_interval_steps=int(runtime.get("dashboard_interval_steps", 10)),
                monitor_gpu=runtime_bool("monitor_gpu", True),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid NCLM training settings in {source}: {exc}") from exc


@dataclass(frozen=True)
class TrainingResult:
    status: str
    started_at: str
    completed_at: str
    duration_seconds: float
    optimizer_steps: int
    train_sequence_windows: int
    validation_sequence_windows: int
    parameter_count: int
    model_lineage: str
    architecture_version: str
    training_loss_history: tuple[dict[str, float | int], ...]
    validation_history: tuple[dict[str, float | int], ...]
    config: dict[str, Any]
    dataset: dict[str, Any]
    checkpoint_saved: bool = False
    resumed_from_step: int = 0
    checkpoint_path: str | None = None
    final_epoch: int = 0
    performance: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def seed_training(seed: int) -> None:
    """Seed Python, CPU PyTorch and all available CUDA random generators."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_padded_batch(
    examples: Sequence[SequenceExample], pad_token_id: int
) -> tuple[Tensor, Tensor]:
    if not examples:
        raise ValueError("cannot create a batch from no sequences")
    maximum_length = max(len(item.token_ids) for item in examples)
    if maximum_length < 2:
        raise ValueError("each sequence must contain at least two tokens")
    input_ids = torch.full(
        (len(examples), maximum_length),
        fill_value=pad_token_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros((len(examples), maximum_length), dtype=torch.bool)
    for row, example in enumerate(examples):
        length = len(example.token_ids)
        input_ids[row, :length] = torch.tensor(example.token_ids, dtype=torch.long)
        attention_mask[row, :length] = True
    return input_ids, attention_mask


def iter_padded_batches(
    examples: Sequence[SequenceExample],
    *,
    batch_size: int,
    pad_token_id: int,
    seed: int,
    shuffle: bool,
) -> Iterator[tuple[Tensor, Tensor]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    indices = list(range(len(examples)))
    if shuffle:
        random.Random(seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        selected = [examples[index] for index in indices[start:start + batch_size]]
        yield _make_padded_batch(selected, pad_token_id)


def _valid_target_count(attention_mask: Tensor) -> int:
    """Count non-padding targets before moving a CPU batch to CUDA.

    The trainer calls this while masks are still on the CPU. That avoids an
    otherwise unnecessary device synchronization for every micro-batch.
    """
    return int(attention_mask[:, 1:].sum().item())


def _causal_lm_loss(logits: Tensor, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
    """Compute shifted cross-entropy without a GPU-side ``any().item()`` check.

    Callers establish that each batch contains at least one target from its CPU
    attention mask before launching the model. PyTorch's cross-entropy kernel
    accumulates the loss in FP32 under autocast, keeping FP16 loss numerically
    stable while preserving the existing objective.
    """
    targets = input_ids[:, 1:].contiguous()
    valid_targets = attention_mask[:, 1:].to(dtype=torch.bool)
    targets = targets.masked_fill(~valid_targets, -100)
    shifted_logits = logits[:, :-1, :].contiguous()
    return F.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]),
        targets.view(-1),
        ignore_index=-100,
    )


def _autocast_context(device: torch.device, precision: str):
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _make_grad_scaler(enabled: bool):
    """Construct a GradScaler across supported PyTorch AMP API versions."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            try:
                return torch.amp.GradScaler(device="cuda", enabled=enabled)
            except TypeError:
                pass
    return torch.cuda.amp.GradScaler(enabled=enabled)


def evaluate_loss(
    model: NCLMUnifiedTransformer,
    examples: Sequence[SequenceExample],
    *,
    batch_size: int,
    pad_token_id: int,
    precision: str = "fp32",
    pin_memory: bool = False,
    non_blocking_transfer: bool = True,
) -> tuple[float, int]:
    """Evaluate global next-token loss, restoring the model's prior mode."""
    if not examples:
        raise ValueError("validation examples cannot be empty")
    if precision not in {"fp32", "fp16"}:
        raise ValueError("precision must be 'fp32' or 'fp16'")
    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    target_count = 0
    try:
        with torch.no_grad():
            batches = iter_padded_batches(
                examples,
                batch_size=batch_size,
                pad_token_id=pad_token_id,
                seed=0,
                shuffle=False,
            )
            device = next(model.parameters()).device
            if precision == "fp16" and device.type != "cuda":
                raise ValueError("FP16 mixed precision requires a CUDA device")
            use_pinned = bool(pin_memory and device.type == "cuda")
            transfer_non_blocking = bool(non_blocking_transfer and device.type == "cuda")
            for input_ids, attention_mask in batches:
                count = _valid_target_count(attention_mask)
                if count <= 0:
                    continue
                if use_pinned:
                    input_ids = input_ids.pin_memory()
                    attention_mask = attention_mask.pin_memory()
                input_ids = input_ids.to(device, non_blocking=transfer_non_blocking)
                attention_mask = attention_mask.to(device, non_blocking=transfer_non_blocking)
                with _autocast_context(device, precision):
                    logits = model(input_ids, attention_mask=attention_mask)
                    loss = _causal_lm_loss(logits, input_ids, attention_mask)
                weighted_loss += float(loss.float().item()) * count
                target_count += count
    finally:
        model.train(was_training)
    if target_count == 0:
        raise ValueError("validation split contains no next-token targets")
    return weighted_loss / target_count, target_count

def _dataset_fingerprint(
    train_examples: Sequence[SequenceExample],
    validation_examples: Sequence[SequenceExample],
    dataset_metadata: dict[str, Any] | None,
) -> str:
    """Hash the exact train/validation windows plus stable provenance metadata."""
    metadata = dict(dataset_metadata or {})
    metadata.pop("manifest_path", None)  # paths may differ between machines
    digest = hashlib.sha256()
    digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    for split_name, examples in (("train", train_examples), ("validation", validation_examples)):
        digest.update(split_name.encode("ascii"))
        for item in examples:
            row = [item.document_id, item.source_group, item.split, list(item.token_ids)]
            digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()


def _training_signature(config: TrainingConfig) -> dict[str, Any]:
    """Training settings that must remain fixed when continuing a run.

    ``max_steps`` is intentionally excluded: it is a target total step and may
    be increased when resuming. Checkpoint frequency is also an I/O choice and
    does not change the optimization trajectory.
    """
    signature = asdict(config)
    signature.pop("max_steps", None)
    # Execution location, transfer strategy and monitoring do not change the
    # optimizer trajectory. Excluding these also preserves v0.4.0 signatures.
    for field_name in (
        "device", "pin_memory", "non_blocking_transfer",
        "dashboard_interval_steps", "monitor_gpu",
    ):
        signature.pop(field_name, None)
    # The legacy v0.4.0 signature did not contain precision. FP32 is the exact
    # legacy behavior, so omit it; FP16 runs are explicitly distinguished.
    if signature.get("precision") == "fp32":
        signature.pop("precision", None)
    return signature


def _tokenizer_checkpoint_config(model: NCLMUnifiedTransformer) -> dict[str, Any]:
    from nclm.neural.tokenizer import ByteTokenizer

    tokenizer = ByteTokenizer()
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("model vocabulary does not match utf8_byte_v1 tokenizer")
    if tokenizer.pad_token_id != model.config.pad_token_id:
        raise ValueError("model PAD token does not match utf8_byte_v1 tokenizer")
    return {
        "name": tokenizer.version,
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }


def run_training(
    model: NCLMUnifiedTransformer,
    train_examples: Sequence[SequenceExample],
    validation_examples: Sequence[SequenceExample],
    config: TrainingConfig,
    *,
    dataset_metadata: dict[str, Any] | None = None,
    log_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    save_every_steps: int = 5,
    overwrite_checkpoint: bool = False,
) -> TrainingResult:
    """Train the existing unified model with portable performance options.

    ``config.max_steps`` is the target total optimizer step. Exact resume
    restores optimizer, scheduler metadata, RNG and (for AMP runs) GradScaler
    state. A weight-only initialization is performed by the CLI before calling
    this function and starts a fresh optimizer and step counter.
    """
    from nclm.checkpoints.manager import load_checkpoint, save_checkpoint
    from nclm.observability.training_dashboard import emit_dashboard, query_gpu_telemetry

    if not isinstance(model, NCLMUnifiedTransformer):
        raise TypeError("model must be an NCLMUnifiedTransformer")
    if not train_examples:
        raise ValueError("training examples cannot be empty")
    if not validation_examples:
        raise ValueError("validation examples cannot be empty")
    if model.config.model_lineage != "nclm_unified":
        raise ValueError("model must use the nclm_unified lineage")
    if any(item.split != "train" for item in train_examples):
        raise ValueError("training examples must come only from the train split")
    if any(item.split != "validation" for item in validation_examples):
        raise ValueError("validation examples must come only from the validation split")
    if any(len(item.token_ids) > model.config.context_length for item in (*train_examples, *validation_examples)):
        raise ValueError("a sequence exceeds the model context length")
    if isinstance(save_every_steps, bool) or not isinstance(save_every_steps, int) or save_every_steps <= 0:
        raise ValueError("save_every_steps must be a positive integer")
    if resume_from is not None and checkpoint_path is None:
        checkpoint_path = resume_from
    if checkpoint_path is not None and Path(checkpoint_path).expanduser().exists():
        same_as_resume = (
            resume_from is not None
            and Path(checkpoint_path).expanduser().resolve()
            == Path(resume_from).expanduser().resolve()
        )
        if not same_as_resume and not overwrite_checkpoint:
            raise FileExistsError(
                f"checkpoint output already exists: {checkpoint_path}; "
                "resume from it, choose another output path, or explicitly allow overwrite"
            )

    resolved_device = resolve_device(config.device)
    if config.precision == "fp16" and resolved_device.type != "cuda":
        raise ValueError("FP16 mixed precision requires CUDA; select --device cuda or use --precision fp32")
    model.to(resolved_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    amp_enabled = config.precision == "fp16"
    scaler = _make_grad_scaler(amp_enabled)
    use_pinned_memory = bool(config.pin_memory and resolved_device.type == "cuda")
    use_non_blocking = bool(config.non_blocking_transfer and resolved_device.type == "cuda")
    logger = EventLogger(log_path) if log_path is not None else None
    started_wall = datetime.now(timezone.utc).isoformat()
    started_clock = time.perf_counter()
    training_history: list[dict[str, float | int]] = []
    validation_history: list[dict[str, float | int]] = []
    optimizer_step = 0
    current_epoch = 0
    batch_offset = 0
    resumed_from_step = 0
    checkpoint_saved = False
    last_checkpoint_step = 0
    total_step_seconds = 0.0
    total_run_tokens = 0
    total_run_sequences = 0
    run_optimizer_steps = 0
    validation_seconds = 0.0
    checkpoint_seconds = 0.0
    latest_dashboard: dict[str, Any] = {}

    dataset_fingerprint = _dataset_fingerprint(
        train_examples, validation_examples, dataset_metadata
    )
    model_config_data = asdict(model.config)
    tokenizer_config_data = _tokenizer_checkpoint_config(model)
    training_signature = _training_signature(config)

    if resume_from is None:
        seed_training(config.seed)
    else:
        restored = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            expected_model_config=model_config_data,
            expected_tokenizer_config=tokenizer_config_data,
            expected_dataset_fingerprint=dataset_fingerprint,
            expected_training_signature=training_signature,
            restore_rng=True,
            allow_device_migration=True,
        )
        progress = restored["progress"]
        optimizer_step = progress["global_step"]
        current_epoch = progress["epoch"]
        batch_offset = progress["batch_in_epoch"]
        resumed_from_step = optimizer_step
        last_checkpoint_step = optimizer_step
        if config.max_steps <= optimizer_step:
            raise ValueError(
                f"max_steps ({config.max_steps}) must be greater than the checkpoint step ({optimizer_step})"
            )
        scheduler_state = restored.get("scheduler_state", {})
        if (
            scheduler_state.get("name") != "linear_warmup"
            or scheduler_state.get("warmup_steps") != config.warmup_steps
            or scheduler_state.get("last_step") != optimizer_step
        ):
            raise ValueError("checkpoint learning-rate scheduler state is incompatible")
        saved_learning_rate = scheduler_state.get("last_learning_rate")
        if (
            isinstance(saved_learning_rate, bool)
            or not isinstance(saved_learning_rate, (int, float))
            or not math.isfinite(saved_learning_rate)
            or saved_learning_rate <= 0
        ):
            raise ValueError("checkpoint learning-rate scheduler state is invalid")
        training_history = list(restored.get("training_history", []))
        validation_history = list(restored.get("validation_history", []))
        if not all(isinstance(row, dict) for row in (*training_history, *validation_history)):
            raise ValueError("checkpoint training history is invalid")
        saved_scaler_state = restored.get("scaler_state")
        if amp_enabled:
            if saved_scaler_state is None:
                raise ValueError("FP16 exact resume requires a checkpoint containing GradScaler state")
            scaler.load_state_dict(saved_scaler_state)
        elif saved_scaler_state not in (None, {}):
            # An FP16 checkpoint's training signature normally rejects this
            # configuration first. This guard protects malformed legacy data.
            raise ValueError("checkpoint GradScaler state is incompatible with FP32 training")

    if logger:
        logger.emit(
            "neural_training_started",
            model_lineage=model.config.model_lineage,
            architecture_version=model.config.architecture_version,
            parameter_count=model.parameter_count,
            train_windows=len(train_examples),
            validation_windows=len(validation_examples),
            seed=config.seed,
            device=str(resolved_device),
            requested_device=config.device,
            precision=config.precision,
            max_steps=config.max_steps,
            resumed_from_step=resumed_from_step,
            batch_size_sequences=config.batch_size_sequences,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            effective_sequences_per_optimizer_step=(
                config.batch_size_sequences * config.gradient_accumulation_steps
            ),
            pin_memory=use_pinned_memory,
            non_blocking_transfer=use_non_blocking,
            checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
        )

    final_learning_rate = config.learning_rate
    if resumed_from_step:
        scheduler_state = restored.get("scheduler_state", {})
        final_learning_rate = float(scheduler_state["last_learning_rate"])

    def _duration_text(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

    def _dashboard_snapshot(training_loss: float | None, validation_loss: float | None) -> dict[str, Any]:
        elapsed = max(0.0, time.perf_counter() - started_clock)
        steps_per_second = run_optimizer_steps / elapsed if elapsed > 0 else 0.0
        average_step = total_step_seconds / run_optimizer_steps if run_optimizer_steps else None
        return {
            "current_step": optimizer_step,
            "target_steps": config.max_steps,
            "progress_percent": min(100.0, 100.0 * optimizer_step / config.max_steps),
            "training_loss": training_loss,
            "validation_loss": validation_loss,
            "learning_rate": final_learning_rate,
            "last_checkpoint_step": last_checkpoint_step,
            "elapsed_human": _duration_text(elapsed),
            "eta_seconds": (config.max_steps - optimizer_step) / steps_per_second if steps_per_second > 0 else None,
            "eta_human": _duration_text((config.max_steps - optimizer_step) / steps_per_second)
                if steps_per_second > 0 else "calculating",
            "steps_per_second": steps_per_second,
            "tokens_per_second": total_run_tokens / elapsed if elapsed > 0 else None,
            "sequences_per_second": total_run_sequences / elapsed if elapsed > 0 else None,
            "average_step_seconds": average_step,
            "training_errors": "none",
        }

    def _emit_dashboard(training_loss: float | None, validation_loss: float | None) -> None:
        nonlocal latest_dashboard
        snapshot = _dashboard_snapshot(training_loss, validation_loss)
        if config.monitor_gpu:
            snapshot.update(query_gpu_telemetry(resolved_device))
        else:
            snapshot.update({
                "gpu_name": torch.cuda.get_device_name(resolved_device) if resolved_device.type == "cuda" else None,
                "gpu_utilization_percent": None,
                "gpu_memory_used_mib": None,
                "gpu_memory_total_mib": None,
                "gpu_temperature_c": None,
            })
        latest_dashboard = snapshot
        emit_dashboard(snapshot)
        if logger:
            logger.emit("neural_training_dashboard", **snapshot)

    def persist_checkpoint(epoch_value: int, consumed_batches: int, last_lr: float) -> None:
        nonlocal checkpoint_saved, last_checkpoint_step, checkpoint_seconds
        if checkpoint_path is None:
            return
        save_started = time.perf_counter()
        save_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            progress={
                "global_step": optimizer_step,
                "epoch": epoch_value,
                "batch_in_epoch": consumed_batches,
            },
            model_config=model_config_data,
            tokenizer_config=tokenizer_config_data,
            dataset_fingerprint=dataset_fingerprint,
            training_signature=training_signature,
            scheduler_state={
                "name": "linear_warmup",
                "warmup_steps": config.warmup_steps,
                "last_step": optimizer_step,
                "last_learning_rate": float(last_lr),
            },
            training_history=training_history,
            validation_history=validation_history,
            scaler_state=scaler.state_dict() if amp_enabled else None,
        )
        duration = time.perf_counter() - save_started
        checkpoint_seconds += duration
        checkpoint_saved = True
        last_checkpoint_step = optimizer_step
        if logger:
            logger.emit(
                "neural_checkpoint_saved",
                path=str(Path(checkpoint_path).resolve()),
                global_step=optimizer_step,
                epoch=epoch_value,
                batch_in_epoch=consumed_batches,
                save_duration_seconds=duration,
            )

    model.train()
    try:
        while optimizer_step < config.max_steps:
            if current_epoch == 0:
                current_epoch = 1
            batch_iterator = iter(iter_padded_batches(
                train_examples,
                batch_size=config.batch_size_sequences,
                pad_token_id=model.config.pad_token_id,
                seed=config.seed + current_epoch,
                shuffle=True,
            ))
            skipped = 0
            while skipped < batch_offset:
                try:
                    next(batch_iterator)
                except StopIteration as exc:
                    raise ValueError("checkpoint batch position exceeds the current epoch length") from exc
                skipped += 1

            consumed_batches = batch_offset
            epoch_finished = False
            while optimizer_step < config.max_steps:
                accumulation_group: list[tuple[Tensor, Tensor, int, int]] = []
                for _ in range(config.gradient_accumulation_steps):
                    try:
                        input_ids_cpu, attention_mask_cpu = next(batch_iterator)
                    except StopIteration:
                        break
                    target_count = _valid_target_count(attention_mask_cpu)
                    sequence_count = int(input_ids_cpu.shape[0])
                    accumulation_group.append((input_ids_cpu, attention_mask_cpu, target_count, sequence_count))
                if not accumulation_group:
                    epoch_finished = True
                    break

                consumed_batches += len(accumulation_group)
                batch_offset = consumed_batches
                total_targets = sum(row[2] for row in accumulation_group)
                total_sequences = sum(row[3] for row in accumulation_group)
                if total_targets <= 0:
                    raise ValueError("training batches contain no next-token targets")

                step_started = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                step_loss_tensor: Tensor | None = None
                for input_ids, attention_mask, target_count, _sequence_count in accumulation_group:
                    if use_pinned_memory:
                        input_ids = input_ids.pin_memory()
                        attention_mask = attention_mask.pin_memory()
                    input_ids = input_ids.to(resolved_device, non_blocking=use_non_blocking)
                    attention_mask = attention_mask.to(resolved_device, non_blocking=use_non_blocking)
                    with _autocast_context(resolved_device, config.precision):
                        logits = model(input_ids, attention_mask=attention_mask)
                        loss = _causal_lm_loss(logits, input_ids, attention_mask)
                    weighted_loss = loss * (target_count / total_targets)
                    if step_loss_tensor is None:
                        step_loss_tensor = weighted_loss.detach().float()
                    else:
                        step_loss_tensor = step_loss_tensor + weighted_loss.detach().float()
                    if amp_enabled:
                        scaler.scale(weighted_loss).backward()
                    else:
                        weighted_loss.backward()

                if step_loss_tensor is None:
                    raise RuntimeError("optimizer step produced no loss")
                step_loss = float(step_loss_tensor.item())
                if not math.isfinite(step_loss):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError("non-finite training loss; stopping before optimizer step")

                if amp_enabled:
                    scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config.gradient_clip_norm
                )
                gradient_norm_value = float(torch.as_tensor(gradient_norm).item())
                if not math.isfinite(gradient_norm_value):
                    if amp_enabled:
                        old_scale = float(scaler.get_scale())
                        scaler.step(optimizer)  # GradScaler skips the update when unscaled gradients are non-finite.
                        scaler.update()
                        new_scale = float(scaler.get_scale())
                        optimizer.zero_grad(set_to_none=True)
                        if logger:
                            logger.emit(
                                "neural_optimizer_step_skipped",
                                global_step=optimizer_step,
                                reason="amp_gradient_overflow",
                                old_scale=old_scale,
                                new_scale=new_scale,
                                batch_in_epoch=consumed_batches,
                            )
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError("non-finite gradient norm; stopping before optimizer step")

                next_step = optimizer_step + 1
                if config.warmup_steps:
                    warmup_scale = min(next_step / config.warmup_steps, 1.0)
                    final_learning_rate = config.learning_rate * warmup_scale
                else:
                    final_learning_rate = config.learning_rate
                for group in optimizer.param_groups:
                    group["lr"] = final_learning_rate

                if amp_enabled:
                    old_scale = float(scaler.get_scale())
                    scaler.step(optimizer)
                    scaler.update()
                    new_scale = float(scaler.get_scale())
                    if new_scale < old_scale:
                        optimizer.zero_grad(set_to_none=True)
                        if logger:
                            logger.emit(
                                "neural_optimizer_step_skipped",
                                global_step=optimizer_step,
                                reason="amp_gradient_overflow",
                                old_scale=old_scale,
                                new_scale=new_scale,
                                batch_in_epoch=consumed_batches,
                            )
                        continue
                else:
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                optimizer_step = next_step
                step_duration = time.perf_counter() - step_started
                total_step_seconds += step_duration
                total_run_tokens += total_targets
                total_run_sequences += total_sequences
                run_optimizer_steps += 1
                step_loss_row: dict[str, float | int] = {
                    "step": optimizer_step,
                    "epoch": current_epoch,
                    "train_loss": step_loss,
                    "learning_rate": final_learning_rate,
                    "gradient_norm": gradient_norm_value,
                    "target_tokens": total_targets,
                }
                training_history.append(step_loss_row)

                step_elapsed = max(time.perf_counter() - started_clock, 1e-9)
                run_steps_per_second = run_optimizer_steps / step_elapsed
                if logger:
                    logger.emit(
                        "neural_training_step",
                        **step_loss_row,
                        sequences_processed=total_sequences,
                        optimizer_step_seconds=step_duration,
                        average_step_seconds=total_step_seconds / run_optimizer_steps,
                        steps_per_second=run_steps_per_second,
                        tokens_per_second=total_run_tokens / step_elapsed,
                        sequences_per_second=total_run_sequences / step_elapsed,
                        validation_loss=None,
                        model_lineage=model.config.model_lineage,
                    )

                should_validate = (
                    optimizer_step % config.validation_interval_steps == 0
                    or optimizer_step == config.max_steps
                )
                validation_loss: float | None = None
                if should_validate:
                    validation_started = time.perf_counter()
                    validation_loss, validation_tokens = evaluate_loss(
                        model,
                        validation_examples,
                        batch_size=config.batch_size_sequences,
                        pad_token_id=model.config.pad_token_id,
                        precision=config.precision,
                        pin_memory=config.pin_memory,
                        non_blocking_transfer=config.non_blocking_transfer,
                    )
                    validation_duration = time.perf_counter() - validation_started
                    validation_seconds += validation_duration
                    validation_row: dict[str, float | int] = {
                        "step": optimizer_step,
                        "validation_loss": validation_loss,
                        "target_tokens": validation_tokens,
                    }
                    validation_history.append(validation_row)
                    model.train()
                    if logger:
                        logger.emit(
                            "neural_validation",
                            step=optimizer_step,
                            validation_loss=validation_loss,
                            target_tokens=validation_tokens,
                            validation_duration_seconds=validation_duration,
                            model_lineage=model.config.model_lineage,
                        )

                if checkpoint_path is not None and (
                    optimizer_step % save_every_steps == 0
                    or optimizer_step == config.max_steps
                ):
                    persist_checkpoint(current_epoch, consumed_batches, final_learning_rate)

                if optimizer_step % config.dashboard_interval_steps == 0 or optimizer_step == config.max_steps:
                    _emit_dashboard(step_loss, validation_loss)

            if optimizer_step >= config.max_steps:
                break
            if epoch_finished:
                current_epoch += 1
                batch_offset = 0
            else:
                current_epoch += 1
                batch_offset = 0

        # A final save is explicit even when the run ends between normal save intervals.
        if checkpoint_path is not None and last_checkpoint_step != optimizer_step:
            persist_checkpoint(current_epoch, batch_offset, final_learning_rate)
    except Exception as exc:
        if logger:
            logger.emit(
                "neural_training_error",
                global_step=optimizer_step,
                error_type=type(exc).__name__,
                error=str(exc),
                last_checkpoint_step=last_checkpoint_step,
            )
        error_snapshot = _dashboard_snapshot(
            training_history[-1]["train_loss"] if training_history else None,
            validation_history[-1]["validation_loss"] if validation_history else None,
        )
        error_snapshot["training_errors"] = f"{type(exc).__name__}: {exc}"
        if config.monitor_gpu:
            error_snapshot.update(query_gpu_telemetry(resolved_device))
        emit_dashboard(error_snapshot)
        raise

    completed_wall = datetime.now(timezone.utc).isoformat()
    duration = time.perf_counter() - started_clock
    final_validation_loss = (
        validation_history[-1]["validation_loss"] if validation_history else None
    )
    if not latest_dashboard:
        _emit_dashboard(
            float(training_history[-1]["train_loss"]) if training_history else None,
            float(final_validation_loss) if final_validation_loss is not None else None,
        )

    performance = {
        "optimizer_steps_this_run": run_optimizer_steps,
        "steps_per_second": run_optimizer_steps / duration if duration > 0 else 0.0,
        "tokens_processed_this_run": total_run_tokens,
        "tokens_per_second": total_run_tokens / duration if duration > 0 else 0.0,
        "sequences_processed_this_run": total_run_sequences,
        "sequences_per_second": total_run_sequences / duration if duration > 0 else 0.0,
        "average_optimizer_step_seconds": total_step_seconds / run_optimizer_steps if run_optimizer_steps else None,
        "validation_duration_seconds": validation_seconds,
        "checkpoint_save_duration_seconds": checkpoint_seconds,
        "total_wall_clock_seconds": duration,
        "last_checkpoint_step": last_checkpoint_step,
        "gpu_telemetry": {
            key: latest_dashboard.get(key)
            for key in (
                "gpu_name", "gpu_utilization_percent", "gpu_memory_used_mib",
                "gpu_memory_total_mib", "gpu_temperature_c",
            )
        } if latest_dashboard else {},
    }
    if logger:
        logger.emit(
            "neural_training_completed",
            optimizer_steps=optimizer_step,
            duration_seconds=duration,
            final_train_loss=training_history[-1]["train_loss"],
            final_validation_loss=final_validation_loss,
            checkpoint_saved=checkpoint_saved,
            checkpoint_path=str(Path(checkpoint_path).resolve()) if checkpoint_path is not None else None,
            performance=performance,
        )

    return TrainingResult(
        status="completed",
        started_at=started_wall,
        completed_at=completed_wall,
        duration_seconds=duration,
        optimizer_steps=optimizer_step,
        train_sequence_windows=len(train_examples),
        validation_sequence_windows=len(validation_examples),
        parameter_count=model.parameter_count,
        model_lineage=model.config.model_lineage,
        architecture_version=model.config.architecture_version,
        training_loss_history=tuple(training_history),
        validation_history=tuple(validation_history),
        config={
            **asdict(config),
            "requested_device": config.device,
            "device": str(resolved_device),
        },
        dataset=dataset_metadata or {},
        checkpoint_saved=checkpoint_saved,
        resumed_from_step=resumed_from_step,
        checkpoint_path=str(Path(checkpoint_path).resolve()) if checkpoint_path is not None else None,
        final_epoch=current_epoch,
        performance=performance,
    )
def write_training_metrics(result: TrainingResult, path: str | Path) -> Path:
    """Write a JSON metrics report (not a model checkpoint)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


__all__ = [
    "TrainingConfig",
    "TrainingResult",
    "evaluate_loss",
    "_dataset_fingerprint",
    "iter_padded_batches",
    "run_training",
    "seed_training",
    "write_training_metrics",
]
