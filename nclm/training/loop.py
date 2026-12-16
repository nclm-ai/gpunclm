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
from typing import Any, Iterator, Sequence

import torch
from torch import Tensor

from nclm.neural.transformer import NCLMUnifiedTransformer, next_token_loss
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

    def __post_init__(self) -> None:
        for field_name in (
            "batch_size_sequences",
            "gradient_accumulation_steps",
            "max_steps",
            "validation_interval_steps",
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
                device=str(payload.get("runtime", {}).get("device", "cpu")),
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
    return int(attention_mask[:, 1:].sum().item())


def evaluate_loss(
    model: NCLMUnifiedTransformer,
    examples: Sequence[SequenceExample],
    *,
    batch_size: int,
    pad_token_id: int,
) -> tuple[float, int]:
    if not examples:
        raise ValueError("validation examples cannot be empty")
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
            for input_ids, attention_mask in batches:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                logits = model(input_ids, attention_mask=attention_mask)
                loss = next_token_loss(logits, input_ids, attention_mask)
                count = _valid_target_count(attention_mask)
                weighted_loss += float(loss.item()) * count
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
    # Execution location is not an optimization hyperparameter. Excluding it
    # permits portable CPU <-> CUDA resume with the same data and settings.
    signature.pop("device", None)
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
    """Train the supplied unified model, optionally saving or resuming state.

    ``config.max_steps`` is the target total optimizer step, not a count of
    additional steps. Resume reconstructs the deterministic epoch permutation
    and skips the exact number of mini-batches already consumed in that epoch.
    """
    from nclm.checkpoints.manager import load_checkpoint, save_checkpoint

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
    model.to(resolved_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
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
            max_steps=config.max_steps,
            resumed_from_step=resumed_from_step,
            checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
        )

    def persist_checkpoint(epoch_value: int, consumed_batches: int, last_lr: float) -> None:
        nonlocal checkpoint_saved
        if checkpoint_path is None:
            return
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
        )
        checkpoint_saved = True
        if logger:
            logger.emit(
                "neural_checkpoint_saved",
                path=str(Path(checkpoint_path).resolve()),
                global_step=optimizer_step,
                epoch=epoch_value,
                batch_in_epoch=consumed_batches,
            )

    model.train()
    final_learning_rate = config.learning_rate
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
            accumulation_group: list[tuple[Tensor, Tensor]] = []
            for _ in range(config.gradient_accumulation_steps):
                try:
                    accumulation_group.append(next(batch_iterator))
                except StopIteration:
                    break
            if not accumulation_group:
                epoch_finished = True
                break

            consumed_batches += len(accumulation_group)
            batch_offset = consumed_batches
            total_targets = sum(_valid_target_count(mask) for _, mask in accumulation_group)
            if total_targets <= 0:
                raise ValueError("training batches contain no next-token targets")

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for input_ids, attention_mask in accumulation_group:
                input_ids = input_ids.to(resolved_device)
                attention_mask = attention_mask.to(resolved_device)
                logits = model(input_ids, attention_mask=attention_mask)
                loss = next_token_loss(logits, input_ids, attention_mask)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("non-finite training loss; stopping before optimizer step")
                count = _valid_target_count(attention_mask)
                (loss * (count / total_targets)).backward()
                step_loss += float(loss.detach().item()) * count / total_targets

            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.gradient_clip_norm
            )
            if not torch.isfinite(torch.as_tensor(gradient_norm)).item():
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

            optimizer.step()
            optimizer_step = next_step
            train_row: dict[str, float | int] = {
                "step": optimizer_step,
                "epoch": current_epoch,
                "train_loss": step_loss,
                "learning_rate": final_learning_rate,
                "gradient_norm": float(torch.as_tensor(gradient_norm).item()),
                "target_tokens": total_targets,
            }
            training_history.append(train_row)

            should_validate = (
                optimizer_step % config.validation_interval_steps == 0
                or optimizer_step == config.max_steps
            )
            validation_loss: float | None = None
            if should_validate:
                validation_loss, validation_tokens = evaluate_loss(
                    model,
                    validation_examples,
                    batch_size=config.batch_size_sequences,
                    pad_token_id=model.config.pad_token_id,
                )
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
                        model_lineage=model.config.model_lineage,
                    )
            if logger:
                logger.emit(
                    "neural_training_step",
                    **train_row,
                    validation_loss=validation_loss,
                    model_lineage=model.config.model_lineage,
                )

            if checkpoint_path is not None and (
                optimizer_step % save_every_steps == 0
                or optimizer_step == config.max_steps
            ):
                persist_checkpoint(current_epoch, consumed_batches, final_learning_rate)

        if optimizer_step >= config.max_steps:
            break
        if epoch_finished:
            current_epoch += 1
            batch_offset = 0
        else:
            # Defensive guard: every non-terminal loop must advance the epoch.
            current_epoch += 1
            batch_offset = 0

        # The loop restarts at the next epoch only after exhausting this one.

    if checkpoint_path is not None and not checkpoint_saved:
        persist_checkpoint(current_epoch, batch_offset, final_learning_rate)

    completed_wall = datetime.now(timezone.utc).isoformat()
    duration = time.perf_counter() - started_clock
    if logger:
        logger.emit(
            "neural_training_completed",
            optimizer_steps=optimizer_step,
            duration_seconds=duration,
            final_train_loss=training_history[-1]["train_loss"],
            final_validation_loss=(
                validation_history[-1]["validation_loss"] if validation_history else None
            ),
            checkpoint_saved=checkpoint_saved,
            checkpoint_path=str(Path(checkpoint_path).resolve()) if checkpoint_path is not None else None,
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
        config={**asdict(config), "requested_device": config.device, "device": str(resolved_device)},
        dataset=dataset_metadata or {},
        checkpoint_saved=checkpoint_saved,
        resumed_from_step=resumed_from_step,
        checkpoint_path=str(Path(checkpoint_path).resolve()) if checkpoint_path is not None else None,
        final_epoch=current_epoch,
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
