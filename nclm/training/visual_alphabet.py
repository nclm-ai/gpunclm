"""Device-aware Phase 1.1 supervised training for the NCLM visual pathway."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from nclm.checkpoints.manager import load_checkpoint, load_model_weights, save_checkpoint
from nclm.datasets.visual_alphabet import CLASS_CHARS, DEFAULT_ROOT, inspect_dataset
from nclm.evaluation.visual_alphabet import evaluate_visual_model
from nclm.neural.tokenizer import ByteTokenizer
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.observability.progress import report_progress
from nclm.training.visual_alphabet_data import (
    VisualAlphabetDataset, balanced_sample_weights, load_visual_alphabet_dataset,
)


def resolve_visual_device(device: str = "auto") -> torch.device:
    """Resolve an explicit CPU/CUDA target, with an optional CUDA-first auto mode."""
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be 'auto', 'cpu', 'cuda', or a CUDA device such as 'cuda:0'")
    requested = device.strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        resolved = torch.device(requested)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid training device: {device!r}") from exc
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA devices are supported by visual-alphabet training")
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but PyTorch cannot access a GPU. In Colab, select a GPU runtime "
                "and verify torch.cuda.is_available()."
            )
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            raise ValueError(f"Requested {resolved}, but only {torch.cuda.device_count()} CUDA device(s) are available")
    return resolved


@dataclass(frozen=True)
class VisualTrainingSettings:
    batch_size: int = 64
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    epochs: int = 10
    seed: int = 20261212
    balanced_sampling: bool = True
    num_workers: int = 0
    max_train_samples_per_class: int | None = None
    max_validation_samples_per_class: int | None = None
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if self.num_workers != 0:
            raise ValueError("num_workers must remain 0 for Termux-friendly deterministic loading")
        for name in ("max_train_samples_per_class", "max_validation_samples_per_class"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or null")
        # Resolve now so invalid or unavailable accelerator requests fail before training starts.
        resolve_visual_device(self.device)


def seed_visual_training(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _tokenizer_checkpoint_config() -> dict[str, Any]:
    tokenizer = ByteTokenizer()
    return {
        "name": tokenizer.version,
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dataset_fingerprint(root: Path) -> tuple[str, dict[str, Any]]:
    report = inspect_dataset(root)
    digest = hashlib.sha256()
    tracked = [
        root / "manifests" / "train.jsonl",
        root / "manifests" / "validation.jsonl",
        root / "manifests" / "test.jsonl",
        root / "metadata" / "class_mapping.json",
        root / "metadata" / "class_counts.json",
        root / "metadata" / "dataset_report.json",
        *(root / "processed" / f"{split}_{suffix}.npy"
          for split in ("train", "validation", "test")
          for suffix in ("images", "labels", "source_indices")),
    ]
    hashes = {}
    for file_path in tracked:
        value = _file_sha256(file_path)
        hashes[str(file_path.relative_to(root))] = value
        digest.update(file_path.name.encode("utf-8"))
        digest.update(value.encode("ascii"))
    return digest.hexdigest(), {"manifest_and_metadata_sha256": hashes, "class_counts": report["class_counts"]}


def _make_batch(dataset: VisualAlphabetDataset, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    items = [dataset[index] for index in indices]
    return torch.stack([item[0] for item in items]), torch.tensor([item[1] for item in items], dtype=torch.long)


def _training_batches(dataset: VisualAlphabetDataset, settings: VisualTrainingSettings):
    if settings.balanced_sampling:
        weights = balanced_sample_weights(dataset)
        # Replacement-based sampling balances the observed labels for a pass;
        # the stored corpus and sample counts remain unchanged.
        indices = torch.multinomial(weights, num_samples=len(dataset), replacement=True).tolist()
    else:
        indices = torch.randperm(len(dataset)).tolist()
    for start in range(0, len(indices), settings.batch_size):
        yield _make_batch(dataset, indices[start:start + settings.batch_size])


def train_visual_alphabet(
    model: NCLMUnifiedTransformer,
    root: str | Path = DEFAULT_ROOT,
    *,
    settings: VisualTrainingSettings = VisualTrainingSettings(),
    checkpoint_path: str | Path,
    resume_from: str | Path | None = None,
    initialize_from: str | Path | None = None,
    log_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(root)
    checkpoint_path = Path(checkpoint_path)
    if resume_from and initialize_from:
        raise ValueError("--resume and --initialize-from cannot be used together")
    if checkpoint_path.exists() and resume_from is None:
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {checkpoint_path}")
    print(f"[train] Device requested: {settings.device}", flush=True)
    print(f"[train] Loading train and validation datasets from {root.resolve()}...", flush=True)
    data_started = time.time()
    train_data = load_visual_alphabet_dataset(root, "train")
    validation_data = load_visual_alphabet_dataset(root, "validation")
    print(
        f"[train] Dataset loaded: train={len(train_data):,} samples, "
        f"validation={len(validation_data):,} samples | elapsed={time.time() - data_started:.1f}s",
        flush=True,
    )
    train_data.limit_per_class(settings.max_train_samples_per_class, seed=settings.seed)
    validation_data.limit_per_class(settings.max_validation_samples_per_class, seed=settings.seed + 1)
    if set(train_data.labels) != set(range(52)) or set(validation_data.labels) != set(range(52)):
        raise ValueError("train and validation manifests must each represent all 52 classes")
    fingerprint, dataset_metadata = _dataset_fingerprint(root)
    model_config = asdict(model.config)
    tokenizer_config = _tokenizer_checkpoint_config()
    training_signature = asdict(settings)
    # Epoch target and execution device are not model/data semantics. This permits
    # extending a run and moving a compatible checkpoint between CPU and CUDA.
    training_signature.pop("epochs", None)
    training_signature.pop("device", None)
    device = resolve_visual_device(settings.device)
    # Move the model before creating/loading optimizer state. This is important
    # when resuming a CPU-saved checkpoint on CUDA.
    model.to(device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"[train] Model ready | device={device} ({device_name}) | batch_size={settings.batch_size} "
        f"| epochs={settings.epochs} | parameters={model.parameter_count:,}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.all_parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    step = 0
    start_epoch = 0
    training_history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []

    if initialize_from:
        print(f"[train] Initializing model weights from {initialize_from}...", flush=True)
        load_model_weights(
            initialize_from,
            model=model,
            expected_model_config=model_config,
            expected_tokenizer_config=tokenizer_config,
        )
    if resume_from:
        print(f"[train] Resuming optimizer/model state from {resume_from}...", flush=True)
        restored = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            expected_model_config=model_config,
            expected_tokenizer_config=tokenizer_config,
            expected_dataset_fingerprint=fingerprint,
            expected_training_signature=training_signature,
            restore_rng=True,
            allow_device_migration=True,
        )
        step = int(restored["progress"]["global_step"])
        start_epoch = int(restored["progress"]["epoch"])
        training_history = list(restored.get("training_history", []))
        validation_history = list(restored.get("validation_history", []))
        if start_epoch >= settings.epochs:
            raise ValueError("configured epochs must be greater than the completed checkpoint epoch")
        print(f"[train] Resume point: completed_epochs={start_epoch}, global_step={step:,}", flush=True)
    else:
        seed_visual_training(settings.seed)

    started = time.time()
    log_file = Path(log_path) if log_path else None
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)

    def emit(event: dict[str, Any]) -> None:
        if log_file:
            with log_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    total_batches = math.ceil(len(train_data) / settings.batch_size)
    progress_every = max(1, total_batches // 20)
    print(f"[train] Starting training: {settings.epochs - start_epoch} epoch(s), about {total_batches:,} batches per epoch.", flush=True)
    for epoch_index in range(start_epoch, settings.epochs):
        model.train()
        total_loss = 0.0
        total_seen = 0
        epoch_started = time.time()
        print(f"[train] Epoch {epoch_index + 1}/{settings.epochs} started.", flush=True)
        for batch_index, (images, labels) in enumerate(_training_batches(train_data, settings), start=1):
            if batch_index == 1 or (batch_index - 1) % progress_every == 0:
                print(
                    f"[train] Epoch {epoch_index + 1}/{settings.epochs}: "
                    f"running batch {batch_index:,}/{total_batches:,} (forward/backward/update)...",
                    flush=True,
                )
            images = images.to(device=device, non_blocking=device.type == "cuda")
            labels = labels.to(device=device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_visual(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.all_parameters(), max_norm=1.0)
            optimizer.step()
            batch_count = int(labels.numel())
            total_loss += float(loss.item()) * batch_count
            total_seen += batch_count
            step += 1
            if batch_index == 1 or batch_index % progress_every == 0 or batch_index == total_batches:
                average_loss = total_loss / max(total_seen, 1)
                samples_per_second = total_seen / max(time.time() - epoch_started, 1e-9)
                report_progress(
                    f"train/epoch {epoch_index + 1}/{settings.epochs}",
                    batch_index,
                    total_batches,
                    started_at=epoch_started,
                    detail=f"loss={average_loss:.5f} | samples={total_seen:,} | {samples_per_second:.1f} samples/s",
                )
        train_loss = total_loss / max(total_seen, 1)
        print(f"[train] Epoch {epoch_index + 1}: training pass complete; starting validation...", flush=True)
        validation_metrics = evaluate_visual_model(
            model,
            torch.utils.data.DataLoader(
                validation_data, batch_size=settings.batch_size, shuffle=False,
                num_workers=0, pin_memory=device.type == "cuda",
            ),
            device=str(device),
            progress_label=f"validation/epoch {epoch_index + 1}",
        )
        training_history.append({"epoch": epoch_index + 1, "step": step, "loss": train_loss, "samples_seen": total_seen})
        validation_metrics["epoch"] = epoch_index + 1
        validation_history.append(validation_metrics)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            progress={"global_step": step, "epoch": epoch_index + 1, "batch_in_epoch": 0},
            model_config=model_config,
            tokenizer_config=tokenizer_config,
            dataset_fingerprint=fingerprint,
            training_signature=training_signature,
            scheduler_state={"name": "visual_alphabet_constant_lr", "last_step": step},
            training_history=training_history,
            validation_history=validation_history,
        )
        print(
            f"[checkpoint] Epoch {epoch_index + 1} saved: {checkpoint_path} "
            f"| train_loss={train_loss:.5f} | val_loss={validation_metrics['loss']:.5f} "
            f"| val_accuracy={validation_metrics['accuracy']:.4f}",
            flush=True,
        )
        emit({
            "event": "visual_alphabet_epoch_completed",
            "timestamp": time.time(),
            "epoch": epoch_index + 1,
            "optimizer_steps": step,
            "training_loss": train_loss,
            "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "checkpoint": str(checkpoint_path),
        })

    print(
        f"[train] Training complete | epochs={settings.epochs} | optimizer_steps={step:,} "
        f"| elapsed={time.time() - started:.1f}s",
        flush=True,
    )
    return {
        "status": "completed",
        "model_lineage": model.config.model_lineage,
        "architecture_version": model.config.architecture_version,
        "parameter_count": model.parameter_count,
        "visual_parameter_count": model.visual_parameter_count,
        "total_parameter_count": model.total_parameter_count,
        "optimizer_steps": step,
        "start_epoch": start_epoch,
        "completed_epochs": settings.epochs,
        "training_history": training_history,
        "validation_history": validation_history,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "dataset": dataset_metadata,
        "dataset_fingerprint": fingerprint,
        "training_settings": asdict(settings),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "duration_seconds": time.time() - started,
        "warning": "Validation metrics are not held-out test results; run visual-alphabet evaluate for the untouched official test split.",
    }


def evaluate_visual_alphabet_checkpoint(
    model: NCLMUnifiedTransformer,
    checkpoint_path: str | Path,
    root: str | Path = DEFAULT_ROOT,
    *,
    batch_size: int = 64,
    device: str = "auto",
) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    model_config = asdict(model.config)
    checkpoint = load_model_weights(
        checkpoint_path,
        model=model,
        expected_model_config=model_config,
        expected_tokenizer_config=_tokenizer_checkpoint_config(),
    )
    target_device = resolve_visual_device(device)
    model.to(target_device)
    results = {}
    for split in ("validation", "test"):
        print(f"[evaluate] Loading {split} split...", flush=True)
        dataset = load_visual_alphabet_dataset(root, split)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=0,
            pin_memory=target_device.type == "cuda",
        )
        results[split] = evaluate_visual_model(
            model, loader, device=str(target_device), progress_label=f"evaluate/{split}"
        )
        print(
            f"[evaluate] {split} complete | samples={results[split]['sample_count']:,} "
            f"| accuracy={results[split]['accuracy']:.4f} | macro_f1={results[split]['macro_f1']:.4f}",
            flush=True,
        )
    return {
        "task": "stage1_phase1_1_visual_alphabet",
        "model_lineage": model.config.model_lineage,
        "checkpoint": checkpoint,
        "device": str(target_device),
        "device_name": torch.cuda.get_device_name(target_device) if target_device.type == "cuda" else "CPU",
        "validation": results["validation"],
        "test": results["test"],
        "interpretation": "Report test metrics separately; validation metrics must not be substituted for held-out test performance.",
    }


__all__ = [
    "VisualTrainingSettings", "evaluate_visual_alphabet_checkpoint", "resolve_visual_device",
    "seed_visual_training", "train_visual_alphabet",
]
