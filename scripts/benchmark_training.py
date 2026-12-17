#!/usr/bin/env python3
"""Reproducible NCLM v0.4.1 (optionally v0.4.0) training benchmark.

The warm-up run is performed on a disposable model and excluded from measured
training. Each measured run starts from a freshly initialized model with the
same seed. Different micro-batch sizes are intentionally separate optimization
configurations; the report records their effective sequences per update.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any


_CHILD = r'''import json, math, os, statistics, sys, time
from dataclasses import asdict, replace
from pathlib import Path

root = Path.cwd()
config_path = Path(sys.argv[1]).resolve()
manifest_path = Path(sys.argv[2]).resolve()
output_dir = Path(sys.argv[3]).resolve()
batch_size = int(sys.argv[4])
accumulation = int(sys.argv[5])
measured_steps = int(sys.argv[6])
warmup_steps = int(sys.argv[7])
device = sys.argv[8]
precision = sys.argv[9]
validation_interval = int(sys.argv[10])
checkpoint_interval = int(sys.argv[11])
seed = int(sys.argv[12])
variant = sys.argv[13]

import torch
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.training.loop import TrainingConfig, run_training, seed_training
from nclm.training.text_data import build_split_sequences, load_text_manifest
import nclm.training.loop as training_loop
import nclm.checkpoints.manager as checkpoint_manager

model_config = TransformerConfig.from_json(config_path)
base_config = TrainingConfig.from_json(config_path)
updates = {
    "batch_size_sequences": batch_size,
    "gradient_accumulation_steps": accumulation,
    "max_steps": measured_steps,
    "validation_interval_steps": validation_interval,
    "seed": seed,
    "device": device,
}
if hasattr(base_config, "precision"):
    updates["precision"] = precision
if hasattr(base_config, "monitor_gpu"):
    updates["monitor_gpu"] = True
if hasattr(base_config, "dashboard_interval_steps"):
    updates["dashboard_interval_steps"] = max(1, measured_steps)
training_config = replace(base_config, **updates)

corpus = load_text_manifest(manifest_path)
train = build_split_sequences(corpus, "train", context_length=model_config.context_length)
validation = build_split_sequences(corpus, "validation", context_length=model_config.context_length)
if not train or not validation:
    raise SystemExit("benchmark needs non-empty train and validation splits")
dataset = corpus.summary()
config_payload = json.loads(config_path.read_text(encoding="utf-8"))
dataset["curriculum_id"] = config_payload.get("curriculum", {}).get("id")
dataset["through_stage"] = None

# Warm kernels and allocator on a throwaway model. No warm-up state is used in
# the measured experiment and no warm-up checkpoint is written.
warmup_duration = 0.0
if warmup_steps > 0:
    seed_training(seed)
    warmup_model = NCLMUnifiedTransformer(model_config)
    warmup_config = replace(training_config, max_steps=warmup_steps)
    warm_start = time.perf_counter()
    run_training(
        warmup_model, train, validation, warmup_config,
        dataset_metadata=dataset,
        save_every_steps=max(1, checkpoint_interval),
    )
    warmup_duration = time.perf_counter() - warm_start
    del warmup_model

# Instrument the existing validation and checkpoint functions without changing
# their semantics. This works with both the v0.4.0 and v0.4.1 source trees.
validation_durations = []
checkpoint_durations = []
original_evaluate = training_loop.evaluate_loss
def timed_evaluate(*args, **kwargs):
    started = time.perf_counter()
    try:
        return original_evaluate(*args, **kwargs)
    finally:
        validation_durations.append(time.perf_counter() - started)
training_loop.evaluate_loss = timed_evaluate
original_save = checkpoint_manager.save_checkpoint
def timed_save(*args, **kwargs):
    started = time.perf_counter()
    try:
        return original_save(*args, **kwargs)
    finally:
        checkpoint_durations.append(time.perf_counter() - started)
checkpoint_manager.save_checkpoint = timed_save

seed_training(seed)
model = NCLMUnifiedTransformer(model_config)
log_path = output_dir / (variant + "_training.jsonl")
checkpoint_path = output_dir / (variant + "_latest.pt")
started = time.perf_counter()
result = run_training(
    model, train, validation, training_config,
    dataset_metadata=dataset,
    log_path=log_path,
    checkpoint_path=checkpoint_path,
    save_every_steps=checkpoint_interval,
)
wall_seconds = time.perf_counter() - started

# Compute exact sequence-window count from the deterministic epoch/batch
# grouping used by run_training, including a partial final accumulation group.
mini_batches_per_epoch = math.ceil(len(train) / batch_size)
steps_per_epoch = math.ceil(mini_batches_per_epoch / accumulation)
full_epochs, remaining_steps = divmod(result.optimizer_steps, steps_per_epoch)
sequences = full_epochs * len(train)
remaining_batches = mini_batches_per_epoch
consumed_batches = 0
for _ in range(remaining_steps):
    group_batches = min(accumulation, remaining_batches - consumed_batches)
    first = consumed_batches * batch_size
    last = min(len(train), (consumed_batches + group_batches) * batch_size)
    sequences += max(0, last - first)
    consumed_batches += group_batches

target_tokens = sum(int(row.get("target_tokens", 0)) for row in result.training_loss_history[-result.optimizer_steps:])
step_events = []
validation_events = []
checkpoint_events = []
for line in log_path.read_text(encoding="utf-8").splitlines():
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        continue
    if event.get("event") == "neural_training_step":
        step_events.append(event)
    elif event.get("event") == "neural_validation":
        validation_events.append(event)
    elif event.get("event") == "neural_checkpoint_saved":
        checkpoint_events.append(event)

telemetry = {}
if step_events:
    for event in reversed(step_events):
        if any(event.get(key) is not None for key in ("gpu_utilization_percent", "gpu_memory_used_mib")):
            telemetry = {key: event.get(key) for key in (
                "gpu_name", "gpu_utilization_percent", "gpu_memory_used_mib",
                "gpu_memory_total_mib", "gpu_temperature_c")}
            break
# Current CLI may sample telemetry in dashboard events rather than step events.
for line in log_path.read_text(encoding="utf-8").splitlines():
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        continue
    if event.get("event") == "neural_training_dashboard":
        telemetry = {key: event.get(key) for key in (
            "gpu_name", "gpu_utilization_percent", "gpu_memory_used_mib",
            "gpu_memory_total_mib", "gpu_temperature_c")}

payload = {
    "variant": variant,
    "software_version": getattr(__import__("nclm"), "__version__", "unknown"),
    "torch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "architecture": asdict(model_config),
    "parameter_count": model.parameter_count,
    "configuration": {
        **asdict(training_config),
        "warmup_steps_discarded": warmup_steps,
        "measured_optimizer_steps": measured_steps,
        "batch_size_sequences": batch_size,
        "gradient_accumulation_steps": accumulation,
        "effective_sequences_per_full_update": batch_size * accumulation,
        "validation_interval_steps": validation_interval,
        "checkpoint_interval_steps": checkpoint_interval,
    },
    "dataset": {
        "manifest_sha256": corpus.manifest_sha256,
        "train_sequence_windows": len(train),
        "validation_sequence_windows": len(validation),
        "test_sequence_windows_not_used": True,
    },
    "warmup_duration_seconds": warmup_duration,
    "benchmark_duration_seconds": wall_seconds,
    "optimizer_steps": result.optimizer_steps,
    "tokens_processed": target_tokens,
    "sequences_processed": sequences,
    "steps_per_second_end_to_end": result.optimizer_steps / wall_seconds if wall_seconds else 0.0,
    "tokens_per_second_end_to_end": target_tokens / wall_seconds if wall_seconds else 0.0,
    "sequences_per_second_end_to_end": sequences / wall_seconds if wall_seconds else 0.0,
    "average_wall_step_seconds": wall_seconds / result.optimizer_steps if result.optimizer_steps else None,
    "validation_duration_seconds": sum(validation_durations),
    "checkpoint_save_duration_seconds": sum(checkpoint_durations),
    "validation_runs": len(validation_durations),
    "checkpoint_saves": len(checkpoint_durations),
    "final_training_loss": result.training_loss_history[-1]["train_loss"],
    "final_validation_loss": result.validation_history[-1]["validation_loss"] if result.validation_history else None,
    "checkpoint_path": str(checkpoint_path),
    "checkpoint_integrity": "verified by checkpoint manager on write",
    "gpu_telemetry_snapshot": telemetry,
    "log_path": str(log_path),
}
print(json.dumps(payload, allow_nan=False))
'''


def _run_one(
    source_root: Path,
    config_path: Path,
    manifest_path: Path,
    output_dir: Path,
    *,
    batch_size: int,
    accumulation: int,
    measured_steps: int,
    warmup_steps: int,
    device: str,
    precision: str,
    validation_interval: int,
    checkpoint_interval: int,
    seed: int,
    variant: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-c", _CHILD,
        str(config_path.resolve()), str(manifest_path.resolve()), str(output_dir.resolve()),
        str(batch_size), str(accumulation), str(measured_steps), str(warmup_steps),
        device, precision, str(validation_interval), str(checkpoint_interval), str(seed), variant,
    ]
    completed = subprocess.run(
        command,
        cwd=source_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Benchmark variant {variant} failed with exit code {completed.returncode}.\n"
            f"STDOUT:\n{completed.stdout[-4000:]}\nSTDERR:\n{completed.stderr[-6000:]}"
        )
    try:
        return json.loads(completed.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as exc:
        raise RuntimeError(
            f"Benchmark variant {variant} did not return valid JSON: {completed.stdout[-4000:]}"
        ) from exc


def _parse_int_list(value: str) -> list[int]:
    try:
        values = [int(piece.strip()) for piece in value.split(",") if piece.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated positive integers") from exc
    if not values or any(number <= 0 for number in values):
        raise argparse.ArgumentTypeError("batch sizes must be positive integers")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/nclm_v0_4_1.json")
    parser.add_argument("--manifest", default="datasets/text_sample/manifest.jsonl")
    parser.add_argument("--baseline-source", default=None,
                        help="Optional extracted v0.4.0 source directory for side-by-side comparison")
    parser.add_argument("--baseline-config", default=None,
                        help="Optional v0.4.0 config path; defaults to baseline-source/configs/nclm_v0_4.json")
    parser.add_argument("--batch-sizes", type=_parse_int_list, default=[2, 4, 8, 16])
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--validation-interval-steps", type=int, default=100)
    parser.add_argument("--checkpoint-interval-steps", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--output-dir", default="artifacts/benchmarks/v0_4_1")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    source_root = root.resolve()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (root / config_path).resolve()
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = (root / manifest_path).resolve()
    if args.gradient_accumulation_steps <= 0:
        parser.error("--gradient-accumulation-steps must be positive")
    if args.warmup_steps < 0 or args.steps <= 0:
        parser.error("--warmup-steps must be non-negative and --steps must be positive")
    if not config_path.is_file() or not manifest_path.is_file():
        parser.error("configuration or manifest path does not exist")

    baseline_root = Path(args.baseline_source).expanduser().resolve() if args.baseline_source else None
    baseline_config = None
    if baseline_root is not None:
        if not (baseline_root / "pyproject.toml").is_file():
            parser.error("--baseline-source must point to an extracted NCLM v0.4.0 project root")
        baseline_config = Path(args.baseline_config).expanduser().resolve() if args.baseline_config else baseline_root / "configs" / "nclm_v0_4.json"
        if not baseline_config.is_file():
            parser.error(f"v0.4.0 config not found: {baseline_config}")
        current_payload = json.loads(config_path.read_text(encoding="utf-8"))
        baseline_payload = json.loads(baseline_config.read_text(encoding="utf-8"))
        if current_payload.get("architecture") != baseline_payload.get("architecture"):
            parser.error("v0.4.0 and v0.4.1 model architecture configurations differ")
        if args.precision != "fp32":
            parser.error("v0.4.0 comparison currently requires --precision fp32")

    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = (root / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = []
    for batch_size in args.batch_sizes:
        row: dict[str, Any] = {
            "batch_size_sequences": batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_sequences_per_update": batch_size * args.gradient_accumulation_steps,
        }
        row["v0_4_1"] = _run_one(
            source_root, config_path, manifest_path, output_dir,
            batch_size=batch_size,
            accumulation=args.gradient_accumulation_steps,
            measured_steps=args.steps,
            warmup_steps=args.warmup_steps,
            device=args.device,
            precision=args.precision,
            validation_interval=args.validation_interval_steps,
            checkpoint_interval=args.checkpoint_interval_steps,
            seed=args.seed,
            variant=f"v041_b{batch_size}",
        )
        if baseline_root is not None and baseline_config is not None:
            row["v0_4_0"] = _run_one(
                baseline_root, baseline_config, manifest_path, output_dir,
                batch_size=batch_size,
                accumulation=args.gradient_accumulation_steps,
                measured_steps=args.steps,
                warmup_steps=args.warmup_steps,
                device=args.device,
                precision="fp32",
                validation_interval=args.validation_interval_steps,
                checkpoint_interval=args.checkpoint_interval_steps,
                seed=args.seed,
                variant=f"v040_b{batch_size}",
            )
        experiments.append(row)

    report = {
        "benchmark_version": 1,
        "created_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "purpose": "controlled NCLM v0.4.0 versus v0.4.1 training throughput comparison",
        "warmup_policy": "warm-up steps run on a disposable model and are excluded from measured model training",
        "same_seed_and_data": True,
        "different_batch_sizes_change_optimization_trajectory": True,
        "baseline_source": str(baseline_root) if baseline_root else None,
        "config_path": str(config_path),
        "manifest_path": str(manifest_path),
        "experiments": experiments,
    }
    destination = output_dir / "benchmark_report.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(destination), "experiments": len(experiments)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
