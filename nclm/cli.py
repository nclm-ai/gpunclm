from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

from nclm.core.version import __version__
from nclm.datasets.generator import generate_dataset
from nclm.curriculum.english import build_english_curriculum, curriculum_summary
from nclm.evaluation.data import load_examples
from nclm.evaluation.runner import evaluate_model
from nclm.learning.records import LearningRecord, LearningRecordStore
from nclm.neural.classifier import ModelError, NearestCentroidClassifier
from nclm.observability.event_logger import EventLogger
from nclm.perception.image_adapter import ImageInputError, load_image
from nclm.visual_cognition.features import (
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    SUPPORTED_FEATURE_VERSIONS,
)
from nclm.cognitive_state.task_state import CognitiveTaskState
from nclm.memory.working.buffer import WorkingMemory


def _cmd_dataset(args):
    result = generate_dataset(
        args.out,
        args.train_per_class,
        args.validation_per_class,
        args.test_per_class,
        args.seed,
    )
    print(json.dumps(result, indent=2))


def _default_model_output(feature_version: str) -> str:
    if feature_version == FEATURE_VERSION_V2:
        return "artifacts/models/stage_a_v0_2.json"
    return "artifacts/models/stage_a_v0_1.json"


def _cmd_train(args):
    output_path = args.output or _default_model_output(args.feature_version)
    train = load_examples(args.dataset, "train", args.feature_version)
    validation = load_examples(args.dataset, "validation", args.feature_version)
    if not train:
        raise ValueError("Training split is empty")

    model = NearestCentroidClassifier.fit(
        [(item["label"], item["features"]) for item in train],
        [(item["label"], item["features"]) for item in validation],
        feature_version=args.feature_version,
    )
    model.save(output_path)

    logger = EventLogger(args.logs)
    logger.emit(
        "model_trained",
        model_path=str(Path(output_path).resolve()),
        model_version=model.model_version,
        feature_version=model.feature_version,
        feature_dimension=int(model.centroids.shape[1]),
        train_examples=len(train),
        validation_examples=len(validation),
        labels=model.labels,
    )
    print(json.dumps({
        "status": "trained",
        "model": str(Path(output_path).resolve()),
        "model_version": model.model_version,
        "feature_version": model.feature_version,
        "feature_dimension": int(model.centroids.shape[1]),
        "train_examples": len(train),
        "validation_examples": len(validation),
        "labels": model.labels,
        "validation_distance_threshold": model.distance_threshold,
    }, indent=2))


def _cmd_evaluate(args):
    model = NearestCentroidClassifier.load(args.model)
    report = evaluate_model(
        model,
        args.dataset,
        args.split,
        args.report,
        args.records,
        args.logs,
        args.min_confidence,
    )
    metrics = report["metrics"]
    print(json.dumps({
        "split": args.split,
        "feature_version": report["feature_version"],
        "feature_dimension": report["feature_dimension"],
        "total": metrics["total"],
        "accuracy_including_abstentions": metrics["accuracy_including_abstentions"],
        "coverage": metrics["coverage"],
        "accuracy_when_covered": metrics["accuracy_when_covered"],
        "per_class": metrics["per_class"],
        "report": args.report,
    }, indent=2))


def _cmd_predict(args):
    model = NearestCentroidClassifier.load(args.model)
    image = load_image(args.image)
    state = CognitiveTaskState(goal="Classify one local image")
    state.update(status="running", input_ref=image.percept.source_ref)

    memory = WorkingMemory(capacity=8)
    memory.add("latest_percept", image.percept.to_dict())
    prediction = model.predict_pixels(image.pixels, args.min_confidence)

    state.update(
        status="completed",
        prediction=prediction.to_dict(),
        checkpoint="prediction_complete",
    )
    memory.add("latest_prediction", prediction.to_dict())

    if args.state_out:
        state.save(args.state_out)

    if args.records:
        label = prediction.label or "unknown"
        category = prediction.predicted_category or "unknown"
        LearningRecordStore(args.records).append(LearningRecord.create(
            label=label,
            category=category,
            source="user_supplied_local_image",
            observation_ref=image.percept.source_ref,
            model_version=model.model_version,
            prediction=prediction.label,
            confidence=prediction.confidence_score,
            verification_status="unverified_prediction",
            evaluation_split="inference",
            metadata={
                "sha256": image.percept.content_sha256,
                "abstained": prediction.abstained,
                "feature_version": model.feature_version,
            },
        ))

    EventLogger(args.logs).emit(
        "image_predicted",
        source_ref=image.percept.source_ref,
        model_version=model.model_version,
        feature_version=model.feature_version,
        label=prediction.label,
        abstained=prediction.abstained,
        confidence=prediction.confidence_score,
    )
    print(json.dumps({
        "task_state": state.to_dict(),
        "percept": image.percept.to_dict(),
        "prediction": prediction.to_dict(),
        "feature_version": model.feature_version,
        "working_memory_items": len(memory),
    }, indent=2))



def _cmd_train_neural(args):
    """Train the NCLM unified text Transformer with configurable v0.4.1 performance settings."""
    from nclm.checkpoints.manager import inspect_checkpoint
    from nclm.neural.tokenizer import ByteTokenizer
    from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
    from nclm.training.loop import (
        TrainingConfig,
        run_training,
        seed_training,
        write_training_metrics,
    )
    from nclm.training.text_data import build_split_sequences, load_text_manifest

    model_config = TransformerConfig.from_json(args.config)
    training_config = TrainingConfig.from_json(args.config)
    overrides = {}
    for argument_name, config_name in (
        ("device", "device"),
        ("batch_size", "batch_size_sequences"),
        ("gradient_accumulation_steps", "gradient_accumulation_steps"),
        ("precision", "precision"),
        ("validation_interval_steps", "validation_interval_steps"),
        ("pin_memory", "pin_memory"),
        ("non_blocking_transfer", "non_blocking_transfer"),
        ("dashboard_interval_steps", "dashboard_interval_steps"),
        ("monitor_gpu", "monitor_gpu"),
    ):
        value = getattr(args, argument_name, None)
        if value is not None:
            overrides[config_name] = value
    if overrides:
        training_config = replace(training_config, **overrides)
    with Path(args.config).open("r", encoding="utf-8") as stream:
        config_payload = json.load(stream)
    if args.max_steps is not None:
        training_config = replace(training_config, max_steps=args.max_steps)
    save_every_steps = (
        args.save_every_steps
        if args.save_every_steps is not None
        else int(config_payload.get("checkpoint", {}).get("save_every_steps", 5))
    )
    if save_every_steps <= 0:
        raise ValueError("--save-every-steps must be positive")

    # Seed before model construction for new runs. Resume restores the saved
    # Python/PyTorch RNG states after the model and optimizer have been created.
    seed_training(training_config.seed)
    tokenizer = ByteTokenizer()
    corpus = load_text_manifest(args.manifest)
    through_stage = args.through_stage
    if through_stage is None:
        through_stage = config_payload.get("curriculum", {}).get("default_through_stage")
    train_sequences = build_split_sequences(
        corpus, "train", context_length=model_config.context_length, tokenizer=tokenizer,
        through_stage=through_stage,
    )
    validation_sequences = build_split_sequences(
        corpus, "validation", context_length=model_config.context_length, tokenizer=tokenizer,
        through_stage=through_stage,
    )

    optimizer_steps_per_epoch = math.ceil(
        math.ceil(len(train_sequences) / training_config.batch_size_sequences)
        / training_config.gradient_accumulation_steps
    )
    if args.epochs is not None:
        if args.max_steps is not None:
            raise ValueError("use either --epochs or --max-steps, not both")
        if args.epochs <= 0:
            raise ValueError("--epochs must be a positive integer")
        training_config = replace(
            training_config,
            max_steps=optimizer_steps_per_epoch * args.epochs,
        )

    if args.resume and args.initialize_from:
        raise ValueError("--resume and --initialize-from cannot be used together")
    initialized_from = None
    if args.initialize_from:
        model, initialized_from = _load_neural_checkpoint_for_inference(
            args.initialize_from, args.config
        )
    else:
        model = NCLMUnifiedTransformer(model_config)

    dataset_metadata = corpus.summary()
    dataset_metadata["curriculum_id"] = config_payload.get("curriculum", {}).get("id")
    dataset_metadata["through_stage"] = through_stage
    result = run_training(
        model,
        train_sequences,
        validation_sequences,
        training_config,
        dataset_metadata=dataset_metadata,
        log_path=args.logs,
        checkpoint_path=args.checkpoint,
        resume_from=args.resume,
        save_every_steps=save_every_steps,
        overwrite_checkpoint=args.overwrite_checkpoint,
    )
    metrics_path = write_training_metrics(result, args.metrics)
    print(json.dumps({
        "status": result.status,
        "device": result.config.get("device"),
        "requested_device": result.config.get("requested_device"),
        "model_lineage": result.model_lineage,
        "architecture_version": result.architecture_version,
        "parameter_count": result.parameter_count,
        "optimizer_steps_total": result.optimizer_steps,
        "optimizer_steps_per_full_epoch_estimate": optimizer_steps_per_epoch,
        "planned_epochs": args.epochs,
        "resumed_from_step": result.resumed_from_step,
        "final_epoch": result.final_epoch,
        "train_sequence_windows": result.train_sequence_windows,
        "validation_sequence_windows": result.validation_sequence_windows,
        "final_train_loss": result.training_loss_history[-1]["train_loss"],
        "final_validation_loss": (
            result.validation_history[-1]["validation_loss"]
            if result.validation_history else None
        ),
        "metrics_report": str(metrics_path.resolve()),
        "training_log": str(Path(args.logs).resolve()),
        "checkpoint_saved": result.checkpoint_saved,
        "checkpoint_path": result.checkpoint_path,
        "save_every_steps": save_every_steps,
        "performance": result.performance,
        "curriculum_id": dataset_metadata.get("curriculum_id"),
        "trained_through_stage": through_stage,
        "initialized_from_checkpoint": (
            {
                "path": str(Path(args.initialize_from).resolve()),
                "source_global_step": initialized_from["global_step"],
                "optimizer_state_loaded": False,
                "new_optimizer_and_step_counter": True,
            } if initialized_from else None
        ),
    }, indent=2))


def _cmd_checkpoint_info(args):
    from nclm.checkpoints.manager import inspect_checkpoint

    print(json.dumps(inspect_checkpoint(args.checkpoint), indent=2))



def _load_neural_checkpoint_for_inference(
    checkpoint_path: str, config_path: str, device: str = "auto"
):
    """Construct the unified model, restore weights and move it to the selected device."""
    from dataclasses import asdict
    from nclm.checkpoints.manager import load_model_weights
    from nclm.neural.tokenizer import ByteTokenizer
    from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
    from nclm.training.device import resolve_device

    resolved_device = resolve_device(device)
    model_config = TransformerConfig.from_json(config_path)
    model = NCLMUnifiedTransformer(model_config)
    tokenizer = ByteTokenizer()
    tokenizer_config = {
        "name": tokenizer.version,
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    model_metadata = load_model_weights(
        checkpoint_path,
        model=model,
        expected_model_config=asdict(model.config),
        expected_tokenizer_config=tokenizer_config,
    )
    model.to(resolved_device)
    return model, model_metadata


def _write_json_report(payload: dict, destination: str) -> Path:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\\n", encoding="utf-8")
    temporary.replace(target)
    return target


def _cmd_evaluate_neural(args):
    from nclm.evaluation.neural_lm import evaluate_language_model
    from nclm.training.text_data import build_split_sequences, load_text_manifest

    model, checkpoint = _load_neural_checkpoint_for_inference(
        args.checkpoint, args.config, device=args.device or "auto"
    )
    corpus = load_text_manifest(args.manifest)
    examples = build_split_sequences(
        corpus, args.split, context_length=model.config.context_length,
        through_stage=args.through_stage,
    )
    report = evaluate_language_model(model, examples, batch_size=args.batch_size)
    report.update({
        "device": str(next(model.parameters()).device),
        "model_lineage": checkpoint["model_lineage"],
        "architecture_version": checkpoint["architecture_version"],
        "checkpoint_global_step": checkpoint["global_step"],
        "parameter_count": checkpoint["parameter_count"],
        "checkpoint_integrity_sha256": checkpoint["integrity_sha256"],
        "dataset_manifest_sha256": corpus.manifest_sha256,
        "through_curriculum_stage": args.through_stage,
        "warning": "Perplexity is corpus/tokenizer dependent; compare only on the same held-out dataset and tokenizer.",
    })
    output = _write_json_report(report, args.report)
    report["report_path"] = str(output.resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


def _cmd_generate_text(args):
    from nclm.neural.generation import generate_text

    model, checkpoint = _load_neural_checkpoint_for_inference(
        args.checkpoint, args.config, device=args.device or "auto"
    )
    generated = generate_text(
        model,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(json.dumps({
        "status": "generated",
        "device": str(next(model.parameters()).device),
        "model_lineage": checkpoint["model_lineage"],
        "checkpoint_global_step": checkpoint["global_step"],
        "prompt": args.prompt,
        "generated_text": generated,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "note": "Generation quality depends on training data and model scale; this prototype is not a capable conversational model.",
    }, indent=2, ensure_ascii=False))


def _cmd_curriculum_build(args):
    result = build_english_curriculum(args.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def _cmd_curriculum_list(_args):
    print(json.dumps(curriculum_summary(), indent=2, ensure_ascii=False))


def _cmd_foundation_build(args):
    from nclm.curriculum.stage1_foundation import build_stage1_foundation

    result = build_stage1_foundation(args.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def _cmd_foundation_list(_args):
    from nclm.curriculum.stage1_foundation import stage1_curriculum_summary

    print(json.dumps(stage1_curriculum_summary(), indent=2, ensure_ascii=False))


def _cmd_foundation_plan(args):
    from nclm.neural.transformer import TransformerConfig
    from nclm.training.loop import TrainingConfig
    from nclm.training.text_data import build_split_sequences, load_text_manifest

    model_config = TransformerConfig.from_json(args.config)
    training_config = TrainingConfig.from_json(args.config)
    if args.device is not None:
        training_config = replace(training_config, device=args.device)
    corpus = load_text_manifest(args.manifest)
    training_examples = build_split_sequences(
        corpus, "train", context_length=model_config.context_length,
        through_stage=1,
    )
    validation_examples = build_split_sequences(
        corpus, "validation", context_length=model_config.context_length,
        through_stage=1,
    )
    mini_batches = math.ceil(len(training_examples) / training_config.batch_size_sequences)
    steps_per_epoch = math.ceil(mini_batches / training_config.gradient_accumulation_steps)
    epochs = args.epochs if args.epochs is not None else int(
        json.loads(Path(args.config).read_text(encoding="utf-8"))
        .get("training", {}).get("target_epochs", 5)
    )
    if epochs <= 0:
        raise ValueError("--epochs must be a positive integer")
    print(json.dumps({
        "status": "plan_ready",
        "curriculum_id": "nclm_stage1_basic_symbols_v0_7",
        "manifest_sha256": corpus.manifest_sha256,
        "train_sequence_windows": len(training_examples),
        "validation_sequence_windows": len(validation_examples),
        "batch_size_sequences": training_config.batch_size_sequences,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "optimizer_steps_per_epoch": steps_per_epoch,
        "target_epochs": epochs,
        "planned_optimizer_steps": steps_per_epoch * epochs,
        "warning": "This is a compute plan, not a claim that the model has learned the material.",
    }, indent=2, ensure_ascii=False))


def _cmd_foundation_evaluate(args):
    from nclm.evaluation.stage1_foundation import evaluate_stage1_skills

    model, checkpoint = _load_neural_checkpoint_for_inference(args.checkpoint, args.config)
    report = evaluate_stage1_skills(model, split=args.split)
    report.update({
        "curriculum_id": "nclm_stage1_basic_symbols_v0_7",
        "model_lineage": checkpoint["model_lineage"],
        "architecture_version": checkpoint["architecture_version"],
        "checkpoint_global_step": checkpoint["global_step"],
        "parameter_count": checkpoint["parameter_count"],
        "checkpoint_integrity_sha256": checkpoint["integrity_sha256"],
        "checkpoint_path": str(Path(args.checkpoint).resolve()),
    })
    output = _write_json_report(report, args.report)
    report["report_path"] = str(output.resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))



def _load_visual_alphabet_config(config_path):
    from nclm.neural.transformer import TransformerConfig

    source = Path(config_path)
    if not source.is_file():
        raise FileNotFoundError(f"Visual alphabet configuration not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
        model_config = TransformerConfig(**payload.get("model", {}))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid visual alphabet configuration: {source}: {exc}") from exc
    if payload.get("task") != "stage1_phase1_1_visual_alphabet":
        raise ValueError("Configuration task must be stage1_phase1_1_visual_alphabet")
    return payload, model_config



def _cmd_datasets_catalog(args):
    from nclm.datasets.catalog import list_datasets
    print(json.dumps({"datasets": list_datasets()}, indent=2, ensure_ascii=False))


def _cmd_datasets_info(args):
    from nclm.datasets.catalog import get_dataset
    try:
        payload = get_dataset(args.dataset_id)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _cmd_datasets_audit(args):
    from nclm.datasets.foundation import audit_dataset
    report = audit_dataset(args.root, hash_images=args.hash_images, write_report=not args.no_write_report)
    if args.output:
        _write_json_report(report, args.output)
        report["report_path"] = str(Path(args.output).resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["technical_integrity"] != "passed":
        raise ValueError("dataset audit failed; inspect the errors in the report")


def _cmd_datasets_import_imagefolder(args):
    from nclm.datasets.foundation import import_imagefolder_dataset
    report = import_imagefolder_dataset(
        args.source_root, args.output_root,
        dataset_id=args.dataset_id,
        source_version=args.source_version,
        source_url=args.source_url,
        license_id=args.license_id,
        rights_status=args.rights_status,
        rights_note=args.rights_note,
        visual_domain=args.visual_domain,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _cmd_datasets_download_hasyv2(args):
    from nclm.datasets.hasyv2 import download_hasyv2
    print(json.dumps(download_hasyv2(args.output_root, retries=args.retries), indent=2, ensure_ascii=False))


def _cmd_datasets_import_hasyv2(args):
    from nclm.datasets.hasyv2 import import_hasyv2_fold
    report = import_hasyv2_fold(
        args.source_root, args.output_root,
        fold=args.fold,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))

def _cmd_visual_alphabet_download(args):
    from nclm.datasets.visual_alphabet import download_emnist
    print("[visual-alphabet] Download command started.", flush=True)
    print(json.dumps(download_emnist(args.root, retries=args.retries), indent=2, ensure_ascii=False))


def _cmd_visual_alphabet_prepare(args):
    from nclm.datasets.visual_alphabet import prepare_emnist
    print("[visual-alphabet] Prepare command started.", flush=True)
    report = prepare_emnist(args.root, validation_ratio=args.validation_ratio, seed=args.seed)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _cmd_visual_alphabet_inspect(args):
    from nclm.datasets.visual_alphabet import inspect_dataset
    print("[visual-alphabet] Inspect command started.", flush=True)
    print(json.dumps(inspect_dataset(args.root), indent=2, ensure_ascii=False))


def _cmd_visual_alphabet_import_the(args):
    from nclm.datasets.the_handwritten import import_the_version6
    print("[visual-alphabet] T-H-E Version VI import started.", flush=True)
    report = import_the_version6(
        args.source, args.output_root,
        label_column=args.label_column,
        invert_pixels=args.invert_pixels,
        transpose_images=args.transpose_images,
        rights_note=args.rights_note,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def _cmd_visual_alphabet_train(args):
    from nclm.neural.transformer import NCLMUnifiedTransformer
    from nclm.training.visual_alphabet import (
        VisualTrainingSettings, seed_visual_training, train_visual_alphabet,
    )

    payload, model_config = _load_visual_alphabet_config(args.config)
    settings_payload = payload.get("training", {})
    settings = VisualTrainingSettings(
        batch_size=args.batch_size if args.batch_size is not None else int(settings_payload.get("batch_size", 64)),
        learning_rate=args.learning_rate if args.learning_rate is not None else float(settings_payload.get("learning_rate", 0.0003)),
        weight_decay=float(settings_payload.get("weight_decay", 0.01)),
        epochs=args.epochs if args.epochs is not None else int(settings_payload.get("epochs", 10)),
        seed=args.seed if args.seed is not None else int(settings_payload.get("seed", 20261212)),
        balanced_sampling=not args.no_balanced_sampling and bool(settings_payload.get("balanced_sampling", True)),
        num_workers=0,
        augmentation_strength=float(settings_payload.get("augmentation_strength", 0.0)),
        focal_gamma=float(settings_payload.get("focal_gamma", 0.0)),
        pair_margin_weight=float(settings_payload.get("pair_margin_weight", 0.0)),
        pair_margin=float(settings_payload.get("pair_margin", 0.5)),
        max_train_samples_per_class=settings_payload.get("max_train_samples_per_class"),
        max_validation_samples_per_class=settings_payload.get("max_validation_samples_per_class"),
        device=args.device or str(settings_payload.get("device", "auto")),
    )
    dataset_root = args.root or payload.get("dataset", {}).get("root", "datasets/stage1_phase1_1_visual_alphabet")
    checkpoint = args.checkpoint or payload.get("checkpoint", {}).get("path", "artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt")
    print(
        f"[visual-alphabet] Train command started | config={args.config} | root={dataset_root} "
        f"| checkpoint={checkpoint}",
        flush=True,
    )
    # Seed before model construction so initial visual weights as well as
    # sampling and dropout are reproducible from the configuration.
    seed_visual_training(settings.seed)
    report = train_visual_alphabet(
        NCLMUnifiedTransformer(model_config), dataset_root,
        settings=settings,
        checkpoint_path=checkpoint,
        resume_from=args.resume,
        initialize_from=args.initialize_from,
        log_path=args.logs or payload.get("logging", {}).get("path", "logs/stage1_phase1_1_visual_alphabet.jsonl"),
        additional_data_root=args.additional_data_root,
    )
    report_path = args.report or payload.get("training", {}).get("report", "artifacts/training/stage1_phase1_1_visual_alphabet.json")
    output = _write_json_report(report, report_path)
    report["report_path"] = str(output.resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


def _cmd_visual_alphabet_evaluate(args):
    print(f"[visual-alphabet] Evaluate command started | checkpoint={args.checkpoint}", flush=True)
    from nclm.neural.transformer import NCLMUnifiedTransformer
    from nclm.training.visual_alphabet import evaluate_visual_alphabet_checkpoint

    payload, model_config = _load_visual_alphabet_config(args.config)
    dataset_root = args.root or payload.get("dataset", {}).get("root", "datasets/stage1_phase1_1_visual_alphabet")
    batch_size = args.batch_size or int(payload.get("evaluation", {}).get("batch_size", 128))
    device = args.device or str(payload.get("evaluation", {}).get("device", "auto"))
    report = evaluate_visual_alphabet_checkpoint(
        NCLMUnifiedTransformer(model_config), args.checkpoint, dataset_root,
        batch_size=batch_size, device=device,
    )
    report_path = args.report or payload.get("evaluation", {}).get("report", "artifacts/evaluations/stage1_phase1_1_visual_alphabet.json")
    output = _write_json_report(report, report_path)
    report["report_path"] = str(output.resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


def _cmd_visual_alphabet_predict(args):
    print(f"[visual-alphabet] Predict command started | image={args.image}", flush=True)
    import torch
    from PIL import Image, ImageOps
    from nclm.checkpoints.manager import load_model_weights
    from nclm.neural.transformer import NCLMUnifiedTransformer
    from nclm.training.visual_alphabet import _tokenizer_checkpoint_config
    from nclm.perception.image_adapter import load_pil_image
    from nclm.datasets.visual_alphabet import CLASS_CHARS
    from dataclasses import asdict

    payload, model_config = _load_visual_alphabet_config(args.config)
    model = NCLMUnifiedTransformer(model_config)
    checkpoint = load_model_weights(
        args.checkpoint,
        model=model,
        expected_model_config=asdict(model_config),
        expected_tokenizer_config=_tokenizer_checkpoint_config(),
    )
    with Image.open(args.image) as opened:
        image = ImageOps.exif_transpose(opened).copy()
    adapted = load_pil_image(image, source_ref=str(Path(args.image).resolve()), size=28)
    tensor = torch.from_numpy(adapted.pixels).unsqueeze(0).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        logits = model.forward_visual(tensor)
        probabilities = torch.softmax(logits, dim=-1)[0]
        scores, indices = torch.topk(probabilities, k=min(5, len(CLASS_CHARS)))
    prediction = {
        "image": str(Path(args.image).resolve()),
        "predicted_character": CLASS_CHARS[int(indices[0])],
        "confidence": float(scores[0]),
        "top_k": [
            {"character": CLASS_CHARS[int(index)], "class_index": int(index), "probability": float(score)}
            for score, index in zip(scores, indices)
        ],
        "checkpoint": checkpoint,
        "model_lineage": model.config.model_lineage,
        "visual_domain_warning": "The model is trained on handwritten EMNIST samples; printed-font generalization is not established.",
    }
    print(json.dumps(prediction, indent=2, ensure_ascii=False))

def build_parser():
    parser = argparse.ArgumentParser(
        prog="nclm",
        description="NCLM unified neural model and text-training foundation",
    )
    parser.add_argument("--version", action="version", version=f"NCLM {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # The active CLI exposes the current unified-model workflow and the
    # separately maintained visual-alphabet experiment. Historical Stage A /
    # curriculum commands remain in source for reproducibility but are not
    # part of the active command surface.

    neural_train = sub.add_parser(
        "train-neural",
        help="Train the NCLM unified text Transformer with v0.4.1 performance and checkpoint support",
    )
    neural_train.add_argument(
        "--manifest", default="datasets/text_sample/manifest.jsonl",
        help="JSONL text manifest with explicit split and provenance metadata",
    )
    neural_train.add_argument(
        "--config", default="configs/nclm_v0_4.json",
        help="NCLM integrated architecture, training and checkpoint configuration (v0.4 or v0.4.1)",
    )
    neural_train.add_argument(
        "--device", default=None,
        help="Execution device: auto (prefer CUDA), cpu, cuda, or cuda:N; default comes from config",
    )
    neural_train.add_argument(
        "--batch-size", type=int, default=None,
        help="Micro-batch size in sequences (overrides training.batch_size_sequences)",
    )
    neural_train.add_argument(
        "--gradient-accumulation-steps", type=int, default=None,
        help="Micro-batches per optimizer update",
    )
    neural_train.add_argument(
        "--precision", choices=["fp32", "fp16"], default=None,
        help="Numerical precision; fp16 requires CUDA, fp32 preserves legacy behavior",
    )
    neural_train.add_argument(
        "--validation-interval-steps", type=int, default=None,
        help="Run full validation every N optimizer steps",
    )
    neural_train.add_argument(
        "--pin-memory", action=argparse.BooleanOptionalAction, default=None,
        help="Enable/disable pinned CPU batches for CUDA transfers",
    )
    neural_train.add_argument(
        "--non-blocking-transfer", action=argparse.BooleanOptionalAction, default=None,
        help="Enable/disable non-blocking host-to-device copies",
    )
    neural_train.add_argument(
        "--dashboard-interval-steps", type=int, default=None,
        help="Print live dashboard every N successful optimizer steps",
    )
    neural_train.add_argument(
        "--monitor-gpu", action=argparse.BooleanOptionalAction, default=None,
        help="Enable/disable best-effort nvidia-smi telemetry",
    )
    neural_train.add_argument(
        "--max-steps", type=int, default=None,
        help="Target total optimizer step; may be increased when resuming",
    )
    neural_train.add_argument(
        "--epochs", type=int, default=None,
        help="Train for this many complete passes over the selected training windows (mutually exclusive with --max-steps)",
    )
    neural_train.add_argument(
        "--checkpoint", default=None,
        help="Optional checkpoint output path; v0.4.0 and v0.4.1 format-v1 checkpoints are supported",
    )
    neural_train.add_argument(
        "--resume", default=None,
        help="Optional v0.4.0/v0.4.1 exact-resume path; requires matching dataset and training settings",
    )
    neural_train.add_argument(
        "--initialize-from", default=None,
        help="Warm-start from compatible unified model weights; optimizer and step counter are reset",
    )
    neural_train.add_argument(
        "--through-stage", type=int, default=None,
        help="Train on this curriculum stage and all earlier stages (replay); default comes from config",
    )
    neural_train.add_argument(
        "--save-every-steps", type=int, default=None,
        help="Checkpoint interval in optimizer steps (default from config)",
    )
    neural_train.add_argument(
        "--overwrite-checkpoint", action="store_true",
        help="Allow replacing an existing checkpoint at the output path for a new run",
    )
    neural_train.add_argument(
        "--metrics", default="artifacts/training/nclm_v0_4_metrics.json",
        help="Training metrics JSON report (separate from model checkpoints)",
    )
    neural_train.add_argument(
        "--logs", default="logs/nclm_v0_4_training.jsonl",
        help="Structured JSONL training events",
    )
    neural_train.set_defaults(func=_cmd_train_neural)

    checkpoint_info = sub.add_parser(
        "checkpoint-info", help="Verify and inspect an NCLM training checkpoint"
    )
    checkpoint_info.add_argument("checkpoint", help="Path to the checkpoint file")
    checkpoint_info.set_defaults(func=_cmd_checkpoint_info)


    neural_eval = sub.add_parser(
        "evaluate-neural",
        help="Evaluate a saved unified text model on validation or held-out test data",
    )
    neural_eval.add_argument("--checkpoint", required=True)
    neural_eval.add_argument("--manifest", default="datasets/text_sample/manifest.jsonl")
    neural_eval.add_argument("--config", default="configs/nclm_v0_4.json")
    neural_eval.add_argument("--split", choices=["validation", "test"], default="test")
    neural_eval.add_argument("--through-stage", type=int, default=None,
                             help="Optional legacy curriculum filter; omit for standard LV0 text training")
    neural_eval.add_argument("--batch-size", type=int, default=2)
    neural_eval.add_argument("--device", default=None,
                             help="Inference device: auto, cpu, cuda, or cuda:N")
    neural_eval.add_argument("--report", default="artifacts/evaluations/nclm_v0_4_test_metrics.json")
    neural_eval.set_defaults(func=_cmd_evaluate_neural)

    generate_text = sub.add_parser(
        "generate-text",
        help="Generate a text continuation from a saved unified model checkpoint",
    )
    generate_text.add_argument("--checkpoint", required=True)
    generate_text.add_argument("--config", default="configs/nclm_v0_4.json")
    generate_text.add_argument("--prompt", required=True)
    generate_text.add_argument("--max-new-tokens", type=int, default=80)
    generate_text.add_argument("--temperature", type=float, default=0.0,
                               help="0 for greedy decoding; positive values enable sampling")
    generate_text.add_argument("--top-k", type=int, default=0)
    generate_text.add_argument("--seed", type=int, default=20261211)
    generate_text.add_argument("--device", default=None,
                               help="Inference device: auto, cpu, cuda, or cuda:N")
    generate_text.set_defaults(func=_cmd_generate_text)

    datasets_cli = sub.add_parser(
        "datasets",
        help="Catalog, import and audit existing LV1 datasets (no synthetic sample generation)",
    )
    datasets_sub = datasets_cli.add_subparsers(dest="datasets_command", required=True)
    datasets_catalog = datasets_sub.add_parser("catalog", help="List curated existing dataset candidates and rights status")
    datasets_catalog.set_defaults(func=_cmd_datasets_catalog)
    datasets_info = datasets_sub.add_parser("info", help="Show source, scope, and rights details for one dataset")
    datasets_info.add_argument("dataset_id")
    datasets_info.set_defaults(func=_cmd_datasets_info)
    datasets_audit = datasets_sub.add_parser("audit", help="Audit an existing dataset's manifests, files, labels and splits")
    datasets_audit.add_argument("root")
    datasets_audit.add_argument("--hash-images", action="store_true", help="Hash every sample image and check exact duplicate leakage")
    datasets_audit.add_argument("--output", default=None, help="Optional additional JSON audit report path")
    datasets_audit.add_argument("--no-write-report", action="store_true", help="Do not write metadata/foundation_audit.json")
    datasets_audit.set_defaults(func=_cmd_datasets_audit)
    datasets_imagefolder = datasets_sub.add_parser(
        "import-imagefolder", help="Import pre-existing train/validation/test class folders without altering images"
    )
    datasets_imagefolder.add_argument("--source-root", required=True)
    datasets_imagefolder.add_argument("--output-root", required=True)
    datasets_imagefolder.add_argument("--dataset-id", required=True)
    datasets_imagefolder.add_argument("--source-version", required=True)
    datasets_imagefolder.add_argument("--source-url", required=True)
    datasets_imagefolder.add_argument("--license-id", default=None)
    datasets_imagefolder.add_argument("--rights-status", choices=["license_declared", "permission_confirmed_by_operator", "restricted_noncommercial", "review_required", "unknown"], default="review_required")
    datasets_imagefolder.add_argument("--rights-note", required=True)
    datasets_imagefolder.add_argument("--visual-domain", default="handwritten_isolated_characters")
    datasets_imagefolder.set_defaults(func=_cmd_datasets_import_imagefolder)
    datasets_hasy_download = datasets_sub.add_parser(
        "download-hasyv2", help="Download and checksum-verify the official HASYv2 archive"
    )
    datasets_hasy_download.add_argument("--output-root", default="datasets/lv1/_downloads/hasyv2")
    datasets_hasy_download.add_argument("--retries", type=int, default=4)
    datasets_hasy_download.set_defaults(func=_cmd_datasets_download_hasyv2)
    datasets_hasy = datasets_sub.add_parser(
        "import-hasyv2", help="Import one official HASYv2 fold with user-group validation and preserved test data"
    )
    datasets_hasy.add_argument("--source-root", required=True, help="Extracted HASYv2 dataset root")
    datasets_hasy.add_argument("--output-root", required=True)
    datasets_hasy.add_argument("--fold", type=int, choices=range(1, 11), default=1)
    datasets_hasy.add_argument("--validation-ratio", type=float, default=0.1)
    datasets_hasy.add_argument("--seed", type=int, default=20261221)
    datasets_hasy.set_defaults(func=_cmd_datasets_import_hasyv2)

    visual_alphabet = sub.add_parser(
        "visual-alphabet",
        help="Acquire, prepare, train, evaluate and predict using Stage 1 Phase 1.1 (52 visual letter classes)",
    )
    visual_sub = visual_alphabet.add_subparsers(dest="visual_alphabet_command", required=True)
    visual_download = visual_sub.add_parser("download", help="Download the official NIST EMNIST ByClass archive and README")
    visual_download.add_argument("--root", default="datasets/stage1_phase1_1_visual_alphabet")
    visual_download.add_argument("--retries", type=int, default=4)
    visual_download.set_defaults(func=_cmd_visual_alphabet_download)
    visual_prepare = visual_sub.add_parser("prepare", help="Build leakage-safe 52-class manifests, arrays, statistics and previews")
    visual_prepare.add_argument("--root", default="datasets/stage1_phase1_1_visual_alphabet")
    visual_prepare.add_argument("--validation-ratio", type=float, default=0.1)
    visual_prepare.add_argument("--seed", type=int, default=20261212)
    visual_prepare.set_defaults(func=_cmd_visual_alphabet_prepare)
    visual_inspect = visual_sub.add_parser("inspect", help="Validate and report the prepared visual alphabet dataset")
    visual_inspect.add_argument("--root", default="datasets/stage1_phase1_1_visual_alphabet")
    visual_inspect.set_defaults(func=_cmd_visual_alphabet_inspect)
    visual_import_the = visual_sub.add_parser(
        "import-the", help="Import T-H-E Dataset Version VI English originals as training-only auxiliary data"
    )
    visual_import_the.add_argument("--source", required=True, help="Path to the separately obtained version6.csv")
    visual_import_the.add_argument("--output-root", required=True, help="New output folder for the imported training shard")
    visual_import_the.add_argument("--label-column", default="auto", help="CSV label column: auto, 0, or -1")
    visual_import_the.add_argument("--invert-pixels", action="store_true", help="Invert source pixels if preview shows black background / white strokes")
    visual_import_the.add_argument("--transpose-images", action="store_true", help="Transpose 28x28 images if preview shows rotated/mirrored glyphs")
    visual_import_the.add_argument("--rights-note", required=True, help="Your recorded basis for use; this does not verify legal permission")
    visual_import_the.set_defaults(func=_cmd_visual_alphabet_import_the)
    visual_train = visual_sub.add_parser("train", help="Train the visual pathway inside the existing unified NCLM model")
    visual_train.add_argument("--config", default="configs/stage1_phase1_1_visual_alphabet.json")
    visual_train.add_argument("--root", default=None)
    visual_train.add_argument("--checkpoint", default=None)
    visual_train.add_argument("--resume", default=None)
    visual_train.add_argument("--initialize-from", default=None, help="Warm-start shared layers from a compatible nclm_unified checkpoint")
    visual_train.add_argument("--additional-data-root", default=None, help="Optional imported training-only 52-class dataset root")
    visual_train.add_argument("--epochs", type=int, default=None)
    visual_train.add_argument("--batch-size", type=int, default=None)
    visual_train.add_argument("--learning-rate", type=float, default=None)
    visual_train.add_argument("--seed", type=int, default=None)
    visual_train.add_argument("--device", default=None, help="Training device: auto, cpu, cuda, or cuda:N")
    visual_train.add_argument("--no-balanced-sampling", action="store_true")
    visual_train.add_argument("--logs", default=None)
    visual_train.add_argument("--report", default=None)
    visual_train.set_defaults(func=_cmd_visual_alphabet_train)
    visual_evaluate = visual_sub.add_parser("evaluate", help="Evaluate validation and untouched official test splits")
    visual_evaluate.add_argument("--checkpoint", required=True)
    visual_evaluate.add_argument("--config", default="configs/stage1_phase1_1_visual_alphabet.json")
    visual_evaluate.add_argument("--root", default=None)
    visual_evaluate.add_argument("--batch-size", type=int, default=None)
    visual_evaluate.add_argument("--device", default=None, help="Evaluation device: auto, cpu, cuda, or cuda:N")
    visual_evaluate.add_argument("--report", default=None)
    visual_evaluate.set_defaults(func=_cmd_visual_alphabet_evaluate)
    visual_predict = visual_sub.add_parser("predict", help="Predict one of 52 visual letter classes from a local image")
    visual_predict.add_argument("image")
    visual_predict.add_argument("--checkpoint", required=True)
    visual_predict.add_argument("--config", default="configs/stage1_phase1_1_visual_alphabet.json")
    visual_predict.set_defaults(func=_cmd_visual_alphabet_predict)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, FileExistsError, ImageInputError, ModelError, RuntimeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
