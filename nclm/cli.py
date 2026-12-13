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
    """Train, checkpoint, or resume the Stage B unified Transformer."""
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



def _load_neural_checkpoint_for_inference(checkpoint_path: str, config_path: str):
    """Construct the existing unified model and safely restore checkpoint weights."""
    from dataclasses import asdict
    from nclm.checkpoints.manager import load_model_weights
    from nclm.neural.tokenizer import ByteTokenizer
    from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig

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
    model.to("cpu")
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

    model, checkpoint = _load_neural_checkpoint_for_inference(args.checkpoint, args.config)
    corpus = load_text_manifest(args.manifest)
    examples = build_split_sequences(
        corpus, args.split, context_length=model.config.context_length,
        through_stage=args.through_stage,
    )
    report = evaluate_language_model(model, examples, batch_size=args.batch_size)
    report.update({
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

    model, checkpoint = _load_neural_checkpoint_for_inference(args.checkpoint, args.config)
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
        description="NCLM Stage A baseline and Stage B unified neural training prototype",
    )
    parser.add_argument("--version", action="version", version=f"NCLM Stage A {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    curriculum = sub.add_parser(
        "curriculum", help="Build or inspect the staged English-learning curriculum"
    )
    curriculum_sub = curriculum.add_subparsers(dest="curriculum_command", required=True)
    curriculum_build = curriculum_sub.add_parser(
        "build", help="Write the original English curriculum corpus and manifest"
    )
    curriculum_build.add_argument("--out", default="datasets/english_curriculum_v0_6")
    curriculum_build.set_defaults(func=_cmd_curriculum_build)
    curriculum_list = curriculum_sub.add_parser(
        "list", help="List the English curriculum stages and corpus coverage"
    )
    curriculum_list.set_defaults(func=_cmd_curriculum_list)

    foundation = sub.add_parser(
        "foundation", help="Build, inspect, plan and evaluate the Stage 1 foundation curriculum"
    )
    foundation_sub = foundation.add_subparsers(dest="foundation_command", required=True)
    foundation_build = foundation_sub.add_parser(
        "build", help="Generate the ten-unit Stage 1 corpus and provenance manifest"
    )
    foundation_build.add_argument("--out", default="datasets/stage1_foundation_v0_7")
    foundation_build.set_defaults(func=_cmd_foundation_build)
    foundation_list = foundation_sub.add_parser(
        "list", help="Show all Stage 1 units and curriculum coverage"
    )
    foundation_list.set_defaults(func=_cmd_foundation_list)
    foundation_plan = foundation_sub.add_parser(
        "plan", help="Calculate full-epoch training steps from the generated dataset"
    )
    foundation_plan.add_argument("--manifest", default="datasets/stage1_foundation_v0_7/manifest.jsonl")
    foundation_plan.add_argument("--config", default="configs/stage_b_v0_7.json")
    foundation_plan.add_argument("--epochs", type=int, default=None)
    foundation_plan.set_defaults(func=_cmd_foundation_plan)
    foundation_evaluate = foundation_sub.add_parser(
        "evaluate", help="Measure Stage 1 skills using independent candidate-scoring tasks"
    )
    foundation_evaluate.add_argument("--checkpoint", required=True)
    foundation_evaluate.add_argument("--config", default="configs/stage_b_v0_7.json")
    foundation_evaluate.add_argument("--split", choices=["validation", "test"], default="test")
    foundation_evaluate.add_argument("--report", default="artifacts/evaluations/stage1_v0_7_skill_report.json")
    foundation_evaluate.set_defaults(func=_cmd_foundation_evaluate)

    dataset = sub.add_parser("dataset", help="Generate the synthetic recognition dataset")
    dataset_sub = dataset.add_subparsers(dest="dataset_command", required=True)
    generate = dataset_sub.add_parser("generate", help="Create train/validation/test PNG images")
    generate.add_argument("--out", default="datasets/generated")
    generate.add_argument("--train-per-class", type=int, default=100)
    generate.add_argument("--validation-per-class", type=int, default=25)
    generate.add_argument("--test-per-class", type=int, default=30)
    generate.add_argument("--seed", type=int, default=20261204)
    generate.set_defaults(func=_cmd_dataset)

    train = sub.add_parser("train", help="Train a versioned Stage A visual baseline")
    train.add_argument("--dataset", default="datasets/generated")
    train.add_argument(
        "--output",
        default=None,
        help="Model checkpoint path (default depends on --feature-version)",
    )
    train.add_argument(
        "--feature-version",
        choices=SUPPORTED_FEATURE_VERSIONS,
        default=FEATURE_VERSION_V1,
        help="Feature extractor; defaults to the backward-compatible v1 extractor",
    )
    train.add_argument("--logs", default="logs/events.jsonl")
    train.set_defaults(func=_cmd_train)

    evaluate = sub.add_parser("evaluate", help="Evaluate a checkpoint on one dataset split")
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--dataset", default="datasets/generated")
    evaluate.add_argument("--split", choices=["train", "validation", "test"], default="test")
    evaluate.add_argument("--report", default="artifacts/evaluations/test_metrics.json")
    evaluate.add_argument("--records", default="artifacts/learning_records.jsonl")
    evaluate.add_argument("--logs", default="logs/events.jsonl")
    evaluate.add_argument("--min-confidence", type=float, default=0.0)
    evaluate.set_defaults(func=_cmd_evaluate)

    predict = sub.add_parser("predict", help="Classify one local image")
    predict.add_argument("image")
    predict.add_argument("--model", required=True)
    predict.add_argument("--min-confidence", type=float, default=0.0)
    predict.add_argument("--records", default="artifacts/learning_records.jsonl")
    predict.add_argument("--logs", default="logs/events.jsonl")
    predict.add_argument("--state-out", default="artifacts/state/last_task.json")
    predict.set_defaults(func=_cmd_predict)

    neural_train = sub.add_parser(
        "train-neural",
        help="Train or resume the Stage B unified Transformer with persistent checkpoints",
    )
    neural_train.add_argument(
        "--manifest", default="datasets/english_curriculum_v0_6/manifest.jsonl",
        help="JSONL document manifest with explicit split, provenance, and curriculum metadata",
    )
    neural_train.add_argument(
        "--config", default="configs/stage_b_v0_6.json",
        help="Stage B v0.6 architecture and training configuration",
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
        "--checkpoint", default="artifacts/checkpoints/nclm_unified_v0_6.pt",
        help="Checkpoint output path (the same unified model lineage is updated)",
    )
    neural_train.add_argument(
        "--resume", default=None,
        help="Exactly resume a checkpoint with the same dataset, curriculum stage, and training settings",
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
        "--metrics", default="artifacts/training/stage_b_v0_6_metrics.json",
        help="Training metrics JSON report (separate from the model checkpoint)",
    )
    neural_train.add_argument(
        "--logs", default="logs/stage_b_training.jsonl",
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
    neural_eval.add_argument("--manifest", default="datasets/english_curriculum_v0_6/manifest.jsonl")
    neural_eval.add_argument("--config", default="configs/stage_b_v0_6.json")
    neural_eval.add_argument("--split", choices=["validation", "test"], default="test")
    neural_eval.add_argument("--through-stage", type=int, default=1,
                             help="Evaluate all curriculum material through this stage")
    neural_eval.add_argument("--batch-size", type=int, default=2)
    neural_eval.add_argument("--report", default="artifacts/evaluations/stage_b_v0_6_test_metrics.json")
    neural_eval.set_defaults(func=_cmd_evaluate_neural)

    generate_text = sub.add_parser(
        "generate-text",
        help="Generate a text continuation from a saved unified model checkpoint",
    )
    generate_text.add_argument("--checkpoint", required=True)
    generate_text.add_argument("--config", default="configs/stage_b_v0_6.json")
    generate_text.add_argument("--prompt", required=True)
    generate_text.add_argument("--max-new-tokens", type=int, default=80)
    generate_text.add_argument("--temperature", type=float, default=0.0,
                               help="0 for greedy decoding; positive values enable sampling")
    generate_text.add_argument("--top-k", type=int, default=0)
    generate_text.add_argument("--seed", type=int, default=20261211)
    generate_text.set_defaults(func=_cmd_generate_text)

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
