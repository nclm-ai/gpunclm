"""Evaluation metrics for the 52-way visual alphabet task."""
from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn.functional as F

from nclm.datasets.visual_alphabet import CLASS_CHARS, CLASS_LABELS
from nclm.observability.progress import report_progress
import time


DISTINCTION_PAIRS = (("O", "o"), ("C", "c"), ("S", "s"), ("P", "p"),
                     ("W", "w"), ("X", "x"), ("I", "l"), ("I", "i"),
                     ("l", "i"), ("M", "m"), ("F", "f"), ("U", "u"),
                     ("V", "v"), ("Z", "z"), ("K", "k"))


def classification_metrics(
    targets: Iterable[int], predictions: Iterable[int], *, loss: float | None = None
) -> dict[str, Any]:
    target_values = [int(value) for value in targets]
    predicted_values = [int(value) for value in predictions]
    if not target_values or len(target_values) != len(predicted_values):
        raise ValueError("targets and predictions must be non-empty and have equal length")
    if any(value < 0 or value >= 52 for value in target_values + predicted_values):
        raise ValueError("class indices must be in [0, 51]")
    confusion = [[0 for _ in range(52)] for _ in range(52)]
    for target, prediction in zip(target_values, predicted_values):
        confusion[target][prediction] += 1
    supports = [sum(row) for row in confusion]
    true_positives = [confusion[index][index] for index in range(52)]
    precisions, recalls, f1_values, accuracies = [], [], [], []
    per_class: dict[str, Any] = {}
    for index, character in enumerate(CLASS_CHARS):
        predicted_count = sum(confusion[row][index] for row in range(52))
        precision = true_positives[index] / predicted_count if predicted_count else 0.0
        recall = true_positives[index] / supports[index] if supports[index] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_values.append(f1)
        accuracies.append(recall)
        per_class[character] = {
            "class_label": CLASS_LABELS[index],
            "support": supports[index],
            "accuracy": recall,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    pairs = {}
    for first, second in DISTINCTION_PAIRS:
        first_id, second_id = CLASS_CHARS.index(first), CLASS_CHARS.index(second)
        pairs[f"{first}_vs_{second}"] = {
            "first_support": supports[first_id],
            "second_support": supports[second_id],
            "first_as_second": confusion[first_id][second_id],
            "second_as_first": confusion[second_id][first_id],
            "pair_confusions": confusion[first_id][second_id] + confusion[second_id][first_id],
        }
    result = {
        "sample_count": len(target_values),
        "accuracy": sum(true_positives) / len(target_values),
        "macro_precision": sum(precisions) / 52,
        "macro_recall": sum(recalls) / 52,
        "macro_f1": sum(f1_values) / 52,
        "per_class_accuracy": {character: accuracies[index] for index, character in enumerate(CLASS_CHARS)},
        "per_class": per_class,
        "class_distribution": {character: supports[index] for index, character in enumerate(CLASS_CHARS)},
        "confusion_matrix": {
            "labels": list(CLASS_CHARS),
            "matrix": confusion,
        },
        "case_distinction_checks": pairs,
    }
    if loss is not None:
        result["loss"] = float(loss)
    return result


def evaluate_visual_model(
    model, data_loader, *, device: str = "cpu", progress_label: str | None = None
) -> dict[str, Any]:
    if len(data_loader.dataset) <= 0:
        raise ValueError("evaluation dataset cannot be empty")
    was_training = model.training
    model.eval()
    targets: list[int] = []
    predictions: list[int] = []
    loss_sum = 0.0
    sample_count = 0
    started_at = time.time()
    total_batches = len(data_loader)
    progress_every = max(1, total_batches // 10)
    if progress_label:
        print(f"[{progress_label}] Starting evaluation: {len(data_loader.dataset):,} samples, {total_batches:,} batches...", flush=True)
    try:
        with torch.no_grad():
            for batch_index, (images, labels) in enumerate(data_loader, start=1):
                non_blocking = str(device).startswith("cuda")
                images = images.to(device=device, non_blocking=non_blocking)
                labels = labels.to(device=device, dtype=torch.long, non_blocking=non_blocking)
                logits = model.forward_visual(images)
                loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
                sample_count += int(labels.numel())
                targets.extend(labels.cpu().tolist())
                predictions.extend(logits.argmax(dim=-1).cpu().tolist())
                if progress_label and (
                    batch_index == 1 or batch_index % progress_every == 0 or batch_index == total_batches
                ):
                    report_progress(
                        progress_label, batch_index, total_batches, started_at=started_at,
                        detail=f"{sample_count:,} samples evaluated",
                    )
    finally:
        model.train(was_training)
    return classification_metrics(targets, predictions, loss=loss_sum / sample_count)


__all__ = ["DISTINCTION_PAIRS", "classification_metrics", "evaluate_visual_model"]
