from __future__ import annotations

from pathlib import Path
import json

from nclm.core.labels import ALL_LABELS
from nclm.evaluation.data import load_examples
from nclm.evaluation.metrics import classification_metrics
from nclm.learning.records import LearningRecord, LearningRecordStore
from nclm.observability.event_logger import EventLogger


def evaluate_model(
    model,
    dataset_dir,
    split="test",
    report_path=None,
    records_path=None,
    logs_path=None,
    min_confidence=0.0,
):
    examples = load_examples(
        dataset_dir,
        split,
        feature_version=model.feature_version,
    )
    if not examples:
        raise ValueError(f"No examples found for split '{split}'")

    y_true = []
    y_pred = []
    details = []
    store = LearningRecordStore(records_path) if records_path else None
    logger = EventLogger(logs_path) if logs_path else None

    for item in examples:
        prediction = model.predict_features(item["features"], min_confidence)
        y_true.append(item["label"])
        y_pred.append(prediction.label)
        details.append({
            "sample_id": item["sample_id"],
            "path": item["path"],
            "actual": item["label"],
            **prediction.to_dict(),
        })

        if store:
            category = "shape" if item["label"] in ALL_LABELS[:5] else "letter"
            store.append(LearningRecord.create(
                label=item["label"],
                category=category,
                source=f"synthetic:nclm-stage-a:{model.feature_version}",
                observation_ref=item["path"],
                model_version=model.model_version,
                prediction=prediction.label,
                confidence=prediction.confidence_score,
                verification_status=(
                    "correct" if prediction.label == item["label"]
                    else "incorrect_or_abstained"
                ),
                evaluation_split=split,
                metadata={
                    "sample_id": item["sample_id"],
                    "distance": prediction.nearest_distance,
                    "feature_version": model.feature_version,
                },
            ))

        if logger:
            logger.emit(
                "evaluation_prediction",
                sample_id=item["sample_id"],
                actual=item["label"],
                predicted=prediction.label,
                abstained=prediction.abstained,
                split=split,
                feature_version=model.feature_version,
            )

    metrics = classification_metrics(y_true, y_pred, list(model.labels))
    report = {
        "stage": "A",
        "implementation_version": model.model_version,
        "feature_version": model.feature_version,
        "feature_dimension": int(model.centroids.shape[1]),
        "split": split,
        "dataset_root": str(Path(dataset_dir).resolve()),
        "metrics": metrics,
        "predictions": details,
        "confidence_note": "Scores are heuristic and not calibrated probabilities.",
        "data_usage": (
            "Model threshold was selected from validation examples; "
            "this report split was not used for model fitting."
        ),
    }

    if report_path:
        output = Path(report_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
