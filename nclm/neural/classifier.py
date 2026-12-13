"""Version-aware nearest-centroid visual baseline for NCLM Stage A."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from nclm.core.contracts import Prediction
from nclm.core.version import MODEL_FORMAT_VERSION, __version__
from nclm.visual_cognition.features import (
    FEATURE_VERSION,
    FEATURE_DIMENSIONS,
    extract_features_for_version,
    get_feature_extractor,
)


class ModelError(ValueError):
    """Raised when a model checkpoint is missing or incompatible."""


class NearestCentroidClassifier:
    def __init__(
        self,
        labels: list[str],
        centroids: np.ndarray,
        scale: np.ndarray,
        distance_threshold: float,
        temperature: float,
        model_version: str = __version__,
        feature_version: str = FEATURE_VERSION,
    ):
        self.labels = list(labels)
        self.centroids = np.asarray(centroids, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.distance_threshold = float(distance_threshold)
        self.temperature = max(float(temperature), 1e-6)
        self.model_version = model_version
        self.feature_version = feature_version

        try:
            get_feature_extractor(self.feature_version)
        except ValueError as exc:
            raise ModelError(str(exc)) from exc

        if self.centroids.ndim != 2 or self.scale.ndim != 1:
            raise ModelError("Centroids must be 2D and feature scale must be 1D")
        if self.centroids.shape != (len(self.labels), self.scale.shape[0]):
            raise ModelError("Model dimensions do not match labels and feature scale")
        expected_dimension = FEATURE_DIMENSIONS[self.feature_version]
        if self.centroids.shape[1] != expected_dimension:
            raise ModelError(
                f"Feature version {self.feature_version} requires "
                f"{expected_dimension} features, got {self.centroids.shape[1]}"
            )
        if not np.isfinite(self.centroids).all() or not np.isfinite(self.scale).all():
            raise ModelError("Model parameters contain non-finite values")
        if np.any(self.scale <= 0):
            raise ModelError("Model feature scales must be positive")
        if not self.labels:
            raise ModelError("Model must contain at least one label")

    @classmethod
    def fit(
        cls,
        examples: list[tuple[str, np.ndarray]],
        validation: list[tuple[str, np.ndarray]] | None = None,
        feature_version: str = FEATURE_VERSION,
    ):
        if not examples:
            raise ModelError("No training examples supplied")

        try:
            get_feature_extractor(feature_version)
        except ValueError as exc:
            raise ModelError(str(exc)) from exc

        labels = sorted({label for label, _ in examples})
        vectors = np.stack([np.asarray(vector, dtype=np.float32) for _, vector in examples])
        expected_dimension = FEATURE_DIMENSIONS[feature_version]
        if vectors.ndim != 2 or vectors.shape[1] != expected_dimension:
            raise ModelError(
                f"Feature version {feature_version} requires vectors of length "
                f"{expected_dimension}; got shape {vectors.shape}"
            )
        if not np.isfinite(vectors).all():
            raise ModelError("Training features contain non-finite values")

        scale = np.maximum(vectors.std(axis=0), 0.08).astype(np.float32)
        centroids = []
        for label in labels:
            class_vectors = np.stack([vector for target, vector in examples if target == label])
            centroids.append(class_vectors.mean(axis=0))

        model = cls(
            labels,
            np.stack(centroids),
            scale,
            distance_threshold=float("inf"),
            temperature=1.0,
            feature_version=feature_version,
        )

        validation_distances = []
        if validation:
            for _, vector in validation:
                ranked = model._rank(vector)
                validation_distances.append(ranked[0][1])

        if validation_distances:
            # Threshold is fitted on validation data; held-out test is not used.
            model.distance_threshold = float(
                np.quantile(validation_distances, 0.98) * 1.35 + 1e-6
            )
            model.temperature = max(float(np.median(validation_distances)), 0.1)
        else:
            model.distance_threshold = float("inf")
            model.temperature = 1.0
        return model

    def _rank(self, vector: np.ndarray):
        x = np.asarray(vector, dtype=np.float32)
        if x.shape != (self.centroids.shape[1],):
            raise ModelError(
                f"Expected feature length {self.centroids.shape[1]}, got {x.shape}"
            )
        if not np.isfinite(x).all():
            raise ModelError("Prediction features contain non-finite values")
        distances = np.sqrt(np.mean(((self.centroids - x) / self.scale) ** 2, axis=1))
        order = np.argsort(distances)
        return [(self.labels[int(index)], float(distances[index])) for index in order]

    def predict_features(self, vector: np.ndarray, min_confidence: float = 0.0) -> Prediction:
        ranked = self._rank(vector)
        first_label, first_distance = ranked[0]
        second_distance = ranked[1][1] if len(ranked) > 1 else first_distance + self.temperature
        logits = -np.asarray([distance for _, distance in ranked], dtype=np.float64) / self.temperature
        logits -= logits.max()
        probabilities = np.exp(logits)
        probabilities /= max(float(probabilities.sum()), 1e-12)
        confidence = float(probabilities[0])

        too_far = first_distance > self.distance_threshold
        too_uncertain = confidence < min_confidence
        abstained = too_far or too_uncertain
        reason = "outside_validation_distance_threshold" if too_far else (
            "below_minimum_confidence" if too_uncertain else None
        )
        label = None if abstained else first_label
        category = None if abstained else (
            "shape" if first_label in {"circle", "square", "triangle", "rectangle", "star"}
            else "letter"
        )
        return Prediction(
            label, category, confidence, first_distance, second_distance,
            abstained, reason, self.model_version,
        )

    def predict_pixels(self, pixels: np.ndarray, min_confidence: float = 0.0) -> Prediction:
        features = extract_features_for_version(pixels, self.feature_version)
        return self.predict_features(features, min_confidence)

    def save(self, path: str | Path):
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": MODEL_FORMAT_VERSION,
            "model_version": self.model_version,
            "model_type": "nearest_centroid_handcrafted_features",
            "feature_version": self.feature_version,
            "feature_dimension": int(self.centroids.shape[1]),
            "labels": self.labels,
            "centroids": self.centroids.tolist(),
            "scale": self.scale.tolist(),
            "distance_threshold": self.distance_threshold,
            "temperature": self.temperature,
            "confidence_note": "Heuristic softmax score; not calibrated probability.",
        }
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        source = Path(path)
        if not source.is_file():
            raise ModelError(f"Model file not found: {source}")
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
            if data.get("format_version") != MODEL_FORMAT_VERSION:
                raise ModelError("Unsupported model format version")

            # v0.1 checkpoints use the v1 extractor. Some pre-registry checkpoints
            # may not contain feature_version, so absence deliberately means v1.
            feature_version = data.get("feature_version", FEATURE_VERSION)
            expected_dimension = FEATURE_DIMENSIONS.get(feature_version)
            if expected_dimension is None:
                raise ModelError(f"Unsupported feature version: {feature_version}")
            centroids = np.asarray(data["centroids"], dtype=np.float32)
            saved_dimension = data.get("feature_dimension", expected_dimension)
            if saved_dimension != expected_dimension:
                raise ModelError("Saved feature dimension does not match feature version")
            if centroids.ndim != 2 or centroids.shape[1] != expected_dimension:
                raise ModelError(
                    f"Checkpoint for {feature_version} must contain "
                    f"{expected_dimension}-dimensional centroids"
                )

            return cls(
                data["labels"],
                centroids,
                np.asarray(data["scale"], dtype=np.float32),
                data["distance_threshold"],
                data["temperature"],
                data.get("model_version", __version__),
                feature_version=feature_version,
            )
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(f"Invalid model file {source}: {exc}") from exc
