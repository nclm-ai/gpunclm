"""Memory-efficient PyTorch readers for prepared EMNIST ByClass manifests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from nclm.datasets.visual_alphabet import CLASS_CHARS, VisualAlphabetDataError


class VisualAlphabetDataset(Dataset):
    """Stream-validate JSONL metadata while memory-mapping aligned NPY shards.

    The manifest is read line-by-line and only the image/label arrays are kept
    mapped in memory. This avoids materializing hundreds of thousands of Python
    dictionaries on Android/Termux.
    """

    def __init__(self, manifest_path: str | Path, *, expected_split: str | None = None) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Visual alphabet manifest not found: {self.manifest_path}")
        if expected_split and self.manifest_path.stem != expected_split:
            raise VisualAlphabetDataError(
                f"Manifest name {self.manifest_path.name} does not match expected split {expected_split}"
            )
        self.root = self.manifest_path.parent.parent
        image_file: Path | None = None
        record_count = 0
        with self.manifest_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                try:
                    record: dict[str, Any] = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise VisualAlphabetDataError(
                        f"Invalid JSON at {self.manifest_path}:{line_number}"
                    ) from exc
                required = {
                    "sample_id", "image_path", "image_index", "character", "class_label",
                    "character_case", "alphabet_position", "source_dataset", "source_split",
                    "visual_domain", "image_width", "image_height", "dataset_version", "class_index",
                }
                missing = required - record.keys()
                if missing:
                    raise VisualAlphabetDataError(
                        f"Missing manifest fields at line {line_number}: {sorted(missing)}"
                    )
                character = record["character"]
                if character not in CLASS_CHARS:
                    raise VisualAlphabetDataError(f"Unsupported visual alphabet class at line {line_number}")
                class_index = CLASS_CHARS.index(character)
                if record["class_index"] != class_index:
                    raise VisualAlphabetDataError(f"class_index/character mismatch at line {line_number}")
                expected_case = "uppercase" if character.isupper() else "lowercase"
                if record["character_case"] != expected_case:
                    raise VisualAlphabetDataError(f"character_case mismatch at line {line_number}")
                if record["class_label"] != f"{expected_case}_{character}":
                    raise VisualAlphabetDataError(f"class_label mismatch at line {line_number}")
                if record["alphabet_position"] != class_index % 26 + 1:
                    raise VisualAlphabetDataError(f"alphabet_position mismatch at line {line_number}")
                if record["image_width"] != 28 or record["image_height"] != 28:
                    raise VisualAlphabetDataError(f"Expected 28x28 image metadata at line {line_number}")
                if expected_split and record.get("split") != expected_split:
                    raise VisualAlphabetDataError(f"Expected {expected_split} row at line {line_number}")
                if record.get("source_dataset") != "EMNIST_ByClass":
                    raise VisualAlphabetDataError(f"Unexpected source_dataset at line {line_number}")
                if record.get("visual_domain") != "handwritten":
                    raise VisualAlphabetDataError(f"Unexpected visual_domain at line {line_number}")
                relative = Path(str(record["image_path"]))
                if relative.is_absolute():
                    raise VisualAlphabetDataError(f"image_path must be relative at line {line_number}")
                resolved_image = (self.root / relative).resolve()
                if not resolved_image.is_relative_to(self.root):
                    raise VisualAlphabetDataError(f"image_path escapes dataset root at line {line_number}")
                if image_file is None:
                    image_file = resolved_image
                elif image_file != resolved_image:
                    raise VisualAlphabetDataError(
                        f"A split manifest must reference one aligned image shard; line {line_number} differs"
                    )
                image_index = record["image_index"]
                if isinstance(image_index, bool) or not isinstance(image_index, int) or image_index != record_count:
                    raise VisualAlphabetDataError(
                        f"image_index must be contiguous and ordered at line {line_number}"
                    )
                record_count += 1

        if record_count == 0 or image_file is None:
            raise VisualAlphabetDataError(f"Manifest contains no samples: {self.manifest_path}")
        if not image_file.is_file():
            raise FileNotFoundError(f"Processed image shard not found: {image_file}")
        label_file = self.root / "processed" / f"{self.manifest_path.stem}_labels.npy"
        if not label_file.is_file():
            raise FileNotFoundError(f"Processed label shard not found: {label_file}")
        images = np.load(image_file, mmap_mode="r", allow_pickle=False)
        labels = np.load(label_file, mmap_mode="r", allow_pickle=False)
        if images.ndim != 3 or tuple(images.shape[1:]) != (28, 28) or images.dtype != np.uint8:
            raise VisualAlphabetDataError(f"Invalid image array dimensions/dtype: {image_file}")
        if labels.ndim != 1 or labels.dtype != np.uint8 or len(labels) != record_count:
            raise VisualAlphabetDataError(f"Invalid label array dimensions/dtype: {label_file}")
        if len(images) != record_count:
            raise VisualAlphabetDataError(
                f"Manifest/image shard length mismatch: {record_count} != {len(images)}"
            )
        if np.any(labels > 51):
            raise VisualAlphabetDataError(f"Label shard contains values outside [0, 51]: {label_file}")

        # Verify manifest metadata and compact label array agree without keeping
        # all records in memory. The manifest is traversed once more as a stream.
        with self.manifest_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                record = json.loads(line)
                if int(record["class_index"]) != int(labels[int(record["image_index"])]):
                    raise VisualAlphabetDataError(
                        f"Manifest/label shard mismatch at {self.manifest_path}:{line_number}"
                    )

        self._image_array = images
        self._label_array = labels
        self.indices = np.arange(record_count, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample_index = int(self.indices[index])
        image = np.asarray(self._image_array[sample_index], dtype=np.uint8).copy()
        if image.shape != (28, 28):
            raise VisualAlphabetDataError(f"Corrupt image shape at sample index {sample_index}: {image.shape}")
        tensor = torch.from_numpy(image).to(dtype=torch.float32).div_(255.0).unsqueeze(0)
        return tensor, int(self._label_array[sample_index])

    def limit_per_class(self, maximum: int | None, *, seed: int) -> None:
        """Select a deterministic per-class subset for smoke runs only."""
        if maximum is None:
            return
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            raise ValueError("maximum samples per class must be a positive integer")
        rng = np.random.default_rng(seed)
        current_labels = np.asarray(self._label_array[self.indices], dtype=np.uint8)
        selected: list[int] = []
        for class_index in range(52):
            positions = np.flatnonzero(current_labels == class_index)
            if positions.size == 0:
                raise VisualAlphabetDataError(f"No samples for class {CLASS_CHARS[class_index]}")
            chosen = rng.permutation(positions)[:maximum]
            selected.extend(int(self.indices[position]) for position in chosen)
        self.indices = np.asarray(sorted(selected), dtype=np.int64)

    @property
    def labels(self) -> list[int]:
        return np.asarray(self._label_array[self.indices], dtype=np.uint8).astype(int).tolist()

    @property
    def class_counts(self) -> dict[str, int]:
        counts_array = np.bincount(self._label_array[self.indices], minlength=52)
        return {character: int(counts_array[index]) for index, character in enumerate(CLASS_CHARS)}


def load_visual_alphabet_dataset(root: str | Path, split: str) -> VisualAlphabetDataset:
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    return VisualAlphabetDataset(Path(root) / "manifests" / f"{split}.jsonl", expected_split=split)


def balanced_sample_weights(dataset: VisualAlphabetDataset) -> torch.DoubleTensor:
    """Per-sample inverse-frequency weights; does not duplicate source data on disk."""
    labels = np.asarray(dataset.labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=52)
    weights = np.asarray([1.0 / max(int(counts[label]), 1) for label in labels], dtype=np.float64)
    return torch.as_tensor(weights, dtype=torch.double)


__all__ = ["VisualAlphabetDataset", "balanced_sample_weights", "load_visual_alphabet_dataset"]


class ImportedVisualAlphabetDataset(Dataset):
    """Training-only reader for an imported 52-class NPY shard."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        metadata_path = self.root / "metadata" / "dataset_report.json"
        images_path = self.root / "processed" / "images.npy"
        labels_path = self.root / "processed" / "labels.npy"
        if not metadata_path.is_file() or not images_path.is_file() or not labels_path.is_file():
            raise FileNotFoundError(
                f"Imported dataset must contain metadata/dataset_report.json and processed/images.npy, labels.npy: {self.root}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("target_split") != "training_only; never merged into validation or test":
            raise ValueError("Additional visual alphabet data must be explicitly marked training_only")
        self.images = np.load(images_path, mmap_mode="r", allow_pickle=False)
        self.label_array = np.load(labels_path, mmap_mode="r", allow_pickle=False)
        if self.images.ndim != 3 or tuple(self.images.shape[1:]) != (28, 28) or self.images.dtype != np.uint8:
            raise ValueError("Additional images must be uint8 [N,28,28]")
        if self.label_array.ndim != 1 or self.label_array.dtype != np.uint8 or len(self.images) != len(self.label_array):
            raise ValueError("Additional labels must be uint8 [N] and align with images")
        if len(self.images) == 0 or np.any(self.label_array > 51):
            raise ValueError("Additional labels must contain non-empty class indices in [0,51]")
        self.indices = np.arange(len(self.images), dtype=np.int64)
        self.metadata = metadata

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        source_index = int(self.indices[index])
        image = np.asarray(self.images[source_index], dtype=np.uint8).copy()
        tensor = torch.from_numpy(image).to(dtype=torch.float32).div_(255.0).unsqueeze(0)
        return tensor, int(self.label_array[source_index])

    @property
    def labels(self) -> list[int]:
        return np.asarray(self.label_array[self.indices], dtype=np.uint8).astype(int).tolist()

    @property
    def class_counts(self) -> dict[str, int]:
        counts = np.bincount(self.label_array[self.indices], minlength=52)
        return {character: int(counts[index]) for index, character in enumerate(CLASS_CHARS)}

    def limit_per_class(self, maximum: int | None, *, seed: int) -> None:
        if maximum is None:
            return
        rng = np.random.default_rng(seed)
        labels = np.asarray(self.label_array[self.indices], dtype=np.uint8)
        selected: list[int] = []
        for class_index in range(52):
            positions = np.flatnonzero(labels == class_index)
            if positions.size == 0:
                continue
            chosen = rng.permutation(positions)[:maximum]
            selected.extend(int(self.indices[position]) for position in chosen)
        self.indices = np.asarray(sorted(selected), dtype=np.int64)


class CombinedVisualAlphabetDataset(Dataset):
    """Concatenate EMNIST and auxiliary writer samples without altering held-out splits."""

    def __init__(self, datasets: list[Dataset]) -> None:
        self.datasets = datasets
        self.offsets: list[int] = []
        total = 0
        self._labels: list[int] = []
        for dataset in datasets:
            self.offsets.append(total)
            total += len(dataset)
            self._labels.extend(dataset.labels)
        self.total = total
        self._map: np.ndarray | None = None
        if self.total == 0:
            raise ValueError("Combined visual alphabet training dataset is empty")

    def __len__(self) -> int:
        return int(len(self._map)) if self._map is not None else self.total

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        mapped_index = int(self._map[index]) if self._map is not None else index
        for dataset_index in range(len(self.datasets) - 1, -1, -1):
            offset = self.offsets[dataset_index]
            if mapped_index >= offset:
                return self.datasets[dataset_index][mapped_index - offset]
        raise IndexError(index)

    @property
    def labels(self) -> list[int]:
        if self._map is None:
            return self._labels
        return [self._all_labels[int(index)] for index in self._map]

    @property
    def class_counts(self) -> dict[str, int]:
        counts = np.bincount(np.asarray(self.labels, dtype=np.int64), minlength=52)
        return {character: int(counts[index]) for index, character in enumerate(CLASS_CHARS)}

    def limit_per_class(self, maximum: int | None, *, seed: int) -> None:
        if maximum is None:
            return
        rng = np.random.default_rng(seed)
        labels = np.asarray(self._all_labels, dtype=np.int64)
        selected: list[int] = []
        for class_index in range(52):
            positions = np.flatnonzero(labels == class_index)
            if positions.size == 0:
                continue
            chosen = rng.permutation(positions)[:maximum]
            selected.extend(int(index) for index in chosen)
        self._map = np.asarray(sorted(selected), dtype=np.int64)

    @property
    def _all_labels(self) -> list[int]:
        if not hasattr(self, "__all_label_cache"):
            self.__all_label_cache = list(self._labels)
        return self.__all_label_cache


__all__ = [
    "VisualAlphabetDataset", "ImportedVisualAlphabetDataset", "CombinedVisualAlphabetDataset",
    "balanced_sample_weights", "load_visual_alphabet_dataset",
]
