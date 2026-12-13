from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from nclm.datasets import the_handwritten
from nclm.datasets.visual_alphabet import CLASS_CHARS
from nclm.training.visual_alphabet import (
    VisualTrainingSettings,
    _augment_visual_batch,
    _visual_training_loss,
)
from nclm.training.visual_alphabet_data import CombinedVisualAlphabetDataset


def test_the_dataset_label_mapping_is_case_sensitive() -> None:
    assert the_handwritten._label_to_class_index(1) == CLASS_CHARS.index("a")
    assert the_handwritten._label_to_class_index(26) == CLASS_CHARS.index("z")
    assert the_handwritten._label_to_class_index(40) == CLASS_CHARS.index("A")
    assert the_handwritten._label_to_class_index(65) == CLASS_CHARS.index("Z")
    assert the_handwritten._label_to_class_index(66) is None


def test_the_version6_import_writes_training_only_manifest_and_arrays(tmp_path: Path, monkeypatch) -> None:
    # Shrink the source's documented 1,000 examples/class expectation for a fast unit fixture.
    monkeypatch.setattr(the_handwritten, "EXPECTED_PER_CLASS", 2)
    source = tmp_path / "version6.csv"
    labels = list(the_handwritten.THE_ALL_LABELS)
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([f"pixel_{i}" for i in range(784)] + ["label"])
        for label in labels:
            for sample in range(2):
                pixels = [255] * 784
                pixels[(label + sample) % 784] = 0
                writer.writerow(pixels + [label])

    output = tmp_path / "imported"
    report = the_handwritten.import_the_version6(
        source,
        output,
        label_column="auto",
        rights_note="Verified research permission for local experiments.",
    )
    images = np.load(output / "processed" / "images.npy", allow_pickle=False)
    labels_array = np.load(output / "processed" / "labels.npy", allow_pickle=False)
    records = [json.loads(line) for line in (output / "manifests" / "train.jsonl").read_text().splitlines()]
    assert images.shape == (104, 28, 28)
    assert labels_array.shape == (104,)
    assert len(records) == 104
    assert set(labels_array.tolist()) == set(range(52))
    assert report["target_split"].startswith("training_only")
    assert report["license_status"].startswith("not verified")
    assert records[0]["source_dataset"] == "T_HE_Dataset_VI"


def test_the_import_requires_a_rights_note(tmp_path: Path) -> None:
    with pytest.raises(the_handwritten.TheDatasetError, match="rights-note"):
        the_handwritten.import_the_version6(
            tmp_path / "missing.csv", tmp_path / "out", rights_note=""
        )


def test_training_augmentation_preserves_batch_shape_and_range() -> None:
    images = torch.ones((8, 1, 28, 28), dtype=torch.float32)
    images[:, :, 8:20, 13:15] = 0.0
    torch.manual_seed(3)
    augmented = _augment_visual_batch(images, 0.7)
    assert augmented.shape == images.shape
    assert torch.isfinite(augmented).all()
    assert float(augmented.min()) >= 0.0
    assert float(augmented.max()) <= 1.0


def test_focal_and_pair_margin_loss_are_finite() -> None:
    settings = VisualTrainingSettings(focal_gamma=1.5, pair_margin_weight=0.04)
    logits = torch.randn(12, 52, requires_grad=True)
    labels = torch.tensor([
        CLASS_CHARS.index("s"), CLASS_CHARS.index("S"),
        CLASS_CHARS.index("c"), CLASS_CHARS.index("C"),
        CLASS_CHARS.index("I"), CLASS_CHARS.index("l"),
        CLASS_CHARS.index("o"), CLASS_CHARS.index("O"),
        CLASS_CHARS.index("m"), CLASS_CHARS.index("M"),
        CLASS_CHARS.index("F"), CLASS_CHARS.index("f"),
    ])
    loss, pieces = _visual_training_loss(logits, labels, settings)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(logits.grad).all()
    assert pieces["focal_loss"] > 0
    assert pieces["pair_margin_loss"] >= 0


class _TinyDataset(Dataset):
    def __init__(self, labels: list[int]):
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.zeros(1, 28, 28), self.labels[index]


def test_combined_dataset_balancing_and_subset_indexing() -> None:
    dataset = CombinedVisualAlphabetDataset([
        _TinyDataset([0, 0, 1, 1]),
        _TinyDataset([0, 1, 2, 2]),
    ])
    assert len(dataset) == 8
    assert dataset[0][1] == 0
    dataset.limit_per_class(1, seed=11)
    assert len(dataset) == 3
    assert sorted(dataset.labels) == [0, 1, 2]
    assert all(dataset[index][1] == dataset.labels[index] for index in range(len(dataset)))
