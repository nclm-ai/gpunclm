"""Tests for provenance-aware text data loading and sequence construction."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from nclm.training.text_data import (
    TextManifestError,
    build_split_sequences,
    load_text_manifest,
)


ROOT = Path(__file__).parents[1]
SAMPLE_MANIFEST = ROOT / "datasets" / "text_sample" / "manifest.jsonl"


def _write_corpus(root: Path, rows: list[dict[str, str]], texts: dict[str, str]):
    root.mkdir(parents=True, exist_ok=True)
    for filename, text in texts.items():
        path = root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    manifest = root / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return manifest


def _row(document_id: str, filename: str, split: str, group: str) -> dict[str, str]:
    return {
        "document_id": document_id,
        "text_file": filename,
        "split": split,
        "source_group": group,
        "source": "locally authored test content",
        "license": "MIT",
        "permission_basis": "original test fixture",
    }


def test_sample_manifest_has_provenance_and_three_isolated_splits() -> None:
    corpus = load_text_manifest(SAMPLE_MANIFEST)
    summary = corpus.summary()
    assert summary["document_count"] == 4
    assert summary["documents_by_split"] == {"test": 1, "train": 2, "validation": 1}
    assert all(item.source and item.license and item.permission_basis for item in corpus.documents)


def test_sequence_windows_preserve_document_and_split_provenance() -> None:
    corpus = load_text_manifest(SAMPLE_MANIFEST)
    train = build_split_sequences(corpus, "train", context_length=32)
    validation = build_split_sequences(corpus, "validation", context_length=32)
    test = build_split_sequences(corpus, "test", context_length=32)

    assert train and validation and test
    assert all(item.split == "train" for item in train)
    assert all(item.split == "validation" for item in validation)
    assert all(item.split == "test" for item in test)
    assert all(2 <= len(item.token_ids) <= 32 for item in train + validation + test)
    assert {item.document_id for item in train}.isdisjoint(
        {item.document_id for item in validation}
    )


def test_source_group_cannot_appear_in_multiple_splits(tmp_path: Path) -> None:
    manifest = _write_corpus(
        tmp_path,
        [
            _row("train-1", "a.txt", "train", "shared-source"),
            _row("validation-1", "b.txt", "validation", "shared-source"),
        ],
        {"a.txt": "training words", "b.txt": "validation words"},
    )
    with pytest.raises(TextManifestError, match="source_group.*both"):
        load_text_manifest(manifest)


def test_duplicate_content_cannot_cross_splits(tmp_path: Path) -> None:
    duplicate = "same exact words in both splits"
    manifest = _write_corpus(
        tmp_path,
        [
            _row("train-1", "a.txt", "train", "source-a"),
            _row("validation-1", "b.txt", "validation", "source-b"),
        ],
        {"a.txt": duplicate, "b.txt": duplicate},
    )
    with pytest.raises(TextManifestError, match="duplicated across"):
        load_text_manifest(manifest)


def test_manifest_requires_license_and_permission_metadata(tmp_path: Path) -> None:
    row = _row("train-1", "a.txt", "train", "source-a")
    del row["permission_basis"]
    manifest = _write_corpus(
        tmp_path,
        [row, _row("validation-1", "b.txt", "validation", "source-b")],
        {"a.txt": "training", "b.txt": "validation"},
    )
    with pytest.raises(TextManifestError, match="missing fields.*permission_basis"):
        load_text_manifest(manifest)


def test_manifest_rejects_path_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-nclm.txt"
    outside.write_text("outside document", encoding="utf-8")
    manifest = _write_corpus(
        tmp_path,
        [
            _row("train-1", "../outside-nclm.txt", "train", "source-a"),
            _row("validation-1", "b.txt", "validation", "source-b"),
        ],
        {"b.txt": "validation text"},
    )
    with pytest.raises(TextManifestError, match="escapes"):
        load_text_manifest(manifest)
    outside.unlink(missing_ok=True)


def test_manifest_rejects_empty_validation_split(tmp_path: Path) -> None:
    manifest = _write_corpus(
        tmp_path,
        [_row("train-1", "a.txt", "train", "source-a")],
        {"a.txt": "training text"},
    )
    with pytest.raises(TextManifestError, match="no validation"):
        load_text_manifest(manifest)
