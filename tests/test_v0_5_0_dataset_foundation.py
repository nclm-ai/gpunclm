from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from nclm.datasets.catalog import get_dataset, list_datasets
from nclm.datasets.foundation import (
    DatasetFoundationError,
    audit_dataset,
    import_imagefolder_dataset,
)
from nclm.datasets.hasyv2 import import_hasyv2_fold


def _save_image(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (12, 12), color=value)
    image.putpixel((value % 12, (value // 12) % 12), (value + 37) % 256)
    image.save(path)


def test_dataset_catalog_reports_source_rights_and_integration_status() -> None:
    catalog = {row["id"]: row for row in list_datasets()}
    assert "emnist_byclass" in catalog
    assert catalog["emnist_byclass"]["rights_status"] == "review_required"
    assert catalog["hasyv2"]["license_id"] == "ODbL-1.0"
    assert catalog["hasyv2"]["classes"] == 369
    assert catalog["chars74k_english_img"]["integration_status"] == "catalog_only"
    assert get_dataset("iam_handwriting")["rights_status"] == "restricted_noncommercial_registration"
    assert get_dataset("t_he_version_vi")["integration_status"] == "existing_optional_training_only_importer"


def test_imagefolder_import_copies_existing_images_and_audits_cleanly(tmp_path: Path) -> None:
    source = tmp_path / "source"
    for split, values in {
        "train": (11, 12),
        "validation": (21,),
        "test": (31,),
    }.items():
        for index, value in enumerate(values):
            _save_image(source / split / "A" / f"sample_{index}.png", value)
    output = tmp_path / "imported"
    report = import_imagefolder_dataset(
        source, output,
        dataset_id="fixture_letters",
        source_version="1",
        source_url="https://example.invalid/dataset",
        license_id=None,
        rights_status="review_required",
        rights_note="Source rights have not yet been cleared for use.",
    )
    assert report["total_samples"] == 4
    assert report["synthetic_samples_created"] == 0
    assert report["images_copied_without_pixel_transformation"] is True
    card = json.loads((output / "metadata" / "dataset_card.json").read_text())
    assert card["training_use_status"] == "blocked_pending_rights_review"
    audit = audit_dataset(output, hash_images=True)
    assert audit["technical_integrity"] == "passed"
    assert audit["total_samples"] == 4
    assert audit["exact_duplicate_across_splits"] == 0


def test_imagefolder_import_rejects_exact_duplicate_between_splits(tmp_path: Path) -> None:
    source = tmp_path / "source"
    shared = source / "train" / "A" / "same.png"
    _save_image(shared, 77)
    for split in ("validation", "test"):
        target = source / split / "A" / "same.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(shared.read_bytes())
    with pytest.raises(DatasetFoundationError, match="crosses data splits"):
        import_imagefolder_dataset(
            source, tmp_path / "output",
            dataset_id="duplicate_fixture",
            source_version="1",
            source_url="https://example.invalid/dataset",
            license_id="CC-BY-4.0",
            rights_status="license_declared",
            rights_note="The example dataset license has been identified.",
        )
    assert not (tmp_path / "output").exists()


def test_imagefolder_import_requires_rights_note_and_license_identifier(tmp_path: Path) -> None:
    source = tmp_path / "source"
    for split in ("train", "validation", "test"):
        _save_image(source / split / "A" / f"{split}.png", 20 + len(split))
    with pytest.raises(DatasetFoundationError, match="rights_note"):
        import_imagefolder_dataset(
            source, tmp_path / "out1", dataset_id="fixture", source_version="1",
            source_url="https://example.invalid", license_id=None,
            rights_status="review_required", rights_note="short",
        )
    with pytest.raises(DatasetFoundationError, match="license_id"):
        import_imagefolder_dataset(
            source, tmp_path / "out2", dataset_id="fixture", source_version="1",
            source_url="https://example.invalid", license_id=None,
            rights_status="license_declared", rights_note="Reviewed the source license conditions.",
        )


def test_manifest_audit_reports_path_traversal(tmp_path: Path) -> None:
    root = tmp_path / "unsafe"
    (root / "manifests").mkdir(parents=True)
    (root / "metadata").mkdir()
    (root / "metadata" / "dataset_card.json").write_text(json.dumps({
        "dataset_id": "unsafe", "source_url": "https://example.invalid",
        "rights_status": "unknown",
    }))
    (root / "manifests" / "train.jsonl").write_text(json.dumps({
        "sample_id": "one", "source_dataset": "unsafe", "split": "train",
        "class_index": 0, "class_label": "A", "image_path": "../outside.png",
    }) + "\n")
    report = audit_dataset(root)
    assert report["technical_integrity"] == "failed"
    assert any("escapes dataset root" in error for error in report["errors"])


def _make_hasy_fixture(root: Path) -> None:
    fold = root / "classification-task" / "fold-1"
    hasy_data = root / "hasy-data"
    fold.mkdir(parents=True)
    hasy_data.mkdir(parents=True)
    for index in range(10):
        image = Image.new("L", (32, 32), color=10 + index * 13)
        image.putpixel((index, index), (index + 73) % 256)
        image.save(hasy_data / f"image_{index:02d}.png")
    for split, user_indices in {
        "train": [(0, "writer_a", 100), (1, "writer_a", 101),
                  (2, "writer_b", 100), (3, "writer_b", 101),
                  (4, "writer_c", 100), (5, "writer_c", 101),
                  (6, "writer_d", 100), (7, "writer_d", 101)],
        "test": [(8, "writer_e", 100), (9, "writer_f", 101)],
    }.items():
        with (fold / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["path", "symbol_id", "latex", "user_id"])
            writer.writeheader()
            for index, user_id, symbol_id in user_indices:
                writer.writerow({
                    "path": f"../../hasy-data/image_{index:02d}.png",
                    "symbol_id": symbol_id,
                    "latex": r"\alpha" if symbol_id == 100 else r"\beta",
                    "user_id": user_id,
                })


def test_hasyv2_import_preserves_official_test_and_user_group_validation(tmp_path: Path) -> None:
    source = tmp_path / "hasyv2_source"
    _make_hasy_fixture(source)
    output = tmp_path / "hasyv2_import"
    report = import_hasyv2_fold(source, output, fold=1, validation_ratio=0.25, seed=5)
    assert report["split_sample_counts"]["test"] == 2
    assert report["split_sample_counts"]["train"] + report["split_sample_counts"]["validation"] == 8
    assert report["train_validation_group_overlap"] == 0
    assert report["synthetic_samples_created"] == 0
    assert report["license_id"] == "ODbL-1.0"
    train_rows = [json.loads(row) for row in (output / "manifests" / "train.jsonl").read_text().splitlines()]
    validation_rows = [json.loads(row) for row in (output / "manifests" / "validation.jsonl").read_text().splitlines()]
    test_rows = [json.loads(row) for row in (output / "manifests" / "test.jsonl").read_text().splitlines()]
    assert not ({row["source_group"] for row in train_rows} & {row["source_group"] for row in validation_rows})
    assert {row["source_split"] for row in test_rows} == {"test"}
    audit = audit_dataset(output, hash_images=True)
    assert audit["technical_integrity"] == "passed"
    assert audit["exact_duplicate_across_splits"] == 0


def test_hasyv2_import_requires_writer_groups_for_validation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _make_hasy_fixture(source)
    train_csv = source / "classification-task" / "fold-1" / "train.csv"
    contents = train_csv.read_text(encoding="utf-8")
    contents = contents.replace(",user_id", "").replace(",writer_a", "").replace(",writer_b", "").replace(",writer_c", "").replace(",writer_d", "")
    train_csv.write_text(contents, encoding="utf-8")
    with pytest.raises(DatasetFoundationError, match="user_id"):
        import_hasyv2_fold(source, tmp_path / "output", fold=1)


def test_v0_5_0_dataset_cli_commands_are_wired() -> None:
    from nclm.cli import build_parser

    parser = build_parser()
    assert callable(parser.parse_args(["datasets", "catalog"]).func)
    assert callable(parser.parse_args(["datasets", "info", "hasyv2"]).func)
    assert callable(parser.parse_args(["datasets", "download-hasyv2"]).func)
    assert callable(parser.parse_args(["datasets", "audit", "data", "--hash-images"]).func)
    assert callable(parser.parse_args([
        "datasets", "import-imagefolder", "--source-root", "in", "--output-root", "out",
        "--dataset-id", "fixture", "--source-version", "1", "--source-url", "https://example.invalid",
        "--rights-note", "Source rights have not been reviewed yet.",
    ]).func)
    assert callable(parser.parse_args([
        "datasets", "import-hasyv2", "--source-root", "in", "--output-root", "out",
    ]).func)


def test_dataset_audit_verifies_recorded_image_sha256(tmp_path: Path) -> None:
    source = tmp_path / "source"
    for split, value in (("train", 40), ("validation", 41), ("test", 42)):
        _save_image(source / split / "A" / f"{split}.png", value)
    output = tmp_path / "imported"
    import_imagefolder_dataset(
        source, output,
        dataset_id="hash_fixture",
        source_version="1",
        source_url="https://example.invalid/dataset",
        license_id="CC-BY-4.0",
        rights_status="license_declared",
        rights_note="The example source license terms were reviewed.",
    )
    manifest = output / "manifests" / "train.jsonl"
    row = json.loads(manifest.read_text().splitlines()[0])
    row["image_sha256"] = "0" * 64
    manifest.write_text(json.dumps(row) + "\n")
    report = audit_dataset(output, hash_images=True)
    assert report["technical_integrity"] == "failed"
    assert any("does not match source bytes" in error for error in report["errors"])


def _make_hasy_tar(path: Path, *, malicious: bool = False) -> None:
    import io
    import tarfile

    with tarfile.open(path, "w:bz2") as archive:
        entries = {
            "classification-task/fold-1/train.csv": b"path,symbol_id,latex,user_id\n",
            "classification-task/fold-1/test.csv": b"path,symbol_id,latex,user_id\n",
            "hasy-data/placeholder.txt": b"source dataset placeholder",
        }
        if malicious:
            entries["../outside.txt"] = b"not allowed"
        for name, payload in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))


def test_hasyv2_downloader_verifies_checksum_and_extracts_safe_tree(tmp_path: Path, monkeypatch) -> None:
    import shutil
    import nclm.datasets.hasyv2 as hasy_module

    archive = tmp_path / "fixture.tar.bz2"
    _make_hasy_tar(archive)
    monkeypatch.setattr(hasy_module, "HASYV2_ARCHIVE_MD5", hasy_module._md5_file(archive))
    monkeypatch.setattr(
        hasy_module, "_download_archive",
        lambda url, destination, retries: shutil.copy2(archive, destination),
    )
    result = hasy_module.download_hasyv2(tmp_path / "download", retries=1)
    assert result["status"] == "downloaded_and_verified"
    assert Path(result["dataset_root"]).joinpath("hasy-data").is_dir()
    assert len(result["archive_sha256"]) == 64


def test_hasyv2_downloader_rejects_tar_path_traversal(tmp_path: Path, monkeypatch) -> None:
    import shutil
    import nclm.datasets.hasyv2 as hasy_module

    archive = tmp_path / "malicious.tar.bz2"
    _make_hasy_tar(archive, malicious=True)
    monkeypatch.setattr(hasy_module, "HASYV2_ARCHIVE_MD5", hasy_module._md5_file(archive))
    monkeypatch.setattr(
        hasy_module, "_download_archive",
        lambda url, destination, retries: shutil.copy2(archive, destination),
    )
    with pytest.raises(DatasetFoundationError, match="Unsafe path"):
        hasy_module.download_hasyv2(tmp_path / "download", retries=1)
    assert not (tmp_path / "download" / "extracted").exists()
