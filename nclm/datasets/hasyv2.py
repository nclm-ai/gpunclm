"""HASYv2 importer preserving the published classification fold test split."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from nclm.datasets.foundation import DatasetFoundationError, _write_json

HASYV2_SOURCE_URL = "https://zenodo.org/records/259444"
HASYV2_LICENSE = "ODbL-1.0"
HASYV2_DOWNLOAD_URL = "https://zenodo.org/records/259444/files/HASYv2.tar.bz2?download=1"
HASYV2_ARCHIVE_MD5 = "fddf23f36e24b5236f6b3a0880c778e3"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _field(row: dict[str, str], *names: str) -> str | None:
    by_lower = {str(key).strip().lower(): value for key, value in row.items() if key is not None}
    for name in names:
        value = by_lower.get(name.lower())
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _read_classification_csv(csv_path: Path, source_root: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"HASYv2 classification CSV not found: {csv_path}")
    rows: list[dict[str, Any]] = []
    source_csv_sha256 = _sha256(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise DatasetFoundationError(f"HASYv2 CSV has no header: {csv_path}")
        for line_number, raw in enumerate(reader, start=2):
            relative_image = _field(raw, "path", "image_path", "filename", "file")
            symbol_id_raw = _field(raw, "symbol_id", "class_id", "label")
            user_id = _field(raw, "user_id", "writer_id", "group_id")
            latex = _field(raw, "latex", "symbol", "class_label")
            if relative_image is None or symbol_id_raw is None or user_id is None:
                raise DatasetFoundationError(
                    f"HASYv2 CSV needs path, symbol_id and user_id columns: {csv_path}:{line_number}"
                )
            try:
                symbol_id = int(symbol_id_raw)
            except ValueError as exc:
                raise DatasetFoundationError(
                    f"Invalid symbol_id {symbol_id_raw!r} at {csv_path}:{line_number}"
                ) from exc
            raw_path = Path(relative_image)
            path_parts = raw_path.parts
            hasy_data_positions = [index for index, part in enumerate(path_parts) if part == "hasy-data"]
            candidates = [csv_path.parent / raw_path]
            if hasy_data_positions:
                candidates.extend(
                    source_root / Path(*path_parts[index:]) for index in hasy_data_positions
                )
            candidates.append(source_root / raw_path.name)
            image_path = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
            if image_path is None:
                raise FileNotFoundError(
                    f"HASYv2 image referenced by {csv_path}:{line_number} does not exist: {relative_image}"
                )
            try:
                image_path.relative_to(source_root.resolve())
            except ValueError as exc:
                raise DatasetFoundationError(
                    f"HASYv2 image path escapes source root at {csv_path}:{line_number}: {relative_image}"
                ) from exc
            if not image_path.is_file():
                raise FileNotFoundError(f"HASYv2 image referenced by CSV does not exist: {image_path}")
            try:
                with Image.open(image_path) as opened:
                    opened.verify()
                with Image.open(image_path) as opened:
                    width, height = opened.size
                if (width, height) != (32, 32):
                    raise DatasetFoundationError(
                        f"HASYv2 image must be 32x32, received {width}x{height}: {image_path}"
                    )
            except (OSError, UnidentifiedImageError) as exc:
                raise DatasetFoundationError(f"Unreadable HASYv2 image {image_path}: {exc}") from exc
            rows.append({
                "source_path": image_path,
                "source_relative_path": image_path.relative_to(source_root.resolve()).as_posix(),
                "symbol_id": symbol_id,
                "user_id": user_id,
                "latex": latex,
                "width": int(width),
                "height": int(height),
                "original_csv": csv_path.relative_to(source_root.resolve()).as_posix(),
                "original_csv_sha256": source_csv_sha256,
                "original_csv_line": line_number,
            })
    if not rows:
        raise DatasetFoundationError(f"HASYv2 classification CSV contains no rows: {csv_path}")
    return rows



def _md5_file(path: Path) -> str:
    digest = hashlib.md5()  # nosec - used only for the published upstream archive checksum
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_archive(url: str, destination: Path, *, retries: int) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "NCLM-v0.5.0-HASYv2-dataset-preparer/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        started = time.time()
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                status = getattr(response, "status", 200)
                append = offset > 0 and status == 206
                if offset > 0 and not append:
                    offset = 0
                expected_header = response.headers.get("Content-Length")
                expected = (int(expected_header) + offset) if expected_header and expected_header.isdigit() else None
                received = offset
                mode = "ab" if append else "wb"
                with partial.open(mode) as target:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        target.write(block)
                        received += len(block)
                if partial.stat().st_size == 0:
                    raise OSError("Zenodo returned an empty HASYv2 archive")
                if expected is not None and partial.stat().st_size != expected:
                    raise OSError(
                        f"Incomplete HASYv2 archive: received {partial.stat().st_size} bytes, expected {expected}"
                    )
            partial.replace(destination)
            print(
                f"[HASYv2 download] complete | {destination.stat().st_size / (1024 * 1024):.1f} MiB "
                f"| elapsed={time.time() - started:.1f}s",
                flush=True,
            )
            return
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 12))
    raise DatasetFoundationError(
        f"Could not download HASYv2 after {retries} attempts; resumable partial file remains at {partial}: {last_error}"
    )


def _safe_extract_tar(archive_path: Path, destination: Path) -> Path:
    temporary = destination.with_name(destination.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        with tarfile.open(archive_path, "r:bz2") as archive:
            members = archive.getmembers()
            if not members:
                raise DatasetFoundationError("HASYv2 tar archive is empty")
            for member in members:
                member_path = Path(member.name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise DatasetFoundationError(f"Unsafe path in HASYv2 tar archive: {member.name!r}")
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise DatasetFoundationError(f"Unsupported link/device in HASYv2 tar archive: {member.name!r}")
                target = (temporary / member_path).resolve()
                try:
                    target.relative_to(temporary.resolve())
                except ValueError as exc:
                    raise DatasetFoundationError(f"Tar member escapes extraction root: {member.name!r}") from exc
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise DatasetFoundationError(f"Unsupported tar member type: {member.name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise DatasetFoundationError(f"Cannot read tar member: {member.name!r}")
                with source, target.open("wb") as destination_stream:
                    shutil.copyfileobj(source, destination_stream, length=1024 * 1024)
        fold_csv = next(temporary.rglob("fold-1/train.csv"), None)
        if fold_csv is None:
            raise DatasetFoundationError("Extracted HASYv2 archive is missing classification-task/fold-1/train.csv")
        dataset_root = fold_csv.parents[2]
        if not (dataset_root / "hasy-data").is_dir() or not (dataset_root / "classification-task" / "fold-1" / "test.csv").is_file():
            raise DatasetFoundationError("Extracted HASYv2 archive has an incomplete dataset layout")
        if destination.exists():
            raise FileExistsError(f"HASYv2 extraction destination already exists: {destination}")
        temporary.replace(destination)
        return destination / dataset_root.relative_to(temporary)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def download_hasyv2(output_root: str | Path, *, retries: int = 4) -> dict[str, Any]:
    """Download and safely extract the official HASYv2 archive with MD5 verification."""
    root = Path(output_root).expanduser().resolve()
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 1:
        raise DatasetFoundationError("retries must be a positive integer")
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / "HASYv2.tar.bz2"
    extracted_path = root / "extracted"
    if extracted_path.exists():
        raise FileExistsError(f"HASYv2 extraction already exists: {extracted_path}")
    if not archive_path.is_file():
        _download_archive(HASYV2_DOWNLOAD_URL, archive_path, retries=retries)
    actual_md5 = _md5_file(archive_path)
    if actual_md5 != HASYV2_ARCHIVE_MD5:
        raise DatasetFoundationError(
            f"HASYv2 archive MD5 mismatch: expected {HASYV2_ARCHIVE_MD5}, received {actual_md5}; "
            f"archive retained at {archive_path}"
        )
    archive_sha256 = _sha256(archive_path)
    dataset_root = _safe_extract_tar(archive_path, extracted_path)
    return {
        "status": "downloaded_and_verified",
        "dataset_root": str(dataset_root),
        "archive_path": str(archive_path),
        "archive_md5": actual_md5,
        "archive_sha256": archive_sha256,
        "expected_archive_md5": HASYV2_ARCHIVE_MD5,
        "source_url": HASYV2_DOWNLOAD_URL,
        "license_id": HASYV2_LICENSE,
        "note": "Published upstream test fold is preserved. Review and comply with ODbL attribution/share-alike requirements.",
    }

def import_hasyv2_fold(
    source_root: str | Path,
    output_root: str | Path,
    *,
    fold: int = 1,
    validation_ratio: float = 0.1,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Import one official HASYv2 classification fold.

    The published fold test set stays untouched. Validation is selected only
    from the published train set, keeping writer/user groups intact.
    """
    source = Path(source_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"HASYv2 extracted source directory not found: {source}")
    if isinstance(fold, bool) or not isinstance(fold, int) or not 1 <= fold <= 10:
        raise DatasetFoundationError("HASYv2 fold must be an integer from 1 through 10")
    if not 0.0 < validation_ratio < 0.5:
        raise DatasetFoundationError("validation_ratio must be greater than 0 and less than 0.5")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing dataset output: {output}")
    fold_root = source / "classification-task" / f"fold-{fold}"
    train_rows = _read_classification_csv(fold_root / "train.csv", source)
    test_rows = _read_classification_csv(fold_root / "test.csv", source)

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        groups[row["user_id"]].append(row)
    group_ids = sorted(groups)
    if len(group_ids) < 2:
        raise DatasetFoundationError(
            "HASYv2 fold needs at least two distinct training user_id groups to create a leakage-aware validation split"
        )
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    desired_validation_samples = max(1, round(len(train_rows) * validation_ratio))
    validation_users: set[str] = set()
    selected = 0
    for group_id in group_ids:
        if len(validation_users) >= len(group_ids) - 1:
            break
        if selected >= desired_validation_samples and validation_users:
            break
        validation_users.add(group_id)
        selected += len(groups[group_id])
    validation_rows = [row for row in train_rows if row["user_id"] in validation_users]
    final_train_rows = [row for row in train_rows if row["user_id"] not in validation_users]
    if not final_train_rows or not validation_rows:
        raise DatasetFoundationError("Could not create non-empty HASYv2 train and validation splits")

    class_ids = sorted({row["symbol_id"] for row in train_rows + test_rows})
    class_to_index = {symbol_id: index for index, symbol_id in enumerate(class_ids)}
    labels: dict[int, str] = {}
    for row in train_rows + test_rows:
        if row["latex"]:
            prior = labels.get(row["symbol_id"])
            if prior and prior != row["latex"]:
                raise DatasetFoundationError(f"HASYv2 symbol_id {row['symbol_id']} has conflicting LaTeX labels")
            labels[row["symbol_id"]] = row["latex"]

    output.mkdir(parents=True, exist_ok=False)
    manifest_dir = output / "manifests"
    image_dir = output / "raw" / "images"
    metadata_dir = output / "metadata"
    manifest_dir.mkdir(parents=True)
    image_dir.mkdir(parents=True)
    split_rows = {"train": final_train_rows, "validation": validation_rows, "test": test_rows}
    source_csv_hashes = {
        "train": train_rows[0]["original_csv_sha256"],
        "test": test_rows[0]["original_csv_sha256"],
    }
    archive_candidates = [source.parent / "HASYv2.tar.bz2", source / "HASYv2.tar.bz2"]
    source_archive = next((path for path in archive_candidates if path.is_file()), None)
    source_archive_sha256 = _sha256(source_archive) if source_archive else None
    split_counts: dict[str, dict[str, int]] = {}
    seen_hashes: dict[str, tuple[str, int, str]] = {}
    duplicates_within_split = 0
    train_test_user_overlap = sorted(
        {row["user_id"] for row in train_rows}.intersection({row["user_id"] for row in test_rows})
    )
    present_class_ids = {
        split: {row["symbol_id"] for row in rows}
        for split, rows in split_rows.items()
    }

    try:
        for split, rows in split_rows.items():
            counts: Counter[str] = Counter()
            manifest_path = manifest_dir / f"{split}.jsonl"
            with manifest_path.open("w", encoding="utf-8") as manifest:
                for output_index, row in enumerate(rows):
                    digest = _sha256(row["source_path"])
                    previous = seen_hashes.get(digest)
                    class_index = class_to_index[row["symbol_id"]]
                    if previous:
                        previous_split, previous_class, previous_sample = previous
                        if previous_class != class_index:
                            raise DatasetFoundationError(
                                f"Identical image bytes have conflicting HASY labels: {previous_sample} vs {row['source_path']}"
                            )
                        if previous_split != split:
                            raise DatasetFoundationError(
                                f"Exact image duplicate crosses HASYv2 splits {previous_split}/{split}: {row['source_path']}"
                            )
                        duplicates_within_split += 1
                    else:
                        seen_hashes[digest] = (split, class_index, str(row["source_path"]))
                    sample_id = f"hasyv2_f{fold}_{split}_{output_index:08d}"
                    suffix = row["source_path"].suffix.lower() or ".png"
                    relative_image = Path("raw") / "images" / split / f"{class_index:04d}" / f"{sample_id}{suffix}"
                    destination = output / relative_image
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(row["source_path"], destination)
                    class_label = labels.get(row["symbol_id"], f"symbol_{row['symbol_id']}")
                    record = {
                        "sample_id": sample_id,
                        "source_dataset": "HASYv2",
                        "source_version": "v2",
                        "source_url": HASYV2_SOURCE_URL,
                        "source_split": "test" if split == "test" else "train",
                        "split": split,
                        "source_group": row["user_id"],
                        "visual_domain": "handwritten_math_and_symbols",
                        "class_index": class_index,
                        "class_label": class_label,
                        "symbol_id": row["symbol_id"],
                        "latex": row["latex"],
                        "image_path": relative_image.as_posix(),
                        "image_width": row["width"],
                        "image_height": row["height"],
                        "image_sha256": digest,
                        "source_relative_path": row["source_relative_path"],
                        "source_csv": row["original_csv"],
                        "source_csv_sha256": row["original_csv_sha256"],
                        "source_csv_line": row["original_csv_line"],
                    }
                    manifest.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts[class_label] += 1
            split_counts[split] = dict(sorted(counts.items()))

        rights_note = (
            "The HASYv2 dataset paper describes the dataset as published under ODbL. "
            "Review the current Zenodo record and comply with attribution and share-alike obligations."
        )
        dataset_card = {
            "dataset_id": "hasyv2",
            "dataset_name": "HASYv2 Handwritten Symbol Database",
            "source_version": "v2",
            "source_url": HASYV2_SOURCE_URL,
            "license_id": HASYV2_LICENSE,
            "rights_status": "license_declared",
            "rights_note": rights_note,
            "rights_verification_note": "License metadata records the published dataset terms; this tool does not provide legal advice or independently verify compliance.",
            "training_use_status": "eligible_subject_to_ODbL_terms_and_compliance",
            "visual_domain": "handwritten_math_and_symbols",
            "official_fold": fold,
            "source_archive_sha256": source_archive_sha256,
            "source_csv_sha256": source_csv_hashes,
            "official_test_split_preserved": True,
            "validation_split_policy": "deterministic user_id-group holdout from official train fold; no writer/user group is divided between train and validation",
        }
        class_mapping = {
            "dataset_id": "hasyv2",
            "mapping_policy": "ascending original symbol_id; original id is preserved in every sample record",
            "classes": [
                {"class_index": class_to_index[symbol_id], "symbol_id": symbol_id,
                 "class_label": labels.get(symbol_id, f"symbol_{symbol_id}"), "latex": labels.get(symbol_id)}
                for symbol_id in class_ids
            ],
        }
        report = {
            "dataset_id": "hasyv2",
            "source_version": "v2",
            "official_fold": fold,
            "source_archive_sha256": source_archive_sha256,
            "source_csv_sha256": source_csv_hashes,
            "total_samples": sum(len(rows) for rows in split_rows.values()),
            "class_count": len(class_ids),
            "class_counts": split_counts,
            "split_sample_counts": {name: len(rows) for name, rows in split_rows.items()},
            "actual_validation_ratio_of_official_train": len(validation_rows) / len(train_rows),
            "class_presence_gaps": {
                split: [labels.get(symbol_id, f"symbol_{symbol_id}") for symbol_id in class_ids
                        if symbol_id not in present_class_ids[split]]
                for split in split_rows
            },
            "train_validation_group_overlap": 0,
            "official_train_test_user_overlap_count": len(train_test_user_overlap),
            "official_train_test_user_overlap_sample": train_test_user_overlap[:20],
            "exact_duplicate_within_split": duplicates_within_split,
            "exact_duplicate_across_splits": 0,
            "synthetic_samples_created": 0,
            "images_copied_without_pixel_transformation": True,
            "technical_integrity": "passed",
            "rights_status": "license_declared",
            "license_id": HASYV2_LICENSE,
            "training_use_status": "eligible_subject_to_ODbL_terms_and_compliance",
        }
        _write_json(metadata_dir / "class_mapping.json", class_mapping)
        _write_json(metadata_dir / "dataset_card.json", dataset_card)
        _write_json(metadata_dir / "dataset_report.json", report)
        return report
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise


__all__ = ["HASYV2_ARCHIVE_MD5", "HASYV2_DOWNLOAD_URL", "HASYV2_LICENSE", "HASYV2_SOURCE_URL", "download_hasyv2", "import_hasyv2_fold"]
