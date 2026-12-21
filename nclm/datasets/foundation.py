"""LV1 dataset import and integrity-audit foundation.

The foundation preserves pre-existing source splits and original files. It does
not synthesize training samples or silently assign legal permissions.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_ALLOWED_RIGHTS = {
    "license_declared",
    "permission_confirmed_by_operator",
    "restricted_noncommercial",
    "review_required",
    "unknown",
}
_SPLITS = ("train", "validation", "test")


class DatasetFoundationError(ValueError):
    """Raised when an existing dataset cannot be imported safely."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _safe_source_file(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise DatasetFoundationError(f"Manifest image_path escapes dataset root: {relative!r}") from exc
    if not candidate.is_file():
        raise DatasetFoundationError(f"Manifest image file does not exist: {relative!r}")
    return candidate


def _training_use_status(rights_status: str, license_id: str | None) -> str:
    if rights_status == "license_declared" and license_id:
        return "eligible_subject_to_license_terms_and_compliance"
    if rights_status == "permission_confirmed_by_operator":
        return "operator_recorded_permission_basis_not_independently_verified"
    if rights_status == "restricted_noncommercial":
        return "noncommercial_research_only_subject_to_provider_terms"
    return "blocked_pending_rights_review"


def import_imagefolder_dataset(
    source_root: str | Path,
    output_root: str | Path,
    *,
    dataset_id: str,
    source_version: str,
    source_url: str,
    license_id: str | None,
    rights_status: str,
    rights_note: str,
    visual_domain: str = "handwritten_isolated_characters",
) -> dict[str, Any]:
    """Import an already split ImageFolder dataset without generating samples.

    Expected input layout: train/<class>/*, validation/<class>/*,
    test/<class>/*. The original images are copied byte-for-byte into the
    output tree; resizing/normalization belongs to a later model pipeline.
    """
    source = Path(source_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"ImageFolder source directory not found: {source}")
    if source == output or source in output.parents or output in source.parents:
        raise DatasetFoundationError("Source and output roots must be separate, non-overlapping directories")
    if (output / "manifests").exists() or (output / "metadata" / "dataset_card.json").exists():
        raise FileExistsError(f"Refusing to overwrite an existing dataset import: {output}")
    if rights_status not in _ALLOWED_RIGHTS:
        raise DatasetFoundationError(f"rights_status must be one of: {', '.join(sorted(_ALLOWED_RIGHTS))}")
    if len(dataset_id.strip()) < 2 or len(source_version.strip()) < 1 or not source_url.strip():
        raise DatasetFoundationError("dataset_id, source_version and source_url are required")
    if len(rights_note.strip()) < 12:
        raise DatasetFoundationError("rights_note is required (at least 12 characters); record the source terms reviewed")
    if rights_status == "license_declared" and not (license_id or "").strip():
        raise DatasetFoundationError("license_id is required when rights_status=license_declared")

    split_roots: dict[str, Path] = {}
    class_names: set[str] = set()
    for split in _SPLITS:
        split_root = source / split
        if not split_root.is_dir():
            raise DatasetFoundationError(f"Required source split directory is missing: {split_root}")
        split_roots[split] = split_root
        class_names.update(child.name for child in split_root.iterdir() if child.is_dir())
    class_names_sorted = sorted(class_names, key=lambda value: (value.casefold(), value))
    if not class_names_sorted:
        raise DatasetFoundationError("No class directories were found below the split directories")
    class_to_index = {name: index for index, name in enumerate(class_names_sorted)}

    output.mkdir(parents=True, exist_ok=False)
    manifest_dir = output / "manifests"
    image_dir = output / "raw" / "images"
    metadata_dir = output / "metadata"
    manifest_dir.mkdir(parents=True)
    image_dir.mkdir(parents=True)
    split_counts: dict[str, dict[str, int]] = {}
    global_sample_ids: set[str] = set()
    image_hash_locations: dict[str, tuple[str, str, str]] = {}
    duplicate_within_split = 0
    total_samples = 0

    try:
        for split in _SPLITS:
            counts: Counter[str] = Counter()
            manifest_path = manifest_dir / f"{split}.jsonl"
            copied_index = 0
            with manifest_path.open("w", encoding="utf-8") as manifest:
                for class_name in class_names_sorted:
                    class_dir = split_roots[split] / class_name
                    if not class_dir.is_dir():
                        continue
                    for source_file in sorted(class_dir.rglob("*")):
                        if not source_file.is_file() or source_file.suffix.lower() not in _IMAGE_SUFFIXES:
                            continue
                        try:
                            source_file.resolve().relative_to(source.resolve())
                        except ValueError as exc:
                            raise DatasetFoundationError(
                                f"ImageFolder contains a path outside its source root: {source_file}"
                            ) from exc
                        try:
                            with Image.open(source_file) as opened:
                                opened.verify()
                            with Image.open(source_file) as opened:
                                width, height = opened.size
                                if width <= 0 or height <= 0:
                                    raise DatasetFoundationError(f"Invalid image dimensions: {source_file}")
                        except (OSError, UnidentifiedImageError) as exc:
                            raise DatasetFoundationError(f"Unreadable image: {source_file}: {exc}") from exc
                        digest = sha256_file(source_file)
                        previous = image_hash_locations.get(digest)
                        if previous:
                            prior_split, prior_class, prior_sample = previous
                            if prior_class != class_name:
                                raise DatasetFoundationError(
                                    f"Identical image bytes have conflicting labels: {prior_sample} vs {source_file}"
                                )
                            if prior_split != split:
                                raise DatasetFoundationError(
                                    f"Exact duplicate crosses data splits ({prior_split}/{split}): {source_file}"
                                )
                            duplicate_within_split += 1
                        else:
                            image_hash_locations[digest] = (split, class_name, str(source_file))

                        sample_id = f"{dataset_id}_{split}_{copied_index:08d}"
                        if sample_id in global_sample_ids:
                            raise DatasetFoundationError(f"Duplicate sample_id generated: {sample_id}")
                        global_sample_ids.add(sample_id)
                        suffix = source_file.suffix.lower()
                        relative_image = Path("raw") / "images" / split / f"{class_to_index[class_name]:04d}" / f"{sample_id}{suffix}"
                        destination = output / relative_image
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source_file, destination)
                        record = {
                            "sample_id": sample_id,
                            "source_dataset": dataset_id,
                            "source_version": source_version,
                            "source_url": source_url,
                            "source_split": split,
                            "split": split,
                            "visual_domain": visual_domain,
                            "class_index": class_to_index[class_name],
                            "class_label": class_name,
                            "character": class_name if len(class_name) == 1 else None,
                            "image_path": relative_image.as_posix(),
                            "image_width": width,
                            "image_height": height,
                            "image_sha256": digest,
                            "source_relative_path": source_file.relative_to(source).as_posix(),
                        }
                        manifest.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                        counts[class_name] += 1
                        copied_index += 1
                        total_samples += 1
            if not counts:
                raise DatasetFoundationError(f"Source split {split!r} contains no supported image files")
            split_counts[split] = dict(counts)

        class_mapping = {
            "dataset_id": dataset_id,
            "mapping_policy": "class folder names sorted by casefold then original string; no Unicode normalization",
            "classes": [
                {"class_index": index, "class_label": name, "character": name if len(name) == 1 else None}
                for name, index in class_to_index.items()
            ],
        }
        training_use = _training_use_status(rights_status, license_id)
        card = {
            "dataset_id": dataset_id,
            "dataset_name": dataset_id,
            "source_version": source_version,
            "source_url": source_url,
            "source_format": "ImageFolder (pre-existing train/validation/test splits)",
            "license_id": license_id,
            "rights_status": rights_status,
            "rights_note": rights_note.strip(),
            "rights_verification_note": "This metadata is an operator record; NCLM does not independently verify legal permissions.",
            "training_use_status": training_use,
            "visual_domain": visual_domain,
            "created_by": "NCLM v0.5.0 dataset foundation importer",
        }
        report = {
            "dataset_id": dataset_id,
            "source_version": source_version,
            "total_samples": total_samples,
            "class_count": len(class_names_sorted),
            "class_labels": class_names_sorted,
            "split_counts": split_counts,
            "duplicate_exact_within_split": duplicate_within_split,
            "duplicate_exact_across_splits": 0,
            "images_copied_without_pixel_transformation": True,
            "synthetic_samples_created": 0,
            "technical_integrity": "passed",
            "training_use_status": training_use,
            "rights_status": rights_status,
        }
        _write_json(metadata_dir / "class_mapping.json", class_mapping)
        _write_json(metadata_dir / "dataset_card.json", card)
        _write_json(metadata_dir / "dataset_report.json", report)
        return report
    except Exception:
        # Do not leave a partially imported dataset looking complete.
        shutil.rmtree(output, ignore_errors=True)
        raise


def _manifest_image_hash(root: Path, record: dict, cache: dict[Path, Any]) -> str:
    import numpy as np

    provided = record.get("image_sha256")
    relative = record.get("image_path")
    if not isinstance(relative, str) or not relative:
        raise DatasetFoundationError("record is missing image_path")
    path = _safe_source_file(root, relative)
    if path.suffix.lower() == ".npy":
        if "image_index" not in record:
            raise DatasetFoundationError(f"NPY-backed record has no image_index: {relative}")
        array = cache.get(path)
        if array is None:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            cache[path] = array
        index = record["image_index"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(array):
            raise DatasetFoundationError(f"image_index is out of range for {relative}: {index}")
        actual = hashlib.sha256(np.ascontiguousarray(array[index]).tobytes()).hexdigest()
    else:
        actual = sha256_file(path)
    if provided is not None:
        if not isinstance(provided, str) or len(provided) != 64:
            raise DatasetFoundationError(f"invalid image_sha256 format for {relative}")
        if provided.lower() != actual:
            raise DatasetFoundationError(f"image_sha256 does not match source bytes for {relative}")
    return actual


def audit_dataset(root: str | Path, *, hash_images: bool = False, write_report: bool = True) -> dict[str, Any]:
    """Validate manifests, references, labels, split separation and optional pixel duplicates."""
    import hashlib
    import numpy as np

    dataset_root = Path(root).expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    manifest_dir = dataset_root / "manifests"
    if not manifest_dir.is_dir():
        raise DatasetFoundationError(f"Dataset manifests directory is missing: {manifest_dir}")
    card_path = dataset_root / "metadata" / "dataset_card.json"
    report_path = dataset_root / "metadata" / "dataset_report.json"
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else {}
    legacy_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    errors: list[str] = []
    warnings: list[str] = []
    split_counts: dict[str, dict[str, int]] = {}
    seen_sample_ids: set[str] = set()
    class_to_label: dict[int, str] = {}
    label_to_class: dict[str, int] = {}
    cross_split_hashes: dict[str, tuple[str, str]] = {}
    image_cache: dict[Path, Any] = {}
    manifest_files = sorted(manifest_dir.glob("*.jsonl"))
    if not manifest_files:
        raise DatasetFoundationError(f"No JSONL manifests found in {manifest_dir}")
    total_records = 0
    duplicate_within_split = 0

    for manifest_path in manifest_files:
        split_name = manifest_path.stem
        if split_name not in {*_SPLITS, "train_only"}:
            warnings.append(f"Unrecognized manifest split filename: {manifest_path.name}")
        counts: Counter[str] = Counter()
        local_hashes: set[str] = set()
        with manifest_path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                total_records += 1
                location = f"{manifest_path.name}:{line_number}"
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise DatasetFoundationError("manifest row must be a JSON object")
                    required = ("sample_id", "source_dataset", "split", "class_index", "image_path")
                    missing = [key for key in required if key not in record]
                    if missing:
                        raise DatasetFoundationError(f"missing required fields: {missing}")
                    sample_id = str(record["sample_id"])
                    if not sample_id or sample_id in seen_sample_ids:
                        raise DatasetFoundationError(f"missing or duplicate sample_id: {sample_id!r}")
                    seen_sample_ids.add(sample_id)
                    record_split = str(record["split"])
                    acceptable = {split_name}
                    if split_name == "train" and record_split == "train_only":
                        acceptable.add("train_only")
                    if record_split not in acceptable:
                        raise DatasetFoundationError(
                            f"record split {record_split!r} does not match manifest {split_name!r}"
                        )
                    class_index = record["class_index"]
                    if isinstance(class_index, bool) or not isinstance(class_index, int) or class_index < 0:
                        raise DatasetFoundationError(f"invalid class_index: {class_index!r}")
                    class_label = str(record.get("class_label", record.get("character", record.get("label", ""))))
                    if not class_label:
                        raise DatasetFoundationError("record requires class_label, character or label")
                    if class_index in class_to_label and class_to_label[class_index] != class_label:
                        raise DatasetFoundationError(f"class_index {class_index} maps to multiple labels")
                    if class_label in label_to_class and label_to_class[class_label] != class_index:
                        raise DatasetFoundationError(f"class label {class_label!r} maps to multiple class indices")
                    class_to_label[class_index] = class_label
                    label_to_class[class_label] = class_index
                    relative_path = str(record["image_path"])
                    image_path = _safe_source_file(dataset_root, relative_path)
                    if image_path.suffix.lower() == ".npy":
                        if "image_index" not in record:
                            raise DatasetFoundationError(f"NPY shard entry lacks image_index: {relative_path}")
                        array = image_cache.get(image_path)
                        if array is None:
                            array = np.load(image_path, mmap_mode="r", allow_pickle=False)
                            image_cache[image_path] = array
                        if array.ndim not in (3, 4) or array.dtype != np.uint8:
                            raise DatasetFoundationError(
                                f"NPY image shard must be uint8 with rank 3 or 4: {relative_path}"
                            )
                        if any(dimension <= 0 for dimension in array.shape[1:]):
                            raise DatasetFoundationError(f"NPY image shard has an empty image dimension: {relative_path}")
                        index = record["image_index"]
                        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(array):
                            raise DatasetFoundationError(f"image_index out of range: {relative_path}[{index}]")
                    else:
                        with Image.open(image_path) as opened:
                            opened.verify()
                    counts[class_label] += 1
                    if hash_images:
                        digest = _manifest_image_hash(dataset_root, record, image_cache)
                        previous = cross_split_hashes.get(digest)
                        if previous and previous[0] != split_name:
                            raise DatasetFoundationError(
                                f"exact duplicate appears in splits {previous[0]!r} and {split_name!r}"
                            )
                        if digest in local_hashes:
                            duplicate_within_split += 1
                        else:
                            local_hashes.add(digest)
                            cross_split_hashes[digest] = (split_name, sample_id)
                except (json.JSONDecodeError, OSError, ValueError, TypeError, KeyError, DatasetFoundationError) as exc:
                    errors.append(f"{location}: {exc}")
        split_counts[split_name] = dict(sorted(counts.items()))

    if "train" not in split_counts and "train_only" not in split_counts:
        errors.append("training manifest is missing")
    if "validation" not in split_counts:
        warnings.append("validation split is not present; this may be a training-only auxiliary dataset")
    if "test" not in split_counts:
        warnings.append("test split is not present; keep this dataset training-only unless an approved held-out split is supplied")
    if len(class_to_label) == 0:
        errors.append("no valid class labels found")
    if not (card.get("source_url") or legacy_report.get("source_url")):
        warnings.append("dataset source_url is not recorded in dataset_card.json or dataset_report.json")
    rights_status = str(card.get("rights_status", "unknown"))
    legacy_license_note = str(legacy_report.get("licensing_status", legacy_report.get("license_status", ""))).lower()
    if rights_status == "unknown" and any(term in legacy_license_note for term in ("not asserted", "not verified", "review")):
        rights_status = "review_required"
    license_id = card.get("license_id")
    training_use_status = _training_use_status(rights_status, license_id)
    report = {
        "dataset_root": str(dataset_root),
        "dataset_id": card.get("dataset_id") or card.get("dataset") or "unspecified",
        "total_samples": total_records,
        "class_count": len(class_to_label),
        "class_mapping": {str(key): value for key, value in sorted(class_to_label.items())},
        "split_counts": split_counts,
        "exact_duplicate_check": "performed" if hash_images else "not_performed_use_--hash-images",
        "exact_duplicate_within_split": duplicate_within_split if hash_images else None,
        "exact_duplicate_across_splits": 0 if hash_images and not errors else None,
        "rights_status": rights_status,
        "license_id": license_id,
        "training_use_status": training_use_status,
        "technical_integrity": "passed" if not errors else "failed",
        "errors": errors,
        "warnings": warnings,
    }
    if write_report:
        _write_json(dataset_root / "metadata" / "foundation_audit.json", report)
    return report


__all__ = ["DatasetFoundationError", "audit_dataset", "import_imagefolder_dataset", "sha256_file"]
