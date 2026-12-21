"""EMNIST ByClass acquisition, preparation, manifests, and inspection.

The downloader uses NIST's published binary archive and README. The code keeps
all original source labels and split indices; the ByClass numeric digits are
excluded only when constructing this phase's 52-letter view.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from nclm.observability.progress import report_progress

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATASET_VERSION = "EMNIST_ByClass_NIST_binary"
SOURCE_DATASET = "EMNIST_ByClass"
NIST_ARCHIVE_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
NIST_README_URL = "https://biometrics.nist.gov/cs_links/EMNIST/Readme.txt"
CLASS_CHARS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
CLASS_LABELS = tuple(
    [f"uppercase_{c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    + [f"lowercase_{c}" for c in "abcdefghijklmnopqrstuvwxyz"]
)
DEFAULT_ROOT = Path("datasets/stage1_phase1_1_visual_alphabet")


class VisualAlphabetDataError(ValueError):
    """Invalid or incomplete visual alphabet dataset."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _download_resumable(url: str, destination: Path, *, retries: int = 4) -> None:
    """Download with a partial-file checkpoint, HTTP Range resume, and retries."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        download_started = time.time()
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"User-Agent": "NCLM-Phase1.1-dataset-preparer/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                status = getattr(response, "status", 200)
                append = offset > 0 and status == 206
                if offset > 0 and not append:
                    offset = 0
                mode = "ab" if append else "wb"
                total_header = response.headers.get("Content-Length")
                total_size = (int(total_header) + offset) if total_header and total_header.isdigit() else None
                transferred = offset
                next_report = transferred + 8 * 1024 * 1024
                with partial.open(mode) as output:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        transferred += len(block)
                        if transferred >= next_report:
                            if total_size:
                                report_progress(
                                    f"download/{destination.name}", transferred, total_size,
                                    started_at=download_started,
                                    detail=f"{transferred / (1024 * 1024):.1f}/{total_size / (1024 * 1024):.1f} MiB",
                                )
                            else:
                                print(
                                    f"[download/{destination.name}] {transferred / (1024 * 1024):.1f} MiB received",
                                    flush=True,
                                )
                            next_report = transferred + 8 * 1024 * 1024
                    output.flush()
                    os.fsync(output.fileno())
            if partial.stat().st_size == 0:
                raise OSError("server returned an empty response")
            partial.replace(destination)
            print(
                f"[download/{destination.name}] Complete | size={destination.stat().st_size / (1024 * 1024):.1f} MiB "
                f"| elapsed={time.time() - download_started:.1f}s",
                flush=True,
            )
            return
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 12))
    raise VisualAlphabetDataError(
        f"Could not download {url} after {retries} attempts; partial data remains at "
        f"{partial}: {last_error}"
    )


def _parse_mapping_text(text: str) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "%")):
            continue
        numbers = re.findall(r"(?<!\w)\d+(?!\w)", stripped)
        if len(numbers) >= 2:
            try:
                label, codepoint = int(numbers[0]), int(numbers[1])
            except ValueError:
                continue
            if 0 <= label < 62 and 0 <= codepoint <= 0x10FFFF:
                mapping[label] = codepoint
    if len(mapping) == 62 and set(mapping) == set(range(62)):
        return mapping
    raise VisualAlphabetDataError("EMNIST mapping text did not contain all 62 label/codepoint pairs")


def _canonical_byclass_mapping() -> dict[int, int]:
    """Published EMNIST ByClass label convention: digits, A-Z, then a-z."""
    return {index: ord(character) for index, character in enumerate("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")}


def _mapping_payload(mapping: dict[int, int], mapping_source: str) -> dict[str, Any]:
    decoded = {label: chr(codepoint) for label, codepoint in mapping.items()}
    expected = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    if "".join(decoded[index] for index in range(62)) != expected:
        raise VisualAlphabetDataError(
            "EMNIST ByClass mapping does not match the expected digit/uppercase/lowercase ordering"
        )
    return {
        "dataset": SOURCE_DATASET,
        "dataset_version": DATASET_VERSION,
        "mapping_source": mapping_source,
        "mapping_note": "Original EMNIST ByClass labels are preserved; phase class_index is a separate 0-51 view.",
        "emnist_byclass_label_to_character": {str(k): decoded[k] for k in range(62)},
        "emnist_byclass_label_to_ascii": {str(k): int(mapping[k]) for k in range(62)},
        "classes": [
            {
                "class_index": idx,
                "character": character,
                "class_label": CLASS_LABELS[idx],
                "character_case": "uppercase" if idx < 26 else "lowercase",
                "alphabet_position": idx % 26 + 1,
            }
            for idx, character in enumerate(CLASS_CHARS)
        ],
    }


def download_emnist(root: str | Path = DEFAULT_ROOT, *, retries: int = 4) -> dict[str, Any]:
    """Download NIST's official EMNIST binary archive and README; extract ByClass files."""
    root = Path(root)
    raw = root / "raw"
    metadata = root / "metadata"
    raw.mkdir(parents=True, exist_ok=True)
    archive_path = raw / "emnist-gzip.zip"
    readme_path = raw / "NIST-EMNIST-Readme.txt"

    print(f"[download] Dataset root: {root.resolve()}", flush=True)
    if not archive_path.is_file():
        print(f"[download] Starting official NIST EMNIST archive download: {NIST_ARCHIVE_URL}", flush=True)
        _download_resumable(NIST_ARCHIVE_URL, archive_path, retries=retries)
    else:
        print(f"[download] Archive already present: {archive_path}", flush=True)
    if not readme_path.is_file():
        print(f"[download] Starting official NIST README download: {NIST_README_URL}", flush=True)
        _download_resumable(NIST_README_URL, readme_path, retries=retries)

    try:
        print("[download] Validating archive and locating the four ByClass IDX files...", flush=True)
        with zipfile.ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise VisualAlphabetDataError(f"NIST archive has a corrupt member: {bad_member}")
            members = archive.namelist()
            wanted = {
                "emnist-byclass-train-images-idx3-ubyte.gz": "emnist-byclass-train-images-idx3-ubyte.gz",
                "emnist-byclass-train-labels-idx1-ubyte.gz": "emnist-byclass-train-labels-idx1-ubyte.gz",
                "emnist-byclass-test-images-idx3-ubyte.gz": "emnist-byclass-test-images-idx3-ubyte.gz",
                "emnist-byclass-test-labels-idx1-ubyte.gz": "emnist-byclass-test-labels-idx1-ubyte.gz",
            }
            normalized = {PurePosixPath(name).name.lower(): name for name in members}
            for basename, output_name in wanted.items():
                member = normalized.get(basename)
                if member is None:
                    raise VisualAlphabetDataError(f"NIST archive is missing {basename}")
                target = raw / output_name
                if not target.is_file():
                    print(f"[download] Extracting {output_name}...", flush=True)
                    partial_target = target.with_suffix(target.suffix + ".part")
                    with archive.open(member) as source, partial_target.open("wb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                        output.flush()
                        os.fsync(output.fileno())
                    # Publish extracted members atomically so an interrupted
                    # extraction cannot be mistaken for a complete gzip file.
                    partial_target.replace(target)
                else:
                    print(f"[download] Already extracted: {output_name}", flush=True)

            mapping_member = next((name for name in members if PurePosixPath(name).name.lower() in {
                "emnist-byclass-mapping.txt", "byclass-mapping.txt", "mapping.txt"
            }), None)
            mapping_source = "NIST archive mapping member"
            mapping = None
            if mapping_member is not None:
                with archive.open(mapping_member) as stream:
                    mapping = _parse_mapping_text(stream.read().decode("utf-8", errors="strict"))
                (metadata / "emnist-byclass-mapping.txt").write_text(
                    "".join(f"{label} {mapping[label]}\n" for label in range(62)), encoding="utf-8"
                )
            else:
                # Some official archive variants contain only IDX gzip members.
                # If the official README contains an ASCII mapping table, prefer
                # it. Otherwise record the canonical, documented ByClass order
                # explicitly as a fallback instead of fabricating file provenance.
                readme_text = readme_path.read_text(encoding="utf-8", errors="replace")
                try:
                    mapping = _parse_mapping_text(readme_text)
                    mapping_source = "mapping table parsed from official NIST Readme.txt"
                except VisualAlphabetDataError:
                    mapping = _canonical_byclass_mapping()
                    mapping_source = "canonical EMNIST ByClass order fallback; no separate mapping table found in official archive/README"
                (metadata / "emnist-byclass-mapping.txt").write_text(
                    "".join(f"{label} {mapping[label]}\n" for label in range(62)), encoding="utf-8"
                )
    except zipfile.BadZipFile as exc:
        raise VisualAlphabetDataError(f"Downloaded NIST archive is not a valid ZIP: {exc}") from exc

    print("[download] Writing source metadata and class mapping...", flush=True)
    readme_text = readme_path.read_text(encoding="utf-8", errors="replace")
    _json_write(metadata / "class_mapping.json", _mapping_payload(mapping, mapping_source))
    _json_write(metadata / "source_acquisition.json", {
        "dataset": SOURCE_DATASET,
        "dataset_version": DATASET_VERSION,
        "source_url": NIST_ARCHIVE_URL,
        "readme_url": NIST_README_URL,
        "archive_sha256": _sha256_file(archive_path),
        "readme_sha256": _sha256_file(readme_path),
        "readme_contains_byclass_reference": "ByClass" in readme_text,
        "mapping_source": mapping_source,
        "license_status": "Not asserted: NIST landing page and Readme must be reviewed for applicable rights; no license is inferred.",
        "downloaded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    _json_write(metadata / "dataset_card.json", {
        "dataset_id": "emnist_byclass",
        "dataset_name": "EMNIST ByClass",
        "source_version": DATASET_VERSION,
        "source_url": NIST_ARCHIVE_URL,
        "readme_url": NIST_README_URL,
        "license_id": None,
        "rights_status": "review_required",
        "rights_note": "The NIST dataset landing page and README must be reviewed for applicable rights. This project does not infer a license from the host institution or download availability.",
        "rights_verification_note": "No license grant or redistribution permission is asserted by this project.",
        "visual_domain": "handwritten_isolated_characters",
    })
    print("[download] Complete. Raw ByClass files and source metadata are ready.", flush=True)
    return {
        "status": "downloaded",
        "root": str(root.resolve()),
        "archive": str(archive_path.resolve()),
        "readme": str(readme_path.resolve()),
        "mapping_source": mapping_source,
        "raw_files": [str((raw / name).resolve()) for name in wanted],
        "note": "No data sample counts are reported until IDX headers and labels are inspected during preparation.",
    }


def _load_mapping(path: Path) -> tuple[dict[int, str], dict[str, Any]]:
    mapping_path = path / "metadata" / "class_mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError("Class mapping is missing; run visual-alphabet download first")
    data = json.loads(mapping_path.read_text(encoding="utf-8"))
    raw = data.get("emnist_byclass_label_to_character", {})
    mapping = {int(label): str(char) for label, char in raw.items()}
    if len(mapping) != 62 or set(mapping) != set(range(62)):
        raise VisualAlphabetDataError("class_mapping.json must map all 62 original ByClass labels")
    if any(mapping[10 + i] != chr(ord("A") + i) for i in range(26)):
        raise VisualAlphabetDataError("ByClass uppercase label mapping is invalid")
    if any(mapping[36 + i] != chr(ord("a") + i) for i in range(26)):
        raise VisualAlphabetDataError("ByClass lowercase label mapping is invalid")
    return mapping, data


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as stream:
        header = stream.read(8)
        if len(header) != 8:
            raise VisualAlphabetDataError(f"Truncated IDX label header: {path}")
        magic, count = struct.unpack(">II", header)
        if magic != 2049:
            raise VisualAlphabetDataError(f"Invalid IDX label magic {magic} in {path}")
        raw = stream.read()
    labels = np.frombuffer(raw, dtype=np.uint8)
    if labels.size != count:
        raise VisualAlphabetDataError(f"IDX label count mismatch in {path}: header={count}, data={labels.size}")
    return labels.copy()


def _idx_image_header(path: Path) -> tuple[int, int, int]:
    with gzip.open(path, "rb") as stream:
        header = stream.read(16)
    if len(header) != 16:
        raise VisualAlphabetDataError(f"Truncated IDX image header: {path}")
    magic, count, rows, columns = struct.unpack(">IIII", header)
    if magic != 2051 or (rows, columns) != (28, 28):
        raise VisualAlphabetDataError(
            f"Invalid IDX image header in {path}: expected 28x28 EMNIST images, "
            f"got magic={magic}, rows={rows}, columns={columns}"
        )
    return count, rows, columns


def _iter_upright_idx_images(path: Path, *, chunk_size: int = 1024) -> Iterator[tuple[int, np.ndarray]]:
    count, rows, columns = _idx_image_header(path)
    with gzip.open(path, "rb") as stream:
        stream.seek(16)
        index = 0
        while index < count:
            take = min(chunk_size, count - index)
            expected = take * rows * columns
            raw = stream.read(expected)
            if len(raw) != expected:
                raise VisualAlphabetDataError(f"Truncated IDX image payload in {path} at image {index}")
            batch = np.frombuffer(raw, dtype=np.uint8).reshape(take, rows, columns)
            # EMNIST bytes are stored transposed; transpose each glyph to upright display orientation.
            yield index, np.transpose(batch, (0, 2, 1)).copy()
            index += take
        if stream.read(1):
            raise VisualAlphabetDataError(f"IDX image file contains extra bytes: {path}")


def _group_indices(value: int | list[int]) -> tuple[int, ...] | list[int]:
    """Return source indices while keeping singleton groups compact in RAM."""
    return (value,) if isinstance(value, int) else value


def _group_size(value: int | list[int]) -> int:
    return 1 if isinstance(value, int) else len(value)


def _image_hashes(path: Path, labels: np.ndarray, *, progress: bool = False) -> dict[bytes, int | list[int]]:
    # Most glyph hashes are unique. Store their source index directly instead
    # of allocating a Python list for every hash; only exact duplicates need a
    # list. This materially reduces peak memory on Android/Termux.
    groups: dict[bytes, int | list[int]] = {}
    seen = 0
    total_images = _idx_image_header(path)[0]
    started_at = time.time()
    next_report = 50000
    print(f"[prepare/hash] Scanning {path.name}: {total_images:,} images", flush=True)
    for start, images in _iter_upright_idx_images(path):
        for offset, image in enumerate(images):
            source_index = start + offset
            if 10 <= int(labels[source_index]) < 62:
                digest = hashlib.sha256(image.tobytes()).digest()
                previous = groups.get(digest)
                if previous is None:
                    groups[digest] = source_index
                elif isinstance(previous, int):
                    groups[digest] = [previous, source_index]
                else:
                    previous.append(source_index)
        seen = start + len(images)
        if progress and (seen >= next_report or seen >= total_images):
            report_progress(f"prepare/hash {path.name}", seen, total_images, started_at=started_at,
                            detail=f"{len(groups):,} unique image hashes")
            next_report = seen + 50000
    return groups


def _choose_validation_groups(
    groups: dict[bytes, int | list[int]],
    labels: np.ndarray,
    *,
    validation_ratio: float,
    seed: int,
) -> tuple[set[bytes], dict[int, int], dict[int, int]]:
    """Select whole exact-image groups while approximately stratifying labels.

    A pixel-identical image can occur under more than one original ByClass
    label (for example visually ambiguous upper/lower pairs). Such rows must
    stay in the same split to prevent leakage, but every original label remains
    represented in the resulting manifests.
    """
    class_histogram = np.zeros(62, dtype=np.int64)
    group_rows = list(groups.items())
    # Count only the rows represented in these groups: the caller may already
    # have removed any train rows whose pixel hash is present in official test.
    for _, group_value in group_rows:
        for source_index in _group_indices(group_value):
            class_histogram[int(labels[source_index])] += 1
    class_totals = {raw_label: int(class_histogram[raw_label]) for raw_label in range(10, 62)}

    targets: dict[int, int] = {}
    for raw_label in range(10, 62):
        total = class_totals[raw_label]
        if total < 2:
            raise VisualAlphabetDataError(
                f"Cannot create leakage-safe train/validation samples for ByClass label "
                f"{raw_label}: only {total} unique-image sample(s) remain after test deduplication"
            )
        targets[raw_label] = max(1, min(total - 1, int(round(total * validation_ratio))))

    rng = random.Random(seed)
    rng.shuffle(group_rows)
    # Smaller groups first limit overshoot when a pixel hash is shared by rows.
    group_rows.sort(key=lambda item: _group_size(item[1]))
    validation_counts: Counter[int] = Counter()
    selected: set[bytes] = set()
    for digest, group_value in group_rows:
        source_indices = _group_indices(group_value)
        if len(source_indices) == 1:
            source_index = source_indices[0]
            composition = {int(labels[source_index]): 1}
        else:
            composition = Counter(int(labels[index]) for index in source_indices)
        contributes_to_deficit = any(
            validation_counts[label] < targets[label] for label in composition
        )
        if not contributes_to_deficit:
            continue
        # Keep at least one training sample for each original label.
        if any(
            validation_counts[label] + amount > class_totals[label] - 1
            for label, amount in composition.items()
        ):
            continue
        selected.add(digest)
        validation_counts.update(composition)

    missing = [label for label in range(10, 62) if validation_counts[label] == 0]
    if missing:
        raise VisualAlphabetDataError(
            "Could not make a leakage-safe validation split containing all 52 labels; "
            f"unrepresented ByClass labels: {missing}. Exact duplicate groups cannot be split."
        )
    return selected, dict(class_totals), dict(validation_counts)


def _prepare_one_split(
    *, source_images: Path, labels: np.ndarray, selected_indices: np.ndarray,
    image_output: Path, label_output: Path, source_indices_output: Path,
    raw_to_output: np.ndarray,
    progress_label: str = "prepare/images",
) -> None:
    count, rows, columns = _idx_image_header(source_images)
    if labels.size != count:
        raise VisualAlphabetDataError(f"Image/label count mismatch for {source_images.name}")
    image_output.parent.mkdir(parents=True, exist_ok=True)
    image_mm = np.lib.format.open_memmap(image_output, mode="w+", dtype=np.uint8, shape=(len(selected_indices), rows, columns))
    label_values = labels[selected_indices]
    label_class_values = np.where(label_values < 36, label_values - 10, label_values - 36 + 26).astype(np.uint8)
    if np.any(label_class_values > 51):
        raise VisualAlphabetDataError("Unexpected non-letter label selected for visual alphabet split")
    np.save(label_output, label_class_values)
    np.save(source_indices_output, selected_indices.astype(np.int64))
    written = 0
    source_count = count
    started_at = time.time()
    next_report = max(1, source_count // 20)
    print(f"[{progress_label}] Writing {len(selected_indices):,} selected images from {source_count:,} source images...", flush=True)
    for start, images in _iter_upright_idx_images(source_images):
        end = start + len(images)
        local_output = raw_to_output[start:end]
        keep_offsets = np.flatnonzero(local_output >= 0)
        if keep_offsets.size:
            image_mm[local_output[keep_offsets]] = images[keep_offsets]
            written += int(keep_offsets.size)
        processed = min(end, source_count)
        if processed >= next_report or processed >= source_count:
            report_progress(progress_label, processed, source_count, started_at=started_at,
                            detail=f"{written:,} selected images written")
            next_report = processed + max(1, source_count // 20)
    image_mm.flush()
    del image_mm
    if written != len(selected_indices):
        raise VisualAlphabetDataError(f"Only wrote {written} of {len(selected_indices)} images in {image_output}")


def _write_manifest(
    path: Path, *, split: str, image_path: str, labels: np.ndarray,
    source_indices: np.ndarray, mapping: dict[int, str], original_source_split: str,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    total_records = len(labels)
    next_report = max(1, total_records // 10)
    print(f"[prepare/manifest] Writing {split} manifest ({total_records:,} records)...", flush=True)
    with path.open("w", encoding="utf-8") as stream:
        for output_index, (class_index, source_index) in enumerate(zip(labels, source_indices)):
            character = CLASS_CHARS[int(class_index)]
            raw_label = int(class_index) + 10 if int(class_index) < 26 else int(class_index) - 26 + 36
            if mapping.get(raw_label) != character:
                raise VisualAlphabetDataError(f"Class mapping mismatch for {character} / raw label {raw_label}")
            case = "uppercase" if character.isupper() else "lowercase"
            record = {
                "sample_id": f"visual_{split}_{character}_{source_index + 1:06d}",
                "image_path": image_path,
                "image_index": output_index,
                "character": character,
                "class_label": CLASS_LABELS[int(class_index)],
                "class_index": int(class_index),
                "character_case": case,
                "alphabet_position": int(class_index) % 26 + 1,
                "source_dataset": SOURCE_DATASET,
                "source_split": original_source_split,
                "split": split,
                "visual_domain": "handwritten",
                "image_width": 28,
                "image_height": 28,
                "dataset_version": DATASET_VERSION,
                "original_label": raw_label,
                "original_sample_index": int(source_index),
            }
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[character] += 1
            progress_index = output_index + 1
            if progress_index >= next_report or progress_index == total_records:
                report_progress(f"prepare/manifest {split}", progress_index, total_records,
                                started_at=started_at)
                next_report = progress_index + max(1, total_records // 10)
    return dict(counts)


def _preview_sheet(root: Path, examples_per_class: int = 4) -> Path:
    preview_dir = root / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    cell = 88
    columns = 8
    rows = math.ceil(52 / columns)
    canvas = Image.new("RGB", (columns * cell, rows * cell), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    manifests = [root / "manifests" / f"{split}.jsonl" for split in ("train", "validation", "test")]
    sample_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for manifest in manifests:
        if not manifest.is_file():
            continue
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                group = sample_by_class[record["character"]]
                if len(group) < examples_per_class:
                    group.append(record)
    for class_index, character in enumerate(CLASS_CHARS):
        x = (class_index % columns) * cell
        y = (class_index // columns) * cell
        draw.rectangle((x, y, x + cell - 1, y + cell - 1), outline=(180, 180, 180))
        draw.text((x + 4, y + 3), f"{character} ({CLASS_LABELS[class_index]})", fill="black", font=font)
        for sample_number, record in enumerate(sample_by_class.get(character, [])):
            data_path = root / record["image_path"]
            images = np.load(data_path, mmap_mode="r")
            image = Image.fromarray(np.asarray(images[int(record["image_index"])], dtype=np.uint8), mode="L")
            image.thumbnail((16, 16), Image.Resampling.NEAREST)
            tile_x = x + 5 + (sample_number % 4) * 19
            tile_y = y + 25 + (sample_number // 4) * 23
            canvas.paste(image.convert("RGB"), (tile_x, tile_y))
    destination = preview_dir / "alphabet_samples.png"
    canvas.save(destination)
    return destination


def prepare_emnist(
    root: str | Path = DEFAULT_ROOT,
    *, validation_ratio: float = 0.1,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Create a 52-class view, deterministic validation split and untouched ByClass test subset."""
    root = Path(root)
    raw = root / "raw"
    processed = root / "processed"
    manifests = root / "manifests"
    metadata = root / "metadata"
    for directory in (processed, manifests, metadata):
        directory.mkdir(parents=True, exist_ok=True)
    print(f"[prepare] Starting EMNIST ByClass preparation at {root.resolve()}", flush=True)
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1")
    mapping, mapping_data = _load_mapping(root)
    train_images = raw / "emnist-byclass-train-images-idx3-ubyte.gz"
    train_labels_path = raw / "emnist-byclass-train-labels-idx1-ubyte.gz"
    test_images = raw / "emnist-byclass-test-images-idx3-ubyte.gz"
    test_labels_path = raw / "emnist-byclass-test-labels-idx1-ubyte.gz"
    for file_path in (train_images, train_labels_path, test_images, test_labels_path):
        if not file_path.is_file():
            raise FileNotFoundError(f"Required raw EMNIST file is missing: {file_path}; run dataset download")

    print("[prepare] Reading and validating IDX headers and labels...", flush=True)
    train_labels = _read_idx_labels(train_labels_path)
    test_labels = _read_idx_labels(test_labels_path)
    if _idx_image_header(train_images)[0] != train_labels.size:
        raise VisualAlphabetDataError("EMNIST train images and labels have different counts")
    if _idx_image_header(test_images)[0] != test_labels.size:
        raise VisualAlphabetDataError("EMNIST test images and labels have different counts")
    if not set(np.unique(train_labels)).issubset(set(range(62))) or not set(np.unique(test_labels)).issubset(set(range(62))):
        raise VisualAlphabetDataError("EMNIST labels contain a value outside ByClass [0, 61]")

    print("Checking exact-image duplicates and building leakage-safe split groups...", flush=True)
    train_groups = _image_hashes(train_images, train_labels, progress=True)
    test_groups = _image_hashes(test_images, test_labels, progress=True)
    print("[prepare] Removing train/test duplicates and choosing a leakage-safe validation split...", flush=True)
    train_unique_hash_count = len(train_groups)
    test_unique_hash_count = len(test_groups)
    train_duplicate_extra_count = sum(_group_size(value) - 1 for value in train_groups.values())
    test_duplicate_extra_count = sum(_group_size(value) - 1 for value in test_groups.values())
    test_hashes = set(test_groups)
    test_selected = [
        index for value in test_groups.values() for index in _group_indices(value)
    ]
    del test_groups

    removed_train_due_test_duplicates = 0
    leakage_safe_train_groups: dict[bytes, int | list[int]] = {}
    for digest, group_value in train_groups.items():
        if digest in test_hashes:
            removed_train_due_test_duplicates += _group_size(group_value)
            continue
        leakage_safe_train_groups[digest] = group_value
    del train_groups
    del test_hashes
    validation_hashes, source_class_counts, validation_class_counts = _choose_validation_groups(
        leakage_safe_train_groups, train_labels, validation_ratio=validation_ratio, seed=seed
    )

    train_selected: list[int] = []
    validation_selected: list[int] = []
    for digest, group_value in leakage_safe_train_groups.items():
        destination = validation_selected if digest in validation_hashes else train_selected
        destination.extend(_group_indices(group_value))
    del leakage_safe_train_groups
    # Preserve source row ordering for stable sample identifiers and manifests.
    train_selected_a = np.asarray(sorted(train_selected), dtype=np.int64)
    validation_selected_a = np.asarray(sorted(validation_selected), dtype=np.int64)
    test_selected_a = np.asarray(sorted(test_selected), dtype=np.int64)

    split_specs = [
        ("train", train_images, train_labels, train_selected_a, "train"),
        ("validation", train_images, train_labels, validation_selected_a, "train"),
        ("test", test_images, test_labels, test_selected_a, "test"),
    ]
    split_counts: dict[str, dict[str, int]] = {}
    split_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    print("[prepare] Writing processed image arrays for train, validation and test...", flush=True)
    for split_name, source_image_path, labels, selected, source_split in split_specs:
        raw_to_output = np.full(labels.size, -1, dtype=np.int64)
        raw_to_output[selected] = np.arange(selected.size, dtype=np.int64)
        image_out = processed / f"{split_name}_images.npy"
        labels_out = processed / f"{split_name}_labels.npy"
        source_indices_out = processed / f"{split_name}_source_indices.npy"
        _prepare_one_split(
            source_images=source_image_path,
            labels=labels,
            selected_indices=selected,
            image_output=image_out,
            label_output=labels_out,
            source_indices_output=source_indices_out,
            raw_to_output=raw_to_output,
            progress_label=f"prepare/images {split_name}",
        )
        class_indices = np.where(labels[selected] < 36, labels[selected] - 10, labels[selected] - 36 + 26).astype(np.uint8)
        if np.any(class_indices > 51):
            raise VisualAlphabetDataError(f"Unexpected class index while preparing {split_name}")
        split_counts[split_name] = _write_manifest(
            manifests / f"{split_name}.jsonl",
            split=split_name,
            image_path=f"processed/{split_name}_images.npy",
            labels=class_indices,
            source_indices=selected,
            mapping=mapping,
            original_source_split=source_split,
        )
        split_arrays[split_name] = (class_indices, selected)

    empty_classes = {
        split: [CLASS_CHARS[i] for i, character in enumerate(CLASS_CHARS) if split_counts[split].get(character, 0) == 0]
        for split in ("train", "validation", "test")
    }
    if empty_classes["train"] or empty_classes["validation"] or empty_classes["test"]:
        raise VisualAlphabetDataError(f"One or more of the 52 classes is absent in a split: {empty_classes}")

    report = {
        "dataset": SOURCE_DATASET,
        "dataset_version": DATASET_VERSION,
        "source_url": NIST_ARCHIVE_URL,
        "visual_domain": "handwritten",
        "image_shape": [28, 28],
        "orientation": "upright; every original EMNIST image transposed once as required by EMNIST storage convention",
        "normalization_for_training": "float32 pixel / 255.0; dark ink=0, light background=1",
        "split_policy": {
            "train_source": "official ByClass train split, after deterministic validation allocation",
            "validation_source": "deterministic group-stratified holdout from official ByClass train split",
            "test_source": "official ByClass test split; never used for training or validation fitting",
            "validation_ratio_requested": validation_ratio,
            "seed": seed,
            "exact_duplicate_policy": "identical upright pixel hashes grouped into one split; train items identical to any official test image are excluded from train/validation",
        },
        "original_source_counts": {
            "train_all_labels": int(train_labels.size),
            "test_all_labels": int(test_labels.size),
            "train_letter_labels": int(np.isin(train_labels, np.arange(10, 62)).sum()),
            "test_letter_labels": int(np.isin(test_labels, np.arange(10, 62)).sum()),
        },
        "class_counts": split_counts,
        "class_count_by_split": {split: sum(counts.values()) for split, counts in split_counts.items()},
        "duplicate_analysis": {
            "unique_upright_letter_hashes_in_train_source": train_unique_hash_count,
            "unique_upright_letter_hashes_in_test_source": test_unique_hash_count,
            "train_source_samples_with_test_duplicate_hash_excluded": removed_train_due_test_duplicates,
            "train_source_duplicate_extra_samples": train_duplicate_extra_count,
            "source_class_counts_after_test_deduplication": {str(k): int(v) for k, v in sorted(source_class_counts.items())},
            "validation_class_counts_before_manifest_write": {str(k): int(v) for k, v in sorted(validation_class_counts.items())},
            "test_source_duplicate_extra_samples": test_duplicate_extra_count,
        },
        "corrupt_image_count": 0,
        "corrupt_image_note": "IDX payload, image count and dimensions are validated during streaming; preparation aborts on truncation or malformed headers.",
        "class_mapping_source": mapping_data.get("mapping_source"),
        "licensing_status": "Not asserted; consult NIST dataset README and obtain rights confirmation before redistribution or commercial use.",
    }
    _json_write(metadata / "class_counts.json", split_counts)
    _json_write(metadata / "dataset_report.json", report)
    print("[prepare] Generating alphabet preview sheet...", flush=True)
    preview_path = _preview_sheet(root)
    report["preview_path"] = str(preview_path.relative_to(root))
    _json_write(metadata / "dataset_report.json", report)
    print("[prepare] Complete. Manifests, arrays, class counts and preview are ready.", flush=True)
    return report


def inspect_dataset(root: str | Path = DEFAULT_ROOT) -> dict[str, Any]:
    root = Path(root)
    report_path = root / "metadata" / "dataset_report.json"
    if not report_path.is_file():
        raise FileNotFoundError("Dataset report not found; run visual-alphabet prepare first")
    print(f"[inspect] Validating prepared dataset at {root.resolve()}...", flush=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for split in ("train", "validation", "test"):
        print(f"[inspect] Checking {split} manifest...", flush=True)
        manifest = root / "manifests" / f"{split}.jsonl"
        if not manifest.is_file():
            raise VisualAlphabetDataError(f"Missing manifest: {manifest}")
        count = 0
        expected = int(report["class_count_by_split"][split])
        inspect_started = time.time()
        next_report = 50000
        with manifest.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("split") != split or record.get("character") not in CLASS_CHARS:
                    raise VisualAlphabetDataError(f"Invalid record at {manifest}:{line_number}")
                count += 1
                if count >= next_report or count == expected:
                    report_progress(f"inspect/{split}", count, expected, started_at=inspect_started)
                    next_report = count + 50000
        if count != expected:
            raise VisualAlphabetDataError(f"Manifest count mismatch for {split}: {count} != {expected}")
        print(f"[inspect] {split}: valid ({count:,} records)", flush=True)
    print("[inspect] Complete. All split manifests match the prepared dataset report.", flush=True)
    return report


def load_class_mapping(root: str | Path = DEFAULT_ROOT) -> dict[str, Any]:
    _, data = _load_mapping(Path(root))
    return data


__all__ = [
    "CLASS_CHARS", "CLASS_LABELS", "DATASET_VERSION", "DEFAULT_ROOT",
    "NIST_ARCHIVE_URL", "NIST_README_URL", "VisualAlphabetDataError",
    "download_emnist", "inspect_dataset", "load_class_mapping", "prepare_emnist",
]
