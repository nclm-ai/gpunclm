"""Import the T-H-E Version VI original English handwriting subset.

The source CSV is not redistributed by this project. Users must obtain it
separately and record their own rights/provenance basis before importing.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw

from nclm.datasets.visual_alphabet import CLASS_CHARS

THE_ENGLISH_LABELS = tuple(range(1, 27)) + tuple(range(40, 66))
THE_ALL_LABELS = tuple(range(1, 79))
EXPECTED_PER_CLASS = 1000


class TheDatasetError(ValueError):
    """Raised when a T-H-E source file does not match Version VI expectations."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> Iterator[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        for row in csv.reader(stream, dialect):
            if row and any(value.strip() for value in row):
                yield [value.strip() for value in row]


def _numeric_row(row: list[str], line_number: int) -> list[float] | None:
    try:
        values = [float(value) for value in row]
    except ValueError:
        if line_number == 1:
            return None  # one optional header row
        raise TheDatasetError(f"Non-numeric CSV value at source row {line_number}")
    if not all(np.isfinite(value) for value in values):
        raise TheDatasetError(f"Non-finite pixel/label value at source row {line_number}")
    return values


def _label_to_class_index(raw_label: int) -> int | None:
    if 1 <= raw_label <= 26:
        return 26 + raw_label - 1  # lowercase a-z
    if 40 <= raw_label <= 65:
        return raw_label - 40  # uppercase A-Z
    return None  # non-English Turkish/Hungarian classes are intentionally excluded


def _infer_label_column(source: Path, requested: str | int) -> tuple[int, int, dict[int, int]]:
    values = None
    first_line = 0
    for line_number, row in enumerate(_rows(source), start=1):
        values = _numeric_row(row, line_number)
        if values is not None:
            first_line = line_number
            break
    if values is None:
        raise TheDatasetError("The source CSV contains no numeric data rows")
    if len(values) != 785:
        raise TheDatasetError(
            f"Expected 785 numeric columns (784 pixels plus one label); found {0 if values is None else len(values)}"
        )

    if requested != "auto":
        column = int(requested)
        if column < 0:
            column += len(values)
        if not 0 <= column < len(values):
            raise TheDatasetError(f"label column {requested} is outside the CSV width")
    else:
        # The Version VI English labels have a known exact frequency (1,000 each).
        # Test both common conventions (first/last column) and select only an
        # unambiguous exact match rather than guessing from a single row.
        candidates: list[tuple[int, dict[int, int]]] = []
        for candidate in (0, len(values) - 1):
            counts = {label: 0 for label in THE_ALL_LABELS}
            valid = True
            for line_no, row in enumerate(_rows(source), start=1):
                parsed = _numeric_row(row, line_no)
                if parsed is None:
                    continue
                if len(parsed) != 785:
                    raise TheDatasetError(f"Expected 785 columns at source row {line_no}")
                label_value = parsed[candidate]
                if not label_value.is_integer() or int(label_value) not in THE_ALL_LABELS:
                    valid = False
                    break
                counts[int(label_value)] += 1
            if valid and all(counts[label] == EXPECTED_PER_CLASS for label in THE_ALL_LABELS):
                candidates.append((candidate, counts))
        if len(candidates) != 1:
            raise TheDatasetError(
                "Could not uniquely infer the T-H-E label column. Expected one first/last column "
                "containing labels 1-26 and 40-65 exactly 1,000 times each. Re-run with --label-column 0 "
                "or --label-column -1 after inspecting the CSV structure."
            )
        column, counts = candidates[0]
        return column, first_line, counts

    counts = {label: 0 for label in THE_ALL_LABELS}
    for line_no, row in enumerate(_rows(source), start=1):
        parsed = _numeric_row(row, line_no)
        if parsed is None:
            continue
        if len(parsed) != 785:
            raise TheDatasetError(f"Expected 785 columns at source row {line_no}")
        raw_label = parsed[column]
        if not raw_label.is_integer():
            raise TheDatasetError(f"Label is not an integer at source row {line_no}")
        if int(raw_label) in counts:
            counts[int(raw_label)] += 1
    if not all(counts[label] == EXPECTED_PER_CLASS for label in THE_ALL_LABELS):
        summary = {str(label): count for label, count in counts.items() if count != EXPECTED_PER_CLASS}
        raise TheDatasetError(
            "Version VI must contain exactly 1,000 originals for each of its 78 classes; "
            f"observed deviations: {summary}"
        )
    return column, first_line, {label: counts[label] for label in THE_ENGLISH_LABELS}


def import_the_version6(
    source_csv: str | Path,
    output_root: str | Path,
    *,
    label_column: str | int = "auto",
    invert_pixels: bool = False,
    transpose_images: bool = False,
    rights_note: str,
) -> dict:
    """Convert Version VI's English classes into a normalized training-only shard.

    The importer requires a non-empty rights note. That note records the user's
    provenance decision; it does not establish or verify legal permission.
    """
    source = Path(source_csv).expanduser().resolve()
    root = Path(output_root).expanduser().resolve()
    if not isinstance(rights_note, str) or len(rights_note.strip()) < 12:
        raise TheDatasetError("--rights-note is required (at least 12 characters); record the basis for your use")
    if not source.is_file():
        raise FileNotFoundError(f"T-H-E Version VI CSV not found: {source}")
    if (root / "processed" / "images.npy").exists() or (root / "processed" / "labels.npy").exists():
        raise FileExistsError(f"Refusing to overwrite an existing imported dataset at {root}")

    column, _first_data_line, counts = _infer_label_column(source, label_column)
    processed = root / "processed"
    manifests = root / "manifests"
    metadata_dir = root / "metadata"
    processed.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    images_path = processed / "images.npy"
    labels_path = processed / "labels.npy"
    sample_count = 52 * EXPECTED_PER_CLASS
    _source_hash_for_records = _sha256(source)
    image_array = np.lib.format.open_memmap(
        images_path, mode="w+", dtype=np.uint8, shape=(sample_count, 28, 28)
    )
    label_array = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.uint8, shape=(sample_count,))
    seen = {label: 0 for label in THE_ENGLISH_LABELS}
    output_index = 0
    with (manifests / "train.jsonl").open("w", encoding="utf-8") as manifest:
        for line_no, row in enumerate(_rows(source), start=1):
            values = _numeric_row(row, line_no)
            if values is None:
                continue
            if len(values) != 785:
                raise TheDatasetError(f"Expected 785 columns at source row {line_no}")
            raw_label_value = values[column]
            if not raw_label_value.is_integer():
                raise TheDatasetError(f"Label is not an integer at source row {line_no}")
            raw_label = int(raw_label_value)
            class_index = _label_to_class_index(raw_label)
            if class_index is None:
                continue
            pixel_values = values[:column] + values[column + 1:]
            if len(pixel_values) != 784:
                raise TheDatasetError(f"Expected 784 pixel values at source row {line_no}")
            pixels = np.asarray(pixel_values, dtype=np.float32)
            minimum, maximum = float(pixels.min()), float(pixels.max())
            if minimum < 0 or maximum > 255:
                raise TheDatasetError(
                    f"Pixel values must lie in [0,255] at source row {line_no}; found [{minimum},{maximum}]"
                )
            if maximum <= 1.0:
                pixels *= 255.0
            pixels = np.rint(pixels).astype(np.uint8).reshape(28, 28)
            if invert_pixels:
                pixels = 255 - pixels
            if transpose_images:
                pixels = pixels.T.copy()
            image_array[output_index] = pixels
            label_array[output_index] = class_index
            character = CLASS_CHARS[class_index]
            seen[raw_label] += 1
            record = {
                "sample_id": f"the-v6-{raw_label:02d}-{seen[raw_label]:04d}",
                "source_dataset": "T_HE_Dataset_VI",
                "source_version": "VI_original",
                "source_csv_sha256": _source_hash_for_records,
                "source_row": line_no,
                "source_class_label": raw_label,
                "character": character,
                "class_index": class_index,
                "split": "train_only",
                "image_path": "processed/images.npy",
                "image_index": output_index,
                "image_width": 28,
                "image_height": 28,
                "image_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                "pixels_inverted": bool(invert_pixels),
                "pixels_transposed": bool(transpose_images),
            }
            manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_index += 1

    image_array.flush()
    label_array.flush()
    del image_array, label_array
    if output_index != sample_count or any(seen[label] != EXPECTED_PER_CLASS for label in THE_ENGLISH_LABELS):
        raise TheDatasetError(
            f"Imported {output_index} samples; expected {sample_count}. Per-class counts: {seen}"
        )

    source_hash = _source_hash_for_records
    metadata = {
        "dataset": "T-H-E Dataset",
        "version": "VI",
        "subset": "English uppercase A-Z and lowercase a-z only",
        "source_csv_name": source.name,
        "source_csv_sha256": source_hash,
        "english_samples_imported": output_index,
        "source_class_count": 78,
        "source_samples_per_class": EXPECTED_PER_CLASS,
        "english_samples_per_class": EXPECTED_PER_CLASS,
        "class_count": 52,
        "label_column": column,
        "pixels_inverted": bool(invert_pixels),
        "pixels_transposed": bool(transpose_images),
        "image_shape": [28, 28],
        "pixel_dtype": "uint8",
        "target_split": "training_only; never merged into validation or test",
        "rights_note_user_supplied": rights_note.strip(),
        "license_status": "not verified by this importer; user must confirm rights before use or redistribution",
        "citation": "G. Ediboğlu Bartos et al., A Multilingual Handwritten Character Dataset: T-H-E Dataset, Acta Polytechnica Hungarica (2020).",
        "class_counts": {CLASS_CHARS[_label_to_class_index(label)]: seen[label] for label in THE_ENGLISH_LABELS},
    }
    (metadata_dir / "dataset_report.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (root / "README.md").write_text(
        "# T-H-E Version VI English training subset\n\n"
        "Imported by NCLM. This is an optional training-only source. Do not copy it into "
        "validation or test splits. Check the dataset rights independently before use or redistribution.\n",
        encoding="utf-8",
    )
    _write_preview(images_path, labels_path, root / "previews" / "the_version6_english_samples.png")
    return metadata


def _write_preview(images_path: Path, labels_path: Path, output_path: Path) -> None:
    images = np.load(images_path, mmap_mode="r", allow_pickle=False)
    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cell, columns, rows = 84, 13, 4
    canvas = Image.new("RGB", (columns * cell, rows * cell), "white")
    draw = ImageDraw.Draw(canvas)
    # Select one original per each of the 52 case-sensitive classes by label,
    # not by CSV row ordering (the source may be shuffled).
    selected = []
    label_values = np.asarray(labels, dtype=np.uint8)
    for class_index in range(52):
        matches = np.flatnonzero(label_values == class_index)
        if matches.size == 0:
            raise TheDatasetError(f"Cannot build preview: no imported samples for {CLASS_CHARS[class_index]}")
        selected.append(int(matches[0]))
    for position, source_index in enumerate(selected):
        x, y = (position % columns) * cell, (position // columns) * cell
        image = Image.fromarray(np.asarray(images[source_index])).resize((56, 56))
        canvas.paste(image.convert("RGB"), (x + 12, y + 4))
        draw.text((x + 4, y + 63), CLASS_CHARS[int(labels[source_index])], fill="black")
    canvas.save(output_path)


__all__ = ["EXPECTED_PER_CLASS", "THE_ALL_LABELS", "THE_ENGLISH_LABELS", "TheDatasetError", "import_the_version6"]
