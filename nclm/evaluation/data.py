from __future__ import annotations

from pathlib import Path
import json

from nclm.perception.image_adapter import load_image
from nclm.visual_cognition.features import FEATURE_VERSION, extract_features_for_version


def read_manifest(dataset_dir: str | Path, split: str | None = None):
    root = Path(dataset_dir)
    manifest = root / "manifest.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Dataset manifest not found: {manifest}. Generate data first."
        )

    rows = []
    with manifest.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Bad manifest line {number}: {exc}") from exc
            if split is None or row.get("split") == split:
                rows.append(row)
    return rows


def load_examples(
    dataset_dir: str | Path,
    split: str,
    feature_version: str = FEATURE_VERSION,
):
    root = Path(dataset_dir)
    rows = read_manifest(root, split)
    result = []
    for row in rows:
        path = root / row["path"]
        image = load_image(path)
        features = extract_features_for_version(image.pixels, feature_version)
        result.append({
            "label": row["label"],
            "path": str(path),
            "source": row["source"],
            "sample_id": row["sample_id"],
            "features": features,
        })
    return result
