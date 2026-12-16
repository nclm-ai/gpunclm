"""Prepare a deterministic, manifest-based TinyStories subset for NCLM LV0.

This script downloads only a bounded number of rows through Hugging Face
streaming and writes one UTF-8 document per accepted story. It does not train
NCLM and does not grant dataset rights; review the dataset's declared license
before use or redistribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

DATASET_ID = "roneneldan/TinyStories"
DATASET_URL = "https://huggingface.co/datasets/roneneldan/TinyStories"
DECLARED_LICENSE = "CDLA-Sharing-1.0 (as declared by the dataset card; review terms)"
PERMISSION_BASIS = (
    "The dataset card declares CDLA-Sharing-1.0. The user must review and comply "
    "with the agreement, attribution and redistribution obligations before use."
)


def _split_for_text(text: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}\0{text}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "validation"
    return "test"


def prepare(output_root: Path, max_records: int, seed: int, overwrite: bool) -> dict[str, Any]:
    if max_records < 100:
        raise ValueError("--max-records must be at least 100 so each split can be populated")
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_root}. Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)

    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' and 'huggingface_hub' packages are required. Install them with: "
            "python -m pip install 'datasets>=3.0' 'huggingface_hub>=0.20'"
        ) from exc

    # Resolve and pin the current repository commit so the report identifies
    # the exact source snapshot used for this prepared corpus.
    dataset_revision = HfApi().dataset_info(DATASET_ID).sha
    if not isinstance(dataset_revision, str) or not dataset_revision.strip():
        raise RuntimeError("Could not resolve the TinyStories dataset repository revision")

    text_root = output_root / "texts"
    for split in ("train", "validation", "test"):
        (text_root / split).mkdir(parents=True, exist_ok=True)

    stream = load_dataset(
        DATASET_ID, split="train", streaming=True, revision=dataset_revision
    )
    records: list[dict[str, str]] = []
    content_hashes: set[str] = set()
    split_counts = {"train": 0, "validation": 0, "test": 0}
    split_bytes = {"train": 0, "validation": 0, "test": 0}
    seen = 0

    for row in stream:
        raw_text = row.get("text") if isinstance(row, dict) else None
        if not isinstance(raw_text, str):
            continue
        text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            continue
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if content_hash in content_hashes:
            continue
        content_hashes.add(content_hash)
        split = _split_for_text(text, seed)
        index = split_counts[split] + 1
        document_id = f"tinystories-{split}-{index:07d}"
        relative_text_file = f"texts/{split}/{document_id}.txt"
        target = output_root / relative_text_file
        target.write_text(text + "\n", encoding="utf-8")
        byte_count = len((text + "\n").encode("utf-8"))
        split_counts[split] += 1
        split_bytes[split] += byte_count
        records.append({
            "document_id": document_id,
            "text_file": relative_text_file,
            "split": split,
            "source_group": f"{document_id}-source-group",
            "source": f"{DATASET_ID}@{dataset_revision} ({DATASET_URL})",
            "license": DECLARED_LICENSE,
            "permission_basis": PERMISSION_BASIS,
            "content_sha256": content_hash,
        })
        seen += 1
        if seen % 1000 == 0:
            print(
                f"Prepared {seen}/{max_records} unique stories | "
                f"train={split_counts['train']} validation={split_counts['validation']} "
                f"test={split_counts['test']}",
                flush=True,
            )
        if seen >= max_records:
            break

    if not all(split_counts.values()):
        raise RuntimeError(
            "The bounded sample did not populate all three splits. Increase --max-records. "
            f"Observed: {split_counts}"
        )

    manifest_path = output_root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as stream_out:
        for record in records:
            manifest_row = {key: value for key, value in record.items() if key != "content_sha256"}
            stream_out.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")

    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    report = {
        "project": "NCLM",
        "learning_version": "LV0",
        "dataset_id": DATASET_ID,
        "dataset_url": DATASET_URL,
        "dataset_revision": dataset_revision,
        "declared_license": DECLARED_LICENSE,
        "license_review_status": "USER_REVIEW_REQUIRED",
        "seed": seed,
        "unique_records_prepared": seen,
        "split_counts": split_counts,
        "split_utf8_bytes": split_bytes,
        "split_approx_byte_tokens_with_bos_eos": {
            split: split_bytes[split] + (2 * split_counts[split])
            for split in split_counts
        },
        "manifest_sha256": manifest_sha256,
        "manifest_path": str(manifest_path),
        "deduplication": "Exact UTF-8 content SHA-256 before split assignment",
        "split_policy": "Deterministic 90/5/5 hash assignment from source train split",
        "note": "Byte-token estimate includes one BOS and EOS marker per document; verify with NCLM loader.",
    }
    report_path = output_root / "dataset_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="datasets/lv0_tinystories")
    parser.add_argument("--max-records", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        prepare(Path(args.output_root), args.max_records, args.seed, args.overwrite)
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
