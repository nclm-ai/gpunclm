# Stage 1 Phase 1.1 — Visual Alphabet Dataset

This dataset directory is populated by the NCLM visual-alphabet commands. It is not bundled with the source archive.

## Layout

- `raw/`: official NIST EMNIST archive, official README, and extracted ByClass gzip IDX files.
- `processed/`: upright 28×28 uint8 NumPy arrays for train, validation, and test, with aligned class-label and source-index arrays.
- `manifests/`: JSONL sample records. `image_path` identifies a processed shard and `image_index` identifies the image row inside that shard.
- `metadata/class_mapping.json`: original ByClass mapping plus the Phase 1.1 52-class view.
- `metadata/class_counts.json`: measured per-character split counts.
- `metadata/dataset_report.json`: source metadata, split policy, data quality report, and measured counts.
- `previews/alphabet_samples.png`: real prepared image samples from all 52 classes.

Run from the repository root:

```bash
python -m nclm.cli visual-alphabet download
python -m nclm.cli visual-alphabet prepare --validation-ratio 0.1 --seed 20261212
python -m nclm.cli visual-alphabet inspect
```

Digit labels are excluded from the Phase 1.1 manifests but remain present in the untouched raw ByClass source files. The original ByClass numeric label is retained as `original_label` on every sample.

The raw/processed arrays, manifests, and generated preview/report files are ignored by Git. The class mapping and dataset instructions are tracked.
