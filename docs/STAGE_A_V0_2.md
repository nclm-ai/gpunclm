# NCLM Stage A v0.2 — Versioned visual features

## Purpose

Stage A v0.2 adds a second, explicitly versioned feature representation to the existing Stage A visual-recognition experiment. It does not replace the v0.1 representation or change the classifier family.

The implementation remains a handcrafted-feature nearest-centroid baseline. It is not a neural foundation model, does not implement the complete unified NCLM architecture, and does not add online learning or multimodal voice interaction.

## Feature versions

| Feature version | Components | Dimension | Compatibility |
|---|---|---:|---|
| `nclm-hog-projection-v1` | Centered pixels, row/column projections, cell gradient histograms | 504 | Original v0.1 representation; preserved |
| `nclm-hog-projection-geometry-v2` | All 504 v1 values followed by seven geometry descriptors | 511 | New v0.2 experiment |

The v2 geometry descriptor order is fixed:

1. Bounding-box aspect ratio (width divided by height).
2. Bounding-box occupancy (bounding-box area divided by image area).
3. Overall ink density.
4. Left/right reflection similarity.
5. Top/bottom reflection similarity.
6. Ink center-of-mass X, normalized to 0–1.
7. Ink center-of-mass Y, normalized to 0–1.

Foreground pixels use the existing ink threshold of `0.12`. Blank images produce deterministic finite geometry values. Geometry is measured on the normalized input before the v1 crop-and-resize operation, preserving relative object position and size that v1 deliberately normalizes away.

## Compatibility rules

- The v1 extractor algorithm and 504-value output are unchanged.
- `extract_features()` remains a backward-compatible alias for v1.
- The training CLI defaults to v1 unless `--feature-version` is supplied.
- A checkpoint stores `feature_version` and `feature_dimension`.
- Loading an older checkpoint with no `feature_version` field treats it as v1.
- Prediction and evaluation select the extractor recorded in the checkpoint.
- A checkpoint whose feature version and centroid dimension disagree is rejected.
- Model serialization format remains version 1; the feature version identifies the feature representation independently.

## Reproducible v1/v2 comparison

Both feature versions can use the same generated images and identical train, validation, and test splits. No duplicate dataset is required.

```bash
# Generate once; use this same manifest for both experiments.
python -m nclm.cli dataset generate --out datasets/generated

# Train v1 (backward-compatible baseline).
python -m nclm.cli train \
  --dataset datasets/generated \
  --feature-version nclm-hog-projection-v1 \
  --output artifacts/models/stage_a_v0_1.json

# Train v2 (seven added geometry descriptors).
python -m nclm.cli train \
  --dataset datasets/generated \
  --feature-version nclm-hog-projection-geometry-v2 \
  --output artifacts/models/stage_a_v0_2.json

# Evaluate both checkpoints on the same untouched test split.
python -m nclm.cli evaluate \
  --model artifacts/models/stage_a_v0_1.json \
  --dataset datasets/generated --split test \
  --report artifacts/evaluations/stage_a_v0_1_comparison.json

python -m nclm.cli evaluate \
  --model artifacts/models/stage_a_v0_2.json \
  --dataset datasets/generated --split test \
  --report artifacts/evaluations/stage_a_v0_2_test_metrics.json
```

Compare accuracy including abstentions, coverage, accuracy among covered predictions, and per-class metrics. More features do not guarantee better generalization. Do not tune model settings against the held-out test set and continue to describe it as untouched.

## Configuration

`configs/stage_a_v0_2.json` documents the v2 feature identifier, dimensions, descriptor order, input normalization, and comparison settings. The active feature version is selected by the CLI `--feature-version` argument and is then saved into the checkpoint.

## Verification

The v0.2 tests cover feature dimensions, exact preservation of the v1 prefix in v2, descriptor values, position/aspect handling, blank and malformed inputs, version dispatch, model save/load, pre-registry v1 checkpoint loading, and dataset loading under both versions.
