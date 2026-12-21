# NCLM v0.5.0 — LV1 Existing Dataset Foundation

## Release purpose

v0.5.0 establishes the data foundation for **LV1 — Visual Characters and Symbols**. It extends the existing v0.4.1 repository; it does not restart NCLM, replace the unified Transformer, alter v0.4.1 checkpoints, or begin LV1 model training.

**No synthetic training dataset is generated.** Importers copy existing source images or preserve existing dataset arrays. Small generated image fixtures exist only in unit tests to verify importer and audit behavior; they are not project training data.

## What v0.5.0 adds

- A curated catalog of existing character, symbol, and handwriting datasets, including source links, content scope, approximate published size, license/rights status, and NCLM use notes.
- A reusable ImageFolder importer for datasets that already provide `train/`, `validation/`, and `test/` class folders. It copies image bytes unchanged and writes provenance-aware JSONL manifests, a class map, a dataset card, and a report.
- A HASYv2 importer that reads one of the ten published classification folds, preserves its official test split, and reserves validation samples by `user_id` group from the official training fold.
- A dataset manifest auditor for sample identifiers, labels, split naming, file existence, safe relative paths, NPY shard indices, and optional exact-image duplicate checks across splits.
- A rights-status record. The software never assumes that a publicly downloadable dataset is automatically cleared for every use.

## Retained v0.4.1 behavior

- The v0.4.1 Transformer architecture, tokenizer, text-training loop, checkpoint format and GPU execution path are unchanged.
- The existing `visual-alphabet download`, `prepare`, `inspect`, `train`, `evaluate`, and `predict` commands remain available.
- Existing EMNIST preparation continues to create the 52-class uppercase/lowercase letter view from ByClass while preserving original labels and the official test split.
- The T-H-E Version VI importer remains available as a legacy, optional training-only importer. Its `--rights-note` is an operator record, not independent legal verification.

## Existing dataset catalog

| Dataset | Published scope | v0.5.0 status |
|---|---|---|
| EMNIST ByClass | 814,255 handwritten characters, 62 unbalanced classes | Existing downloader/preparer retained; rights review required |
| HASYv2 | 168,236 handwritten 32×32 symbol images, 369 classes | Importer added; ODbL-1.0 terms recorded |
| Chars74K EnglishImg | 7,705 natural-scene character crops | Cataloged; explicit license grant not established |
| Chars74K EnglishHnd | 3,410 hand-drawn characters | Cataloged; upstream license needs confirmation |
| IAM Handwriting | Handwritten forms, lines, sentences and words | Cataloged for future sequence recognition; non-commercial research and registration terms |
| AlphaNum | 108,791 24×24 images from several component sources | Cataloged only; component provenance/class coverage audit required |
| T-H-E Version VI English subset | Existing importer expects 52,000 letter samples | Existing optional training-only importer retained; original source rights require review |

The counts above are source-published descriptions, not counts downloaded or verified in this release. Published descriptions differ slightly for HASYv2 (the paper reports 168,233 while the source repository lists 168,236); the importer records the actual row counts in the selected fold manifests rather than hard-coding a target count. Consult the original source pages before acquiring or using any dataset. Dataset cards in imported folders retain the source URL and the operator's rights note.

## Dataset commands

Show catalog:

```bash
python -m nclm.cli datasets catalog
python -m nclm.cli datasets info hasyv2
```

Download HASYv2 and verify the published archive MD5 before extracting it:

```bash
python -m nclm.cli datasets download-hasyv2 \
  --output-root datasets/lv1/_downloads/hasyv2
```

Import a published fold from the exact `dataset_root` path printed in the download result (it contains `classification-task/` and `hasy-data/`):

```bash
python -m nclm.cli datasets import-hasyv2 \
  --source-root /path/printed/as/dataset_root \
  --output-root datasets/lv1/hasyv2_fold1 \
  --fold 1 \
  --validation-ratio 0.1 \
  --seed 20261221
```

Audit the imported dataset. `--hash-images` performs the slower exact-image duplicate scan:

```bash
python -m nclm.cli datasets audit datasets/lv1/hasyv2_fold1 --hash-images
```

Import another existing ImageFolder dataset only when it already has all three splits:

```text
source_dataset/
  train/<class-name>/*
  validation/<class-name>/*
  test/<class-name>/*
```

```bash
python -m nclm.cli datasets import-imagefolder \
  --source-root /path/to/source_dataset \
  --output-root datasets/lv1/my_dataset \
  --dataset-id my_dataset \
  --source-version 1 \
  --source-url https://example.org/dataset \
  --license-id CC-BY-4.0 \
  --rights-status license_declared \
  --rights-note "Reviewed source license and recorded applicable use conditions." \
  --visual-domain handwritten_isolated_characters

python -m nclm.cli datasets audit datasets/lv1/my_dataset --hash-images
```

Use `rights_status=review_required` or `unknown` when permissions are unclear. `license_declared` records the license identifier supplied by the operator; it does not certify compliance. `permission_confirmed_by_operator` records the operator's stated basis and is not independently verified by NCLM. Restricted sources must retain their restrictions.

The existing EMNIST flow remains:

```bash
python -m nclm.cli visual-alphabet download
python -m nclm.cli visual-alphabet prepare --validation-ratio 0.1 --seed 20261212
python -m nclm.cli visual-alphabet inspect
```

## Data-integrity rules

- Published source train/test splits are preserved. HASYv2 validation is derived only from the official train fold and uses `user_id` groups so a contributor is not divided between train and validation.
- Byte-identical image files across output splits are rejected by the importers; the generic audit can repeat the check with `--hash-images` and verifies recorded image SHA-256 values against actual file bytes.
- Stable class indices are recorded separately from upstream source label IDs. HASYv2 original `symbol_id` values remain in every sample record.
- Original image files are copied byte-for-byte by the ImageFolder and HASYv2 importers. Resizing, grayscale conversion, normalization, augmentation and model-specific tensor conversion are not performed during import.
- Manifests use relative paths confined to the dataset root. NPY-backed records must have valid `image_index` values.
- Test data remains isolated from training and validation. Do not tune model settings against final test metrics.

## Software verification performed

- Full repository test suite: **147 passed, 2 skipped**. The skipped tests require a CUDA-enabled PyTorch runtime; this build environment is CPU-only.
- Focused v0.5.0 dataset-foundation tests: **11 passed**.
- Python compilation: passed with `python -m compileall -q nclm scripts tests`.
- Editable package installation: passed using `python -m pip install -e . --no-deps --no-build-isolation` and the build tools already installed in the environment.
- CLI version check: `NCLM 0.5.0`; dataset catalog, info and help commands passed.

These checks establish software behavior only. They do not replace acquisition, rights review, import, and audit of the actual upstream dataset archives.

## Release boundary and acceptance

v0.5.0 is a **dataset infrastructure release**, not a model-training release. It does not change the current 52-class visual model, add symbol outputs to the Transformer, or claim visual recognition improvements. Those are later milestones.

Software acceptance requires the repository test suite to pass and importer/auditor fixtures to pass. Real-data acceptance additionally requires the user to obtain the upstream archives, review terms, import the selected fold/splits, run the audit, and retain the resulting reports. The source-only release ZIP does not bundle third-party dataset archives.

### External source references

- [NIST EMNIST dataset page](https://www.nist.gov/itl/products-and-services/emnist-dataset)
- [HASYv2 Zenodo record](https://zenodo.org/records/259444)
- [HASY dataset repository and classification-fold description](https://github.com/MartinThoma/HASY)
- [Chars74K official page and published split lists](https://info-ee.surrey.ac.uk/CVSSP/demos/chars74k/)
- [IAM Handwriting Database terms and downloads](https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database)
- [AlphaNum dataset card](https://huggingface.co/datasets/louisraedisch/AlphaNum)
