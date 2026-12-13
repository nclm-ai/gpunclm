# Visual Alphabet V2 — additional handwriting and hard-character training

## Purpose

The first Phase 1.1 run uses the 52 case-sensitive English classes from EMNIST ByClass. Its test report shows that some classes are substantially weaker than others, notably lowercase `s`, `c`, `o`, `m`, `k`, `i`, and several visually similar upper/lowercase pairs. These results are a measured baseline, not evidence that a single training change will fix every class.

V2 keeps the existing `nclm_unified` model lineage and Transformer configuration. The visual pathway remains an integrated modality pathway using the same shared Transformer blocks; no separate visual foundation model is created. Only the training data mix and training objective are changed.

## What changes

1. **Independent writer data:** optionally add the English subset of T-H-E Dataset Version VI, which describes 1,000 original handwritten samples per each of its 78 classes. The importer selects its 26 lowercase and 26 uppercase English classes and excludes the Turkish/Hungarian-specific labels.
2. **Train-only data rule:** imported T-H-E samples are written to a separate training-only shard. They are concatenated with EMNIST train data only. EMNIST validation and test manifests/arrays are never changed or appended to. Before training, the code checks for exact image duplicates between the auxiliary data and both EMNIST holdout splits and stops if any are found.
3. **Mild online augmentation:** training batches receive small random affine rotation, translation, scale and shear perturbations. Validation and test images are never augmented.
4. **Hard-example loss:** optional focal loss reduces the dominance of already-easy examples.
5. **Case-confusion margin:** a small auxiliary margin loss encourages separation for known visually confusing pairs such as `O/o`, `C/c`, `S/s`, `P/p`, `W/w`, `X/x`, `I/l`, `I/i`, `l/i`, `M/m`, `F/f`, `U/u`, `V/v`, `Z/z`, and `K/k`.
6. **New candidate checkpoint:** V2 writes separate checkpoint, logs and reports. The original V1 checkpoint remains available for rollback and comparison.

These are training hypotheses. Improvement must be verified with the untouched EMNIST test split and must not be assumed from a completed training run.

## Optional data source and rights warning

The T-H-E Dataset README describes Version VI as original (not augmented) handwriting with 1,000 instances for each of 78 classes. Its label table maps lowercase English letters to 1–26 and uppercase English letters to 40–65. See the [official repository](https://github.com/bartosgaye/thedataset) and its [dataset README](https://raw.githubusercontent.com/bartosgaye/thedataset/master/readme.txt).

The GitHub repository page/source README available during this implementation did not provide a clear reuse licence. **Do not assume that a publicly downloadable CSV is licensed for training, commercial use, or redistribution.** Confirm the applicable rights with the dataset authors or an authoritative licence before using it. The importer requires a user-supplied `--rights-note` for provenance, but this note is not legal verification. The CSV is not included in the NCLM code archive.

Obtain `version6.csv` separately from the official repository after checking its terms. The file is large and stored with Git LFS. Preserve the downloaded source and its hash; the importer records its SHA-256 in metadata.

## Import T-H-E Version VI

The importer expects the Version VI CSV to contain 784 pixel columns plus one class-label column. It can infer a label column only when the Version VI class counts match exactly; otherwise specify `0` or `-1` after inspecting the CSV. It validates 28×28 pixels, all 78 source labels and 1,000 examples per source class, then writes the 52 English classes to `processed/images.npy` and `processed/labels.npy`.

```bash
python -m nclm.cli visual-alphabet import-the \
  --source /content/drive/MyDrive/NCLM/data_sources/the_dataset/version6.csv \
  --output-root /content/nclm/datasets/the_v6_english_train \
  --label-column auto \
  --rights-note "<record the verified permission/licence basis here>"
```

The resulting image preview is:

```text
datasets/the_v6_english_train/previews/the_version6_english_samples.png
```

Inspect that preview before training. The default preserves the CSV's pixel polarity and 28×28 orientation. If the preview shows white strokes on a dark background, rerun the import into a fresh output directory with `--invert-pixels`. If it shows rotated/transposed characters, use `--transpose-images` (or both flags). The importer deliberately does not guess these image conventions.

If import reports an unexpected CSV width, label mapping, or class count, stop and inspect the source format instead of bypassing the checks.

## V2 training from the accepted V1 checkpoint

Use `--initialize-from`, not `--resume`, because this is a new training dataset and training objective. `--resume` is only for continuing the exact same run with the same dataset fingerprint and settings.

```bash
python -m nclm.cli visual-alphabet train \
  --config configs/stage1_phase1_1_visual_alphabet_v2.json \
  --root /content/nclm/datasets/stage1_phase1_1_visual_alphabet \
  --additional-data-root /content/nclm/datasets/the_v6_english_train \
  --initialize-from /content/drive/MyDrive/NCLM/visual_alphabet/artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt \
  --checkpoint /content/drive/MyDrive/NCLM/visual_alphabet/artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet_v2.pt \
  --logs /content/drive/MyDrive/NCLM/visual_alphabet/logs/visual_alphabet_v2_training.jsonl \
  --report /content/drive/MyDrive/NCLM/visual_alphabet/artifacts/reports/visual_alphabet_v2_training.json \
  --device cuda
```

The V2 config starts with batch size 128, learning rate 0.0001, 16 epochs, balanced sampling, augmentation strength 0.7, focal gamma 1.5 and pair-margin weight 0.04. These are starting hyperparameters for the L4 runtime, not guaranteed optima. Reduce batch size to 64 if CUDA memory is insufficient. Use validation macro-F1 and per-class validation results to select a candidate; do not repeatedly tune against the test set.

## Evaluation and promotion

Evaluate V2 against the unchanged EMNIST validation and test splits:

```bash
python -m nclm.cli visual-alphabet evaluate \
  --config configs/stage1_phase1_1_visual_alphabet_v2.json \
  --checkpoint /content/drive/MyDrive/NCLM/visual_alphabet/artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet_v2.pt \
  --root /content/nclm/datasets/stage1_phase1_1_visual_alphabet \
  --device cuda \
  --report /content/drive/MyDrive/NCLM/visual_alphabet/artifacts/reports/visual_alphabet_v2_evaluation.json
```

Compare V1 and V2 on the same test split. Review overall accuracy, macro precision/recall/F1, per-class F1, the new case-distinction checks and the full confusion matrix. Promote V2 only if the weak classes improve without unacceptable regressions elsewhere. Keep V1 if V2 fails that gate.

## Limitations

- T-H-E and EMNIST are different collection domains; cross-dataset evaluation measures transfer and may reveal domain shift.
- The optional T-H-E source contributes only training examples; there is no T-H-E held-out test split generated by this importer.
- Focal loss and pair-margin loss can improve hard examples but can also harm calibration or unrelated classes. Compare all 52 classes.
- Augmentation must remain small enough to preserve character identity. Inspect previews and use the untouched validation/test sets for assessment.
- This task remains a Stage 1 character-recognition exercise. It does not by itself demonstrate the broader reasoning, memory, multimodal or cognitive capabilities described in NCLM's architecture documents.
