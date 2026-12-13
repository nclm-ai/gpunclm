# Visual Alphabet V2 — implementation validation record

## Completed checks

- `python -m compileall -q nclm` — passed.
- `python -m pytest tests/test_visual_alphabet_v2.py tests/test_visual_alphabet_phase1_1.py tests/test_classifier.py -q` — **22 passed**.
- `python -m nclm.cli visual-alphabet import-the --help` — passed.
- `python -m nclm.cli visual-alphabet train --help` — passed; the new `--additional-data-root` and `--initialize-from` arguments are present.
- The V2 Colab notebook parses as JSON; its Python cells pass syntax parsing after ignoring IPython magic/shell lines.
- V2 model architecture settings match the V1 configuration. V2 changes the training recipe and optional training-only data, not the shared Transformer shape or NCLM model lineage.

## Full repository test-suite limitation

The uploaded source archive does not contain several legacy Stage B fixtures referenced by existing tests. The full suite therefore reports **93 passed, 16 failed** on this uploaded archive. The failures refer to missing files including:

- `datasets/text_sample/manifest.jsonl`
- `configs/stage_b_v0_1.json`
- `configs/stage_b_v0_2.json`
- `configs/stage_b_v0_3.json`
- `configs/stage_b_v0_5.json`
- `configs/stage_b_v0_6.json`

These are not part of the visual-alphabet V2 changes. The focused visual-alphabet and classifier tests pass.

## Hardware verification boundary

The build environment used for these checks has CPU-only PyTorch and no CUDA device. The V2 training job was **not** run here. The Colab notebook explicitly checks CUDA and targets the user's GPU runtime. Actual model improvement must be measured after the V2 run on the unchanged EMNIST holdout test split.

## Promotion rule

Do not replace the V1 checkpoint merely because V2 training completes. Compare all 52 classes, macro-F1, overall accuracy and case-confusion checks. Promote only if the candidate improves the declared weak classes without unacceptable regressions in other classes.
