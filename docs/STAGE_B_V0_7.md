# NCLM Stage B v0.7 — Complete Stage 1 Foundation Learning

**Status:** implemented; run the included checks on the target Termux device before treating a trained checkpoint as validated.

## Purpose

Stage B v0.7 completes the first learning stage: **Basic symbols and patterns**. It expands the tiny v0.6 alphabet starter into ten explicit curriculum units and provides split-safe text data, full-epoch training planning, checkpoint warm-start support, and an independent skill-probe report.

The implementation continues the existing `nclm_unified` model. It does not create an alphabet model, a digit model, or any other separately trained model. The Transformer architecture, tokenizer, parameter count, and model lineage are unchanged from v0.6.

## Ten Stage 1 units

| Unit | Learning scope |
|---|---|
| 1. Uppercase alphabet | A–Z, letter names, positions, alphabetical and reverse order |
| 2. Lowercase alphabet and case | a–z, matching capital/small forms, case conversion |
| 3. Letter recognition and classification | Letter identity, vowels, consonants, uppercase/lowercase, look-alike pairs |
| 4. Digits and basic numbers | 0–9, names zero–twenty, tens, ordering and missing digits |
| 5. Mathematical and common symbols | +, −, ×, ÷, =, comparisons, percent, plus-minus and related symbols |
| 6. Punctuation | Period, comma, question/exclamation marks, colon, semicolon, quotes, brackets, hyphen and dash |
| 7. Special characters and whitespace | Keyboard symbols, slashes, braces, underscore, space, tab and line feed |
| 8. Character variations and selected Unicode | Accented letters, currency and other symbols, code points, and visually similar but distinct characters |
| 9. Simple sequences and patterns | Alphabet/digit continuations, skip patterns, reverse order and repeating groups |
| 10. Mixed character understanding | Printable ASCII character classes and mixed letter/digit/punctuation strings |

The built corpus contains 30 original documents: one document per unit in each of train, validation and test. The current generated corpus has 526 training examples, 502 validation examples, 502 test examples, and approximately 126.4 KB of UTF-8 text. Training documents also contain short question/answer practice patterns. The independent skill probe uses held-out question forms; the underlying character inventory is intentionally taught during training. Its nine test sequence patterns are separate from the training and validation pattern examples. These counts describe authored records, not model performance.

## Data and evaluation design

- `datasets/stage1_foundation_v0_7/manifest.jsonl` contains explicit provenance and curriculum metadata.
- The manifest uses the existing `load_text_manifest` loader and existing sequence builder.
- Each split has separate source groups. The same source group is never shared between train, validation and test.
- The optimizer receives only the training split. Validation is used for training monitoring. Test is only used by held-out evaluation.
- `foundation evaluate` runs a separate candidate-scoring skill probe and reports overall and per-unit accuracy. It scores the model's average byte log probability for short answer candidates. Those scores are not calibrated probabilities.
- The skill probe uses structured question prompts separate from the document prose. It tests whether the model can answer questions about character facts that it has been taught, rather than testing first exposure to unseen characters. The sequence unit is stricter: validation and test sequence patterns are separate from the training patterns, and the test patterns are also distinct from validation patterns. The skill probe is a diagnostic, not a guarantee of human-like understanding. Review per-unit accuracy and inspect failures before declaring the stage mastered.

### Text-only boundary

The UTF-8 byte tokenizer can represent ASCII and Unicode text, but v0.7 does **not** recognize pixels or rendered glyphs. In particular, it cannot yet read a photographed alphabet chart, compare glyph shapes across different fonts, or recognize handwriting. Those require a future neural vision pathway integrated into the same unified model. This milestone is written-character learning, not image OCR.

The selected Unicode examples are introductory, not exhaustive. Symbol meaning may depend on context.

## Environment checks

On Termux, from the extracted project directory:

```bash
python scripts/check_neural_backend.py
python -m pip install -e '.[dev,neural]'
python -m pytest -q
```

The package includes the generated Stage 1 dataset. Rebuild it deterministically with:

```bash
python -m nclm.cli foundation build \
  --out datasets/stage1_foundation_v0_7
```

Inspect the ten units:

```bash
python -m nclm.cli foundation list
```

## Plan the training run

The v0.7 corpus currently becomes 342 training sequence windows at context length 128. With batch size 2 and gradient accumulation 2, the current configuration needs 86 optimizer steps for one complete pass through the training windows. The `foundation plan` command recalculates this from the manifest and active training settings:

```bash
python -m nclm.cli foundation plan \
  --manifest datasets/stage1_foundation_v0_7/manifest.jsonl \
  --config configs/stage_b_v0_7.json \
  --epochs 5
```

For this bundled data, five full epochs correspond to 430 optimizer steps. If the generated data or configuration changes, use the plan output rather than assuming that step count remains the same.

## Train the same unified model

Warm-start from the latest compatible v0.6 unified checkpoint. In the user's earlier Termux layout, the Stage 2 checkpoint was:

`../nclm-stage-b-v0.6/artifacts/checkpoints/nclm_unified_v0_6_stage2.pt`

Use the correct path on the device. For example:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_7.json \
  --manifest datasets/stage1_foundation_v0_7/manifest.jsonl \
  --through-stage 1 \
  --initialize-from ../nclm-stage-b-v0.6/artifacts/checkpoints/nclm_unified_v0_6_stage2.pt \
  --epochs 5 \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_7_stage1.pt \
  --metrics artifacts/training/stage1_v0_7_metrics.json \
  --logs logs/stage1_v0_7_training.jsonl
```

`--initialize-from` loads compatible model weights only. It deliberately starts a new optimizer and step counter; it is not an exact resume. Use `--resume` only to continue the same v0.7 run with the same manifest, stage selection and optimization settings. Do not combine `--epochs` and `--max-steps`. The `--epochs` value is converted into a target total optimizer-step count from the actual training windows.

For an initial runtime smoke test, use `--epochs 1` and a new checkpoint path. That validates the path and device, but it is not the five-epoch training run required for the suggested Stage 1 baseline. The default checkpoint interval is 25 steps. When a run is interrupted, resume the same run with the same manifest/configuration and the same target epoch count, for example:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_7.json \
  --manifest datasets/stage1_foundation_v0_7/manifest.jsonl \
  --through-stage 1 \
  --epochs 5 \
  --resume artifacts/checkpoints/nclm_unified_v0_7_stage1.pt \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_7_stage1.pt \
  --metrics artifacts/training/stage1_v0_7_metrics.json \
  --logs logs/stage1_v0_7_training.jsonl
```

## Evaluate Stage 1

First evaluate next-token loss/perplexity on the held-out corpus:

```bash
python -m nclm.cli evaluate-neural \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_7_stage1.pt \
  --config configs/stage_b_v0_7.json \
  --manifest datasets/stage1_foundation_v0_7/manifest.jsonl \
  --split test \
  --through-stage 1 \
  --report artifacts/evaluations/stage1_v0_7_lm_test.json
```

Then run the independent skill probe:

```bash
python -m nclm.cli foundation evaluate \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_7_stage1.pt \
  --config configs/stage_b_v0_7.json \
  --split test \
  --report artifacts/evaluations/stage1_v0_7_skill_report.json
```

Also inspect the checkpoint integrity and metadata:

```bash
python -m nclm.cli checkpoint-info \
  artifacts/checkpoints/nclm_unified_v0_7_stage1.pt
```

## Suggested completion criteria

These are acceptance targets, not achieved results:

- At least 98% on uppercase/lowercase matching, letter classification and digit tasks.
- At least 95% on mathematical symbols, punctuation, special characters, sequences and mixed-character tasks.
- At least 90% on the selected Unicode tasks.
- No unit should be declared complete from aggregate accuracy alone; inspect its examples and failed cases.
- Held-out test material must not be used to train, select checkpoints, or tune training settings.
- Existing tests pass, checkpoint integrity is valid, and the v0.6 unified architecture/parameter count remain unchanged.

A falling loss is evidence that the model is fitting the corpus. It is not, by itself, evidence that the model has mastered symbols and patterns. Do not progress to Stage 2 until the held-out skill probe meets the agreed targets and weaknesses are reviewed.

## v0.7 file additions

- `nclm/curriculum/stage1_foundation.py` — ten-unit corpus, original split documents and skill tasks.
- `nclm/evaluation/stage1_foundation.py` — candidate-scoring evaluator and per-unit report.
- `configs/stage_b_v0_7.json` — unchanged model architecture with Stage 1-specific training/curriculum settings.
- `datasets/stage1_foundation_v0_7/` — generated documents, summary and provenance manifest.
- `tests/test_stage1_foundation_v0_7.py` — curriculum, split, evaluation and architecture checks.
