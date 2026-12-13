# NCLM — Stage A v0.2 + Stage B v0.7 Unified Neural Prototype

A small visual-recognition baseline and a unified Transformer prototype. Stage B v0.7 completes the first ten-unit foundation-learning stage; Stage 1 Phase 1.1 adds 52-class handwritten visual alphabet recognition to the same `nclm_unified` model and shared Transformer backbone. Lessons and modalities are training phases and internal pathways, not separate models.

> **Status:** Stage A v0.2 is an experimental nearest-centroid image baseline. Stage B v0.2 implements the unified text Transformer, v0.3 adds provenance-aware training, v0.4 adds checkpoint/resume, v0.5 adds held-out evaluation and generation, v0.6 adds an eight-stage English starter curriculum, and v0.7 adds a complete ten-unit Stage 1 symbols-and-patterns foundation, epoch-based planning and skill-level evaluation. Stage B remains a small CPU-first prototype, not a capable English tutor or ChatGPT-level model.

## Stage B — Unified Neural Core and English Foundations

Stage B uses one `NCLMUnifiedTransformer` with one shared backbone and the `nclm_unified` model lineage. The v0.6/v0.7 language curriculum trains that model with text next-token prediction. Phase 1.1 adds an internal image patch pathway and 52-way visual head that use the exact same shared Transformer blocks. It does not create a separate visual model. Audio, speech and video pathways remain future work.

| Milestone | Implemented scope |
|---|---|
| v0.1 | Unified model architecture and tensor contracts |
| v0.2 | PyTorch Transformer, byte tokenizer, causal forward pass and next-token loss |
| v0.3 | Provenance-aware text manifest, split isolation, token windows, batching, AdamW training and validation |
| v0.4 | Persistent model/optimizer checkpoints, integrity checks and resumable training |
| v0.5 | Held-out evaluation, perplexity and controlled text generation |
| v0.6 | Eight-stage English foundations starter corpus, stage-aware replay training and weights-only warm start |
| v0.7 | Ten-unit Stage 1 symbols-and-patterns foundation, epoch-based training plan and per-unit skill evaluation |
| Stage 1 Phase 1.1 | EMNIST ByClass 52-class handwritten visual alphabet, shared-backbone image path, visual training/evaluation and checkpoint resume |

See [`docs/STAGE_B_V0_5.md`](docs/STAGE_B_V0_5.md), [`docs/STAGE_B_V0_6.md`](docs/STAGE_B_V0_6.md), and [`docs/STAGE_B_V0_7.md`](docs/STAGE_B_V0_7.md) for the procedures. The text tokenizer and existing `0.2.0` architecture configuration remain compatible. Phase 1.1 adds `visual_*` parameters internally; old text-only checkpoint weights still load into the same shared model with fresh visual parameters, while new checkpoints persist both pathways.

**Two different checkpoint operations:** `--resume` restores model, optimizer, scheduler, RNG and training progress for the exact same dataset/stage/settings. `--initialize-from` loads only compatible model weights into a new run; it starts a fresh optimizer and step counter. Use the latter when moving from the v0.5 sample corpus to the v0.6 curriculum or when advancing the curriculum to a new stage.

## Stage B v0.6 — English curriculum quick start

The package includes 92 original short documents: 76 training, 8 validation, and 8 test. The eight stages progress from A–Z, spelling, vocabulary, sentences and grammar to reading, conversation and short writing.

```bash
# Inspect the learning plan
python -m nclm.cli curriculum list

# Rebuild the bundled corpus if required
python -m nclm.cli curriculum build --out datasets/english_curriculum_v0_6

# Verify PyTorch and run the tests
python scripts/check_neural_backend.py
python -m pytest -q
```

Warm-start from a compatible v0.5 checkpoint and begin with the alphabet stage:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_6.json \
  --manifest datasets/english_curriculum_v0_6/manifest.jsonl \
  --initialize-from ../nclm-stage-b-v0.5/artifacts/checkpoints/nclm_unified_latest.pt \
  --through-stage 1 \
  --max-steps 20 \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_6.pt
```

Advance to stage 2 by initializing from the previous stage checkpoint and setting `--through-stage 2`. That selection includes stages 1 and 2, providing replay of earlier material. Save each stage to a new checkpoint path. See [`docs/STAGE_B_V0_6.md`](docs/STAGE_B_V0_6.md) for all commands and the exact difference between warm-start and resume.

The curriculum is a starter corpus, not a complete language course. The model's byte tokenizer does not provide pronunciation or speech learning, and low training loss or perplexity does not prove that a student or model has mastered English.


## Stage B v0.7 — Complete Stage 1 foundation learning

Stage B v0.7 expands the first stage into ten units: uppercase alphabet, lowercase and case matching, letter classification, digits and numbers, mathematical/common symbols, punctuation, special characters and whitespace, selected Unicode and look-alikes, simple sequences, and mixed-character understanding. It includes a 30-document corpus (526 train, 502 validation and 502 test examples) and an independent per-unit skill probe.

```bash
# Inspect and rebuild the Stage 1 corpus
python -m nclm.cli foundation list
python -m nclm.cli foundation build --out datasets/stage1_foundation_v0_7

# Calculate optimizer steps for five full corpus passes
python -m nclm.cli foundation plan \
  --manifest datasets/stage1_foundation_v0_7/manifest.jsonl \
  --config configs/stage_b_v0_7.json \
  --epochs 5

# Run the existing test suite
python -m pytest -q
```

Warm-start the same unified model from the compatible v0.6 Stage 2 checkpoint (adjust the relative path to your local folder) and train on Stage 1 for five full epochs:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_7.json \
  --manifest datasets/stage1_foundation_v0_7/manifest.jsonl \
  --through-stage 1 \
  --initialize-from ../nclm-stage-b-v0.6/artifacts/checkpoints/nclm_unified_v0_6_stage2.pt \
  --epochs 5 \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_7_stage1.pt \
  --metrics artifacts/training/stage1_v0_7_metrics.json
```

After training, run `foundation evaluate` for per-unit skill accuracy and `evaluate-neural` for held-out next-token loss/perplexity. See [`docs/STAGE_B_V0_7.md`](docs/STAGE_B_V0_7.md) for all commands, acceptance targets and limitations. Stage 1 is text-encoded character learning only: image-based glyph/font recognition is not implemented in v0.7.

## Stage 1 Phase 1.1 — Visual alphabet recognition

Phase 1.1 adds 52 distinct classes (`A`–`Z` and `a`–`z`) using handwritten EMNIST ByClass. It preserves the raw ByClass labels and original test split, ignores numeric labels in its 52-class view, fixes EMNIST image orientation, and generates reproducible manifests and per-class statistics. Raw and processed data are not bundled.

```bash
# Download the official NIST archive and README
python -m nclm.cli visual-alphabet download

# Prepare 52-class split manifests, quality report and real sample preview
python -m nclm.cli visual-alphabet prepare --validation-ratio 0.1 --seed 20261212
python -m nclm.cli visual-alphabet inspect

# Small smoke run (the config uses device=auto: CUDA if available, otherwise CPU)
python -m nclm.cli visual-alphabet train \
  --config configs/stage1_phase1_1_visual_alphabet_smoke.json

# Full data training and held-out evaluation; explicitly require CUDA when desired
python -m nclm.cli visual-alphabet train --config configs/stage1_phase1_1_visual_alphabet.json --device cuda
python -m nclm.cli visual-alphabet evaluate --checkpoint artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt --device cuda
python -m nclm.cli visual-alphabet predict path/to/letter.png --checkpoint artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt
```

The visual-alphabet CLI now prints flushed, notebook-friendly progress updates for downloads, archive extraction, image hashing, array and manifest preparation, dataset inspection, training batches, validation/evaluation batches, and checkpoint saves. For example, `!python -m nclm.cli visual-alphabet train --config configs/stage1_phase1_1_visual_alphabet.json --device cuda` reports the active epoch/batch, percentage, average loss, throughput, elapsed time and ETA; no `tqdm` dependency is required. `device=auto` selects CUDA when available and otherwise falls back to CPU; `--device cuda` requires a working CUDA runtime. Phase 1.1 checkpoints can be resumed across CPU/CUDA, with device-specific floating-point results not guaranteed to be bit-identical. This GPU upgrade applies to the visual-alphabet path; the separate Stage B text-token training loop remains CPU-only. The official NIST dataset terms were not verified sufficiently to assert a license; do not redistribute raw or derived data until the terms are reviewed. No sample counts or model results are reported until a real download, preparation, training, and test evaluation have been run.

Read [`docs/STAGE1_PHASE1_1_VISUAL_ALPHABET.md`](docs/STAGE1_PHASE1_1_VISUAL_ALPHABET.md) and [`docs/COLAB_GPU.md`](docs/COLAB_GPU.md) for model design and the Google Colab + Drive workflow.

## Stage A scope

This package is **Stage A v0.2**. It retains the v0.1 feature extractor and checkpoint compatibility while adding an experimental v2 representation with seven geometry descriptors. The classifier remains a nearest-centroid baseline; this is not the unified multimodal NCLM neural model.

Included:
- PNG/JPEG input validation and grayscale normalization.
- Synthetic image generation for circle, square, triangle, rectangle, star and A–E.
- Train/validation/test separation with a manifest.
- Feature extraction and a nearest-centroid classifier.
- Prediction response with label, distance, heuristic score and abstention.
- Task-level cognitive state and bounded in-memory working memory.
- Versioned JSONL learning records with provenance fields.
- JSONL operational logs and evaluation metrics, including a confusion matrix.
- Unit and integration tests.

Not included in the Stage A nearest-centroid baseline: persistent semantic/episodic retrieval, speech, autonomous task loops, external tools, model self-modification, online weight updates, or MCR-MoE. Handwritten visual alphabet learning is implemented separately in the Stage 1 Phase 1.1 neural pathway.

## Requirements

- Python 3.10 or newer (3.11/3.12 recommended).
- `numpy` and `Pillow`.
- `pytest` for the test suite.
- PyTorch is optional for the Stage A baseline; Stage B text and Stage 1 Phase 1.1 visual neural training require it.
- CPU-only execution is sufficient for Stage A. Neural training performance depends on the target hardware and dataset.

## Quick start — Linux / macOS / Termux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'

# Generate synthetic data (train / validation / held-out test)
python -m nclm.cli dataset generate --out datasets/generated

# Train the Stage A baseline
python -m nclm.cli train --dataset datasets/generated --output artifacts/models/stage_a_v0_1.json

# Evaluate only on held-out test data
python -m nclm.cli evaluate --model artifacts/models/stage_a_v0_1.json --dataset datasets/generated --split test

# Predict an image
python -m nclm.cli predict path/to/image.png --model artifacts/models/stage_a_v0_1.json

# Run unit and integration tests
python -m pytest
```

### Train the v0.2 feature experiment

The v1 extractor remains the default for compatibility. To train v2, select it explicitly:

```bash
python -m nclm.cli train \
  --dataset datasets/generated \
  --feature-version nclm-hog-projection-geometry-v2

python -m nclm.cli evaluate \
  --model artifacts/models/stage_a_v0_2.json \
  --dataset datasets/generated \
  --split test \
  --report artifacts/evaluations/stage_a_v0_2_test_metrics.json
```

When `--output` is omitted, the CLI selects a version-specific default checkpoint: `stage_a_v0_1.json` for v1 and `stage_a_v0_2.json` for v2. See [`docs/STAGE_A_V0_2.md`](docs/STAGE_A_V0_2.md) for the feature definitions, compatibility rules, and comparison procedure.

### Historical Stage B v0.4 sample-corpus smoke test

For the original tiny sample dataset, explicitly select the v0.5 configuration and manifest. This keeps the old checkpoint lineage and dataset selection separate from the new English curriculum defaults:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_5.json \
  --manifest datasets/text_sample/manifest.jsonl \
  --max-steps 2 \
  --save-every-steps 1 \
  --checkpoint artifacts/checkpoints/nclm_unified_sample_v0_5.pt
```

Inspect that checkpoint with `checkpoint-info`. Exact resume requires the same manifest and training settings; choose another output path or explicitly request overwrite when starting a new run. The sample corpus is for software tests, not language learning.

### Stage B v0.5 — held-out evaluation and text generation

The v0.5 commands remain available for the legacy sample-corpus experiment. Always pass the matching v0.5 manifest and configuration when continuing that historical run:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_5.json \
  --manifest datasets/text_sample/manifest.jsonl \
  --resume artifacts/checkpoints/nclm_unified_latest.pt \
  --checkpoint artifacts/checkpoints/nclm_unified_latest.pt \
  --max-steps 20
```

Evaluate the v0.5 sample corpus:

```bash
python -m nclm.cli evaluate-neural \
  --checkpoint artifacts/checkpoints/nclm_unified_latest.pt \
  --config configs/stage_b_v0_5.json \
  --manifest datasets/text_sample/manifest.jsonl \
  --split test
```

Generate a text continuation from the same checkpoint:

```bash
python -m nclm.cli generate-text \
  --checkpoint artifacts/checkpoints/nclm_unified_latest.pt \
  --config configs/stage_b_v0_5.json \
  --prompt "NCLM is" \
  --max-new-tokens 40
```

For sampling, add `--temperature 0.8 --top-k 40 --seed 123`. Greedy generation is the default. The current model is a small text-only prototype; generated output may be incoherent and does not demonstrate general language competence. Perplexity comparisons are meaningful only with the same held-out corpus and tokenizer. See [`docs/STAGE_B_V0_5.md`](docs/STAGE_B_V0_5.md).

### Stage B v0.6 — progressive curriculum training

The v0.6 default configuration is `configs/stage_b_v0_6.json`. Use `--through-stage 1` for alphabet lessons; later values include all earlier stages for replay. When the selected training corpus changes, initialize from the prior checkpoint instead of using exact resume:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_6.json \
  --manifest datasets/english_curriculum_v0_6/manifest.jsonl \
  --initialize-from artifacts/checkpoints/nclm_unified_v0_6.pt \
  --through-stage 2 \
  --max-steps 20 \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_6_stage2.pt
```

This restores the existing model weights but starts a fresh optimizer and step counter. `--resume` is for continuing the same stage run with an unchanged dataset selection and training configuration.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m nclm.cli dataset generate --out datasets/generated
python -m nclm.cli train --dataset datasets/generated --output artifacts/models/stage_a_v0_1.json
python -m nclm.cli evaluate --model artifacts/models/stage_a_v0_1.json --dataset datasets/generated --split test
python -m pytest
```

## Recommended first run

Use the commands above with the default data sizes. Inspect:
- `datasets/generated/manifest.jsonl` — per-example provenance and split.
- `artifacts/models/stage_a_v0_1.json` — model metadata and class prototypes.
- `artifacts/evaluations/test_metrics.json` — held-out metrics.
- `artifacts/learning_records.jsonl` — traceable evaluation predictions.
- `logs/events.jsonl` — structured run events.

The exact accuracy depends on fonts available on the machine and generated variations. Do not hard-code or advertise an accuracy target until you have run the held-out evaluation on your own environment. Record the dataset manifest and model file alongside every reported result.

## CLI help

```bash
python -m nclm.cli --help
python -m nclm.cli dataset generate --help
python -m nclm.cli train --help
python -m nclm.cli evaluate --help
python -m nclm.cli predict --help
python -m nclm.cli train-neural --help
python -m nclm.cli checkpoint-info --help
python -m nclm.cli evaluate-neural --help
python -m nclm.cli generate-text --help
python -m nclm.cli curriculum --help
python -m nclm.cli curriculum build --help
```

See [`docs/STAGE_A_STATUS.md`](docs/STAGE_A_STATUS.md) for the Stage A status. See [`docs/STAGE_B_V0_1.md`](docs/STAGE_B_V0_1.md) for the neural-core design, [`docs/STAGE_B_V0_2.md`](docs/STAGE_B_V0_2.md) for the model implementation, [`docs/STAGE_B_V0_3.md`](docs/STAGE_B_V0_3.md) for data/training, and [`docs/STAGE_B_V0_4.md`](docs/STAGE_B_V0_4.md) for checkpoints/resume.

## Repository layout

```text
nclm/
├── nclm/                 # application package
│   ├── core/             # versions, config and shared contracts
│   ├── perception/       # image input adapter and normalization
│   ├── visual_cognition/ # handcrafted feature representation
│   ├── neural/           # Stage A baseline and unified Transformer
│   ├── training/         # Stage B text and Phase 1.1 visual training pipelines
│   ├── curriculum/       # staged English foundations corpus and builder
│   ├── checkpoints/      # atomic checkpoint save/load/integrity manager
│   ├── cognitive_state/  # current task state and checkpoints
│   ├── memory/working/   # bounded, in-process working memory
│   ├── learning/         # versioned records and provenance
│   ├── evaluation/       # metrics, dataset evaluation and reports
│   ├── observability/    # structured JSONL event logging
│   └── cli.py            # command-line interface
├── configs/              # Stage A, Stage B and Phase 1.1 settings
├── datasets/             # EMNIST visual alphabet, generated images, English curriculum
├── artifacts/            # models, reports and learning records
├── logs/                 # structured event logs
├── scripts/              # convenience scripts
├── docs/                 # implementation and safety notes
└── tests/                # Stage A automated checks
```

## Safety and data handling

- Generated data is synthetic and contains no user photographs.
- `predict` accepts local image files and does not upload them.
- `learning_records.jsonl` stores metadata and an image reference; it does not copy image bytes.
- Avoid committing private images, `.env` files, logs containing personal information, or large generated datasets.
- The model does not update its own parameters during prediction or memory writes.
- Never connect future external-action tools without explicit permissions and bounded controls.

## Stage A acceptance checklist

- [ ] Dependencies install in a clean virtual environment.
- [ ] Dataset generation creates train, validation and test examples with a manifest.
- [ ] Train command produces a versioned model artifact.
- [ ] Evaluate command reports overall and per-class metrics plus confusion matrix.
- [ ] Predict command returns a structured result and can abstain.
- [ ] Learning records preserve source, timestamp, model version, prediction, confidence and evaluation split.
- [ ] Cognitive state can be saved and restored.
- [ ] Working memory enforces its configured capacity.
- [ ] `python -m pytest` passes.
- [ ] Results are recorded honestly; the held-out test set is not used for training or threshold fitting.

A passing test suite means the software checks pass. It does **not** by itself prove that recognition generalizes well. Evaluate and document real results before marking Stage A validated.

## License

See `LICENSE`. The project files are provided as an engineering starter; generated datasets and third-party fonts retain their own applicable terms. This baseline does not bundle third-party font files.

## Visual alphabet V2 — improve difficult case-sensitive characters

The optional V2 training recipe adds original external handwriting (T-H-E Version VI English subset), training-only affine augmentation, focal loss and a small hard-pair margin for confusing glyph pairs. It keeps the existing `nclm_unified` Transformer model configuration and writes a new candidate checkpoint; it does not overwrite the prior Phase 1.1 checkpoint or alter EMNIST validation/test data.

See [`docs/VISUAL_ALPHABET_V2.md`](docs/VISUAL_ALPHABET_V2.md) for dataset rights requirements, CSV import validation, the V2 Colab commands and promotion criteria. The T-H-E CSV itself is intentionally not bundled; check its reuse terms with the dataset authors before using it.
