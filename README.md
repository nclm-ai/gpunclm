# NCLM — Unified Neural Model (v0.3)

NCLM is an experimental unified neural-model project built around one continuing model lineage (`nclm_unified`) and one shared Transformer backbone. The current release baseline is **v0.3 — Text-training foundation**. The next engineering milestone is **v0.4 — Checkpointing, saving, loading, recovery and reproducible training**.

The model is a small research prototype, not a general-purpose assistant or a proven language-understanding system. Passing software tests demonstrates implementation behavior, not broad model capability.

## Active milestone register

| Version | Development milestone | Status |
|---|---|---|
| v0.1 | Unified neural architecture | Complete |
| v0.2 | Text Transformer | Complete |
| v0.3 | Text-training foundation | Final baseline |
| v0.4 | Checkpointing, saving, loading, recovery and reproducible training | Next |

The authoritative definitions and acceptance gates are in [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Current model

| Setting | Value |
|---|---:|
| Model lineage | `nclm_unified` |
| Architecture version | `0.2.0` |
| Tokenizer | UTF-8 byte-level `utf8_byte_v1` |
| Vocabulary | 259 IDs (bytes 0–255, PAD 256, BOS 257, EOS 258) |
| Hidden size | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Feed-forward | SwiGLU, inner width 512 |
| Context length | 128 |
| Trainable parameters | 1,090,048 |

These values describe the instantiated prototype configuration; they are not performance claims.

## Quick start — v0.3 text-training foundation

Install on a platform with a compatible PyTorch build:

```bash
python -m pip install --upgrade pip
python -m pip install -e '.[neural,dev]'
python scripts/check_neural_backend.py
```

Run the active test suite:

```bash
python -m pytest -q
```

Run the tiny project-authored smoke corpus:

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_3.json \
  --manifest datasets/text_sample/manifest.jsonl \
  --max-steps 10 \
  --metrics artifacts/training/nclm_v0_3_metrics.json \
  --logs logs/nclm_training.jsonl
```

The default v0.3 path writes a metrics report and JSONL training events. It does not write a model checkpoint. The smoke corpus contains two training documents, one validation document and one held-out test document. It is designed only to verify data loading and training mechanics; it is far too small to demonstrate useful language ability.

## v0.4 groundwork

The source snapshot already contains `nclm/checkpoints/manager.py` and optional checkpoint/resume logic in `nclm/training/loop.py`. These are retained as candidate groundwork from an earlier development branch. They are not enabled by the default v0.3 command and have not yet been accepted as the new v0.4 release. See [`docs/MILESTONE_V0_4_CHECKPOINTING_RECOVERY.md`](docs/MILESTONE_V0_4_CHECKPOINTING_RECOVERY.md).

## Separate visual-alphabet experiment

The repository also contains a handwritten visual-alphabet pathway using EMNIST and optional auxiliary writer data. Its Colab GPU instructions and experiment report are kept separate from the v0.1–v0.4 software milestone register:

- [`docs/experiments/visual_alphabet/STAGE1_PHASE1_1_VISUAL_ALPHABET.md`](docs/experiments/visual_alphabet/STAGE1_PHASE1_1_VISUAL_ALPHABET.md)
- [`docs/experiments/visual_alphabet/COLAB_GPU.md`](docs/experiments/visual_alphabet/COLAB_GPU.md)
- [`docs/experiments/visual_alphabet/VISUAL_ALPHABET_V2.md`](docs/experiments/visual_alphabet/VISUAL_ALPHABET_V2.md)

The visual path uses the same shared Transformer blocks, but the archived visual-alphabet experiments do not demonstrate joint text-image training or cross-modal understanding. The text training loop currently supports CPU only; Colab CUDA is used by the separate visual-alphabet trainer.

## Project layout

```text
.
├── configs/
│   ├── nclm_v0_1.json
│   ├── nclm_v0_2.json
│   ├── nclm_v0_3.json
│   └── stage1_phase1_1_visual_alphabet*.json
├── datasets/
│   └── text_sample/                 # tiny authored smoke corpus
├── docs/
│   ├── ROADMAP.md                   # active milestone register
│   ├── ARCHITECTURE.md
│   ├── PROJECT_STATUS.md
│   ├── MILESTONE_V0_*.md
│   ├── experiments/visual_alphabet/
│   ├── reference/
│   └── archive/legacy_foundation/
├── nclm/                            # unified model, training and supporting code
├── notebooks/                       # visual-alphabet Colab notebooks
├── scripts/
└── tests/
```

## Development environment notes

- Text training is CPU-first and currently rejects non-CPU devices.
- `scripts/check_neural_backend.py` confirms PyTorch can import and run a CPU tensor operation; it does not prove Android/Termux compatibility.
- Termux/Android compatibility must be checked on the actual device. A supported Linux CPU/GPU runtime or cloud environment may be needed for neural training.
- Keep real datasets, private text, model checkpoints, credentials and sensitive logs out of source control.
- Verify data licences and permission basis before using or redistributing third-party data.

## Legacy compatibility

Earlier Stage A / Stage B documents are archived under `docs/archive/legacy_foundation/`. Older baseline and curriculum implementation modules plus focused historical tests remain in the source snapshot for reproducibility, but they are not registered as active CLI commands or milestones. Do not use archived documents as the current roadmap.

The NCLM architecture/curriculum reference documents are in [`docs/reference/`](docs/reference/README.md). They describe target capabilities and design principles, not features already demonstrated by this release.
