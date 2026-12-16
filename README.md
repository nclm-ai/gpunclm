# NCLM — Unified Neural Model (v0.4.0)

NCLM v0.4.0 is the integrated **LV0 foundation release**. It combines the four engineering milestones: unified architecture (v0.1), text Transformer (v0.2), text-training foundation (v0.3), and checkpointing/recovery (v0.4).

This is a small research prototype, not a general-purpose assistant or a proven language-understanding system. Passing software tests demonstrates implementation behavior, not broad model capability.

## One model version sequence

| Model version | Development objective | Learning objective |
|---|---|---|
| v0.1 | Unified neural architecture | LV0.1 — Basic representations and neural processing contracts |
| v0.2 | Text Transformer | LV0.2 — Token processing, embeddings and attention |
| v0.3 | Text-training foundation | LV0.3 — Basic text patterns and next-token prediction |
| v0.4 | Checkpointing, saving, loading, recovery and reproducible training | LV0.4 — Preserve learned representations and resume training |

**NCLM v0.4.0 = v0.1 + v0.2 + v0.3 + v0.4.** This is the completed LV0 software foundation, not the final NCLM v1.0 model.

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
| Text training device | CPU + NVIDIA CUDA (`auto` prefers CUDA when available) |

The tokenizer is fixed byte-level tokenization; it is not a learned BPE/word tokenizer. Token embeddings and attention weights are learned by the model during next-token training.

## Google Colab + Google Drive guide (Markdown only)

Follow [`docs/guides/NCLM_LV0_V0_4_COLAB_DRIVE_GUIDE.md`](docs/guides/NCLM_LV0_V0_4_COLAB_DRIVE_GUIDE.md). No project `.ipynb` is required. The guide uses a blank Colab GPU runtime to run commands and Python snippets, stores persistent data/checkpoints/reports in Google Drive, and runs LV0 text training on CUDA with CPU fallback.

## Quick start

Install the package on a supported Python environment with PyTorch:

```bash
python -m pip install -e '.[neural,dev]'
python scripts/check_neural_backend.py
python -m nclm.cli --version
python -m pytest -q
```

Prepare a bounded TinyStories sample (requires the optional Hugging Face `datasets` package):

```bash
python -m pip install -e '.[data]'
python scripts/prepare_lv0_tinystories.py \
  --output-root datasets/lv0_tinystories \
  --max-records 10000 \
  --seed 20261215
```

The TinyStories dataset card declares CDLA-Sharing-1.0. Read and comply with its terms before use or redistribution. The script records that declared license and marks legal review as required; it does not grant usage rights.

Run a checkpointed LV0 training session:

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device auto \
  --max-steps 100 \
  --checkpoint artifacts/checkpoints/nclm_lv0_v0_4_latest.pt \
  --save-every-steps 5 \
  --metrics artifacts/training/nclm_lv0_v0_4_metrics.json \
  --logs logs/nclm_lv0_v0_4_training.jsonl
```

Resume to a target total of 200 steps (not 200 additional steps):

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device auto \
  --max-steps 200 \
  --resume artifacts/checkpoints/nclm_lv0_v0_4_latest.pt \
  --checkpoint artifacts/checkpoints/nclm_lv0_v0_4_latest.pt \
  --save-every-steps 5 \
  --metrics artifacts/training/nclm_lv0_v0_4_resume_metrics.json \
  --logs logs/nclm_lv0_v0_4_resume.jsonl
```

Inspect/evaluate/generate:

```bash
python -m nclm.cli checkpoint-info artifacts/checkpoints/nclm_lv0_v0_4_latest.pt
python -m nclm.cli evaluate-neural --config configs/nclm_v0_4.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --checkpoint artifacts/checkpoints/nclm_lv0_v0_4_latest.pt \
  --split validation --device auto --report artifacts/evaluations/lv0_validation.json
python -m nclm.cli generate-text --config configs/nclm_v0_4.json \
  --checkpoint artifacts/checkpoints/nclm_lv0_v0_4_latest.pt \
  --prompt 'Once upon a time' --max-new-tokens 80 --device auto
```

Use the test split only for final reporting after training choices are fixed.

## Bundled smoke dataset

`datasets/text_sample/` contains two training documents, one validation document and one held-out test document. It is project-authored smoke data to verify software execution. It is not enough to demonstrate meaningful language capability.

## Separate visual-alphabet research

Visual Alphabet Stage 1 Phase 1.1 remains a separate experiment with its own data and training path. It is not joint text-image training and is not part of LV0. The visual experiment source and reports are retained under `configs/`, `datasets/` and `docs/experiments/visual_alphabet/` for provenance. No notebook is required for the LV0 workflow.

## Project safety and data handling

- Do not commit downloaded corpora, private text, credentials, training checkpoints or generated logs.
- Check source licenses and provenance before training or redistribution.
- Keep train, validation and test splits isolated.
- Keep checkpoints, metrics and logs separate.
- Resume requires the same architecture, tokenizer, dataset manifest and optimization settings; the target total step count may increase. Device changes are allowed, but cross-device results may not be bit-identical.
- The text trainer supports CPU and NVIDIA CUDA. `auto` prefers CUDA when available; `--device cuda` requires it explicitly.

See [`docs/LV0_SCOPE.md`](docs/LV0_SCOPE.md), [`docs/ROADMAP.md`](docs/ROADMAP.md), and [`docs/MILESTONE_V0_4_CHECKPOINTING_RECOVERY.md`](docs/MILESTONE_V0_4_CHECKPOINTING_RECOVERY.md) for the active release boundaries and evidence.
