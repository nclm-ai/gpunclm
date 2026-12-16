# NCLM project status

## Current integrated release

**Package version:** `0.4.0`  
**Learning target:** `LV0 — Basic representations and neural processing`  
**Architecture version:** `0.2.0`  
**Model lineage:** `nclm_unified`

NCLM v0.4.0 integrates the four foundation milestones. The model architecture remains the v0.2 Transformer; v0.3 added text training; v0.4 adds verifiable checkpoint persistence and resume.

| Milestone | Capability | Status |
|---|---|---|
| v0.1 | Unified neural architecture | Complete |
| v0.2 | Text Transformer | Complete |
| v0.3 | Text-training foundation | Complete |
| v0.4 | Checkpointing, safe loading, recovery and reproducible resume | Implemented; 35 focused device/training/checkpoint tests pass, 1 CUDA-only test skipped on CPU host |

## Active LV0 workflow

- Use `configs/nclm_v0_4.json` for the integrated configuration.
- Use `scripts/prepare_lv0_tinystories.py` to prepare a bounded TinyStories sample with provenance-aware JSONL manifests.
- Use `python -m nclm.cli train-neural` with an explicit checkpoint path.
- Use `checkpoint-info`, `evaluate-neural` and `generate-text` to inspect and evaluate saved runs.
- Follow [`guides/NCLM_LV0_V0_4_COLAB_DRIVE_GUIDE.md`](guides/NCLM_LV0_V0_4_COLAB_DRIVE_GUIDE.md) for a Markdown-only Google Colab GPU + Google Drive workflow.

## Runtime limitation

The active text trainer supports CPU and NVIDIA CUDA. The v0.4 config selects `device="auto"`, which prefers CUDA when available and falls back to CPU. Training, validation, evaluation and generation share the selected device. Colab GPU execution is documented in the v0.4 Drive guide.

## Separate retained workstreams

- Visual Alphabet Stage 1 Phase 1.1 remains a separate experiment, not joint text-image training.
- Older Stage A / Stage B materials remain archived for provenance and are not active model releases.
- `docs/reference/` contains target designs and is not proof of current implementation.

## Release boundary

NCLM v0.4.0 is the integrated LV0 foundation release, not the final NCLM v1.0 model. Broad language competence depends on training scale and data; multimodal and cognitive capabilities remain future work.
