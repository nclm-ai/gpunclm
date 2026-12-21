# NCLM project status

## Current software release

**Software/package version:** `0.5.0`  
**Current development milestone:** `LV1 — Existing Dataset Foundation`  
**Existing model lineage retained:** `nclm_unified`, architecture version `0.2.0`; v0.4.1 text-model/training/checkpoint behavior is preserved.

v0.5.0 adds dataset catalog, existing-dataset importers, provenance records and manifest integrity checks. It is a data-infrastructure release, not a new Transformer architecture or visual-model training release. Source archives for third-party datasets are not bundled. Real-data acceptance requires acquisition, rights review, import and an audit on the user's selected dataset.

## Retained v0.4.1 model/training baseline

**Previous integrated model/training baseline:** `0.4.1`  
**Learning target:** `LV0 — Basic representations and neural processing`  
**Architecture version:** `0.2.0`  
**Model lineage:** `nclm_unified`

NCLM v0.4.1 is an execution/observability optimization release on top of the v0.4.0 integrated foundation. The Transformer architecture, tokenizer, dataset methodology and LV0 next-token objective remain unchanged.

| Milestone | Capability | Status |
|---|---|---|
| v0.1 | Unified neural architecture | Complete |
| v0.2 | Text Transformer | Complete |
| v0.3 | Text-training foundation | Complete |
| v0.4 | Checkpointing, safe loading, exact resume and CPU/CUDA support | Preserved |
| v0.4.1 | AMP option, CUDA batch transfers, training dashboard, performance metrics and benchmark runner | Preserved; target Colab GPU benchmark pending |
| v0.5.0 | LV1 existing-dataset catalog, importers, provenance and audit foundation | Implemented; actual dataset acquisition and audit pending |

## Active LV0 workflow

- Use `configs/nclm_v0_4_1.json` for new experiments.
- Keep `configs/nclm_v0_4.json` for legacy behavior and exact compatibility.
- Use `scripts/prepare_lv0_tinystories.py` to prepare or restore a provenance-aware LV0 manifest.
- Use `python -m nclm.cli train-neural` with a separate v0.4.1 checkpoint path.
- Use `scripts/benchmark_training.py` to compare the original v0.4.0 source tree with v0.4.1 under matched conditions.
- Follow [`guides/NCLM_LV0_V0_4_1_COLAB_GPU_GUIDE.md`](guides/NCLM_LV0_V0_4_1_COLAB_GPU_GUIDE.md) for Colab and Drive.

## Performance status

FP32 remains the default. FP16 AMP, GradScaler checkpoint state, optional pinned memory/non-blocking transfer, configurable validation/checkpoint intervals and live telemetry are implemented. The local implementation host had CPU-only PyTorch and no `nvidia-smi`, so CUDA/T4 performance and FP16 stability are not yet verified. The bundled CPU smoke comparison did not show a speedup and is not a representative throughput benchmark.

## Checkpoint handling

The v0.4.0 checkpoint format version 1 remains readable. `scaler_state` is optional; legacy files without it load normally. Exact resume requires matching the stored training signature. `--initialize-from` loads only compatible model weights and starts a new optimizer and step count.

## Separate retained workstreams

- Visual Alphabet Stage 1 Phase 1.1 remains a separate experiment, not joint text-image training.
- Older Stage A / Stage B materials remain archived for provenance.
- `docs/reference/` contains target designs and is not proof of current implementation.

## v0.5.0 dataset foundation boundary

The current visual classifier remains the existing 52-letter experiment. HASYv2 imports are stored as a separate 369-class symbol dataset and are not yet wired to that classifier. No new training objective, model output head or architecture has been added. See [`MILESTONE_V0_5_0_LV1_EXISTING_DATASET_FOUNDATION.md`](MILESTONE_V0_5_0_LV1_EXISTING_DATASET_FOUNDATION.md).

## Release boundary

v0.4.1 is a training-system performance/measurement release, not a new architecture or a claim that LV0 has learned broad language competence. Measured language quality still depends on the selected corpus, training schedule and held-out evaluation.
