# NCLM engineering milestone register

| Software release | Development objective | Learning objective | Status |
|---|---|---|---|
| **v0.1** | Unified neural architecture | LV0.1 — Basic representations and neural processing contracts | Complete |
| **v0.2** | Text Transformer | LV0.2 — Token processing, embeddings and attention | Complete |
| **v0.3** | Text-training foundation | LV0.3 — Basic text patterns and next-token prediction | Complete |
| **v0.4.0** | Checkpointing, safe load, recovery and reproducibility | LV0.4 — Preserve learned representations and resume training | Preserved baseline |
| **v0.4.1** | GPU execution, AMP option, dashboard, transfer and benchmark improvements | Same LV0 objective; no new learning stage | Implemented; target Colab GPU validation pending |

## v0.5.0 — LV1 Existing Dataset Foundation

| Software release | Development objective | Learning objective | Status |
|---|---|---|---|
| **v0.5.0** | Existing dataset catalog, provenance, importers, manifest checks and split-leakage audits | LV1 data foundation only; no visual-model training in this version | Software implementation complete; real-data acceptance pending |

The release preserves the v0.4.1 Transformer and training stack. It adds a HASYv2 fold importer, a generic ImageFolder importer for sources that already provide train/validation/test splits, and an audit CLI. No synthetic training data is created. Dataset terms are tracked per source; unknown permissions remain flagged for review.

The v0.5.0 importer does not connect HASYv2's 369 classes to the existing 52-output visual head. That model integration and any additional visual training belong to later LV1 milestones.

## v0.4.1 boundary

NCLM v0.4.1 builds on the integrated v0.4.0 implementation. It retains `nclm_unified`, architecture version `0.2.0`, parameter structure, `utf8_byte_v1`, dataset methodology and next-token objective. Its main additions are opt-in FP16, GradScaler state persistence, pinned/non-blocking CUDA batch transfers, tunable validation/checkpoint intervals, live GPU telemetry, JSONL timing metrics and controlled v0.4.0/v0.4.1 benchmark tooling.

See `docs/MILESTONE_V0_4_1_GPU_PERFORMANCE_OPTIMIZATION.md` for implementation choices, tests and honestly bounded measurements.

## Runtime boundary

The implementation supports CPU and CUDA. FP32 remains the default. FP16 requires CUDA and must be validated on the target GPU. The current development host had CPU-only PyTorch, so it does not establish Tesla T4 performance or stability. The Google Colab workflow is documented in `docs/guides/NCLM_LV0_V0_4_1_COLAB_GPU_GUIDE.md`.

## Learning boundary

The LV0 training objective remains next-token prediction on text. It does not add instruction tuning or broad reasoning. The current UTF-8 byte tokenizer has 259 IDs and is fixed; the model learns its embedding and attention parameters through training. It does not train a BPE or word-level vocabulary.

## Future work

No later LV1 visual-model training milestone is declared complete here. v0.5.1+ work must follow dataset acceptance and must preserve the existing NCLM model lineage unless a documented architecture change is approved.
