# NCLM engineering milestone register

| Software release | Development objective | Learning objective | Status |
|---|---|---|---|
| **v0.1** | Unified neural architecture | LV0.1 — Basic representations and neural processing contracts | Complete |
| **v0.2** | Text Transformer | LV0.2 — Token processing, embeddings and attention | Complete |
| **v0.3** | Text-training foundation | LV0.3 — Basic text patterns and next-token prediction | Complete |
| **v0.4.0** | Checkpointing, safe load, recovery and reproducibility | LV0.4 — Preserve learned representations and resume training | Preserved baseline |
| **v0.4.1** | GPU execution, AMP option, dashboard, transfer and benchmark improvements | Same LV0 objective; no new learning stage | Implemented; target Colab GPU validation pending |

## v0.4.1 boundary

NCLM v0.4.1 builds on the integrated v0.4.0 implementation. It retains `nclm_unified`, architecture version `0.2.0`, parameter structure, `utf8_byte_v1`, dataset methodology and next-token objective. Its main additions are opt-in FP16, GradScaler state persistence, pinned/non-blocking CUDA batch transfers, tunable validation/checkpoint intervals, live GPU telemetry, JSONL timing metrics and controlled v0.4.0/v0.4.1 benchmark tooling.

See `docs/MILESTONE_V0_4_1_GPU_PERFORMANCE_OPTIMIZATION.md` for implementation choices, tests and honestly bounded measurements.

## Runtime boundary

The implementation supports CPU and CUDA. FP32 remains the default. FP16 requires CUDA and must be validated on the target GPU. The current development host had CPU-only PyTorch, so it does not establish Tesla T4 performance or stability. The Google Colab workflow is documented in `docs/guides/NCLM_LV0_V0_4_1_COLAB_GPU_GUIDE.md`.

## Learning boundary

The LV0 training objective remains next-token prediction on text. It does not add instruction tuning or broad reasoning. The current UTF-8 byte tokenizer has 259 IDs and is fixed; the model learns its embedding and attention parameters through training. It does not train a BPE or word-level vocabulary.

## Future work

No v0.5+ capability is declared complete here. Future work must be assigned a new model version only after the scope, data rights, evaluation method and acceptance criteria are defined.
