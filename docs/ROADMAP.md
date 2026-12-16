# NCLM engineering milestone register

This is the single active software version sequence for the current foundation. Learning objectives are recorded alongside the engineering releases; they do not create a second package-version sequence.

| Model version | Development objective | Learning objective | Status |
|---|---|---|---|
| **v0.1** | Unified neural architecture | LV0.1 — Basic representations and neural processing contracts | Complete |
| **v0.2** | Text Transformer | LV0.2 — Token processing, embeddings and attention | Complete |
| **v0.3** | Text-training foundation | LV0.3 — Basic text patterns and next-token prediction | Complete |
| **v0.4** | Checkpointing, saving, loading, recovery and reproducibility | LV0.4 — Preserve learned representations and resume training | Integrated release 0.4.0 |

## NCLM v0.4.0 integrated deliverable

NCLM v0.4.0 is the combined foundation containing v0.1 + v0.2 + v0.3 + v0.4. It uses one `nclm_unified` model lineage and the same Transformer architecture version `0.2.0` throughout these milestones.

## Learning boundary

The LV0.3 training objective uses next-token prediction on text. It does not add instruction tuning or broad reasoning. The current UTF-8 byte tokenizer has 259 IDs and is fixed; the model learns its embedding and attention parameters through training. It does not train a BPE or word-level vocabulary.

## v0.4 evidence

The checkpoint layer uses atomic writes, SHA-256 integrity checking, restricted loading, schema validation, compatibility checks and persisted training state. Focused tests cover state round-trip, deterministic resume parity, mismatch rejection, corrupted/truncated/missing/schema-invalid files, atomic write failure and fresh-process CLI resume. The full suite and environment details are recorded in `PROJECT_AUDIT.md`.

## Runtime boundary

The LV0 text trainer in v0.4.0 supports CPU and NVIDIA CUDA. The default `auto` device prefers CUDA when available and falls back to CPU. Google Colab + Google Drive GPU execution is documented in `docs/guides/NCLM_LV0_V0_4_COLAB_DRIVE_GUIDE.md`.

## Future work

No v0.5+ capability is declared complete here. Future work must be assigned a new model version only after the scope, data rights, evaluation method and acceptance criteria are defined.
