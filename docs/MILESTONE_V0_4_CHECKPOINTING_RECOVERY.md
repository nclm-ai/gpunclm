# v0.4 — Integrated LV0 foundation and checkpoint recovery

**Package version:** `0.4.0`  
**Learning target:** `LV0 — Basic representations and neural processing`  
**Status:** Implemented with CPU/CUDA execution; local tests and actual Colab GPU execution must be recorded for the target runtime.

## How v0.4 combines v0.1–v0.4

NCLM v0.4 is the integrated software foundation built by carrying forward the previous milestones:

| Milestone | Included capability |
|---|---|
| v0.1 | Unified `nclm_unified` model lineage and architecture contracts |
| v0.2 | PyTorch text Transformer, byte tokenizer, causal attention, RoPE, RMSNorm, SwiGLU and next-token loss |
| v0.3 | Provenance-aware text manifests, split-safe sequence windows, AdamW training, validation, metrics and logs |
| v0.4 | Integrity-checked checkpointing, optimizer/progress/RNG state, safe load, exact resume and recovery verification |

The Transformer architecture itself remains `0.2.0`; the software/package release is `0.4.0`. These are different version fields.

## Learning objective: LV0

1. **Basic representations and neural processing:** verify tensor representations, token IDs, sequence handling and neural forward/backward operations.
2. **Token processing, embeddings and attention:** train the existing UTF-8 byte embedding and causal-attention parameters. The current tokenizer is fixed byte-level (`utf8_byte_v1`), not a learned BPE/word tokenizer.
3. **Basic text patterns and next-token prediction:** train on documented text data and measure validation/test next-token loss and perplexity.
4. **Preserve learned representations and resume training:** save and restore model weights, optimizer state, progress, scheduler metadata, dataset/config identity and supported random states.

## Checkpoint behavior

- Checkpoints are written to a temporary file, flushed, hashed and atomically replaced.
- The SHA-256 digest is checked before restricted PyTorch deserialization.
- Checkpoint schema, model/tokenizer configuration, dataset fingerprint and training settings are validated before restore.
- Exact resume is separate from `--initialize-from` weights-only warm start.
- A failed resume is an error; training does not silently restart with random weights.
- Metrics and JSONL logs are separate from model checkpoints.

## Verification

The v0.4 focused test suite covers:

- Checkpoint round trip and metadata.
- Uninterrupted vs interrupted/resumed model and metric-history parity on a deterministic CPU test.
- Rejection of dataset, optimizer/training, architecture and tokenizer mismatches.
- Corrupt, truncated, missing and schema-incompatible checkpoint rejection.
- Atomic replacement failure preserving the previous valid checkpoint.
- Existing output protection and explicit overwrite.
- Resume through two fresh CLI processes.

The full automated suite is run with `python -m pytest -q`. This establishes software behavior on the audited environment; it does not establish language competence or prove the Colab Drive mount behaves identically.

## Runtime support

The text-training loop supports CPU and NVIDIA CUDA. The v0.4 config uses `device: "auto"`, preferring CUDA when available and otherwise selecting CPU. The CLI also accepts `--device cpu`, `--device cuda` and `--device cuda:N`; an explicit CUDA request fails when CUDA is unavailable. Training, validation, evaluation and generation all use the selected device.

Checkpoint payloads are device-portable and preserve CUDA RNG state for CUDA runs. The training signature excludes the execution device, allowing compatible checkpoints to resume on another device. CPU parity is covered by deterministic tests; CUDA and cross-device execution are not promised bitwise-identical across hardware/software environments. See `docs/guides/NCLM_LV0_V0_4_COLAB_DRIVE_GUIDE.md` for the Colab/Drive workflow.

## Out of scope

- BPE/word tokenizer training.
- Broad general-knowledge language competence.
- Instruction tuning or assistant behavior.
- Joint text-image training.
- Audio, video, tool-using agents or general intelligence.

A successful v0.4 release means the LV0 foundation software works and training can be resumed reliably. It does not mean LV0 has learned broad language knowledge; that depends on the selected corpus, training schedule and measured evaluation results.
