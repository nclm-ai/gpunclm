# v0.4 — Checkpointing, saving, loading, recovery and reproducible training

**Status:** Next engineering milestone. Existing source code is candidate groundwork, not an accepted release.

## Objective

Allow the same `nclm_unified` model training run to be stopped and continued without silently losing model parameters, optimizer progress, scheduler progress or supported random-number state.

## Required checkpoint state

- Model state dictionary and model/architecture configuration.
- Optimizer state.
- Global optimizer step, epoch and batch position within the epoch.
- Scheduler identity and progress.
- Python and PyTorch RNG states (and CUDA RNG states if GPU training is later supported by this trainer).
- Tokenizer version and special-token IDs.
- Dataset manifest fingerprint and training configuration signature.
- Software/runtime metadata and training/validation history.

## Required behavior

1. Save to a temporary file and atomically replace the destination only after a complete write.
2. Calculate and verify an integrity digest before deserializing the payload.
3. Use restricted loading and validate the checkpoint schema.
4. Reject architecture, tokenizer, dataset, optimizer or training-signature mismatches.
5. Restore the exact saved training position and supported RNG/scheduler state.
6. Distinguish exact `--resume` from weights-only warm-start/initialization.
7. Keep metrics/log files separate from model checkpoints.
8. Never silently fall back to random initialization after a failed resume.

## Existing candidate implementation

- `nclm/checkpoints/manager.py` contains atomic writing, integrity checks, restricted loading, checkpoint inspection and model-weight loading.
- `nclm/training/loop.py` contains optional checkpoint persistence and resume logic.
- `tests/test_v0_4_checkpointing.py` contains focused unit tests.

These are retained from the earlier foundation branch. They must be reviewed against this milestone definition and extended where the acceptance tests below are absent.

## Acceptance tests

- Save/load parity for model weights and optimizer state.
- Restore progress, scheduler and RNG state.
- Corrupt, truncated, missing and schema-incompatible checkpoints fail safely.
- Architecture, tokenizer, data and training-setting mismatch is rejected.
- Atomic-write failure does not destroy the previous valid checkpoint.
- Fresh-process restart resumes at the exact saved batch and step.
- Controlled resumed training matches the uninterrupted reference within the defined deterministic CPU tolerance.
- Full test suite and backend probe pass; environment and checkpoint hashes are recorded.

## Out of scope

No architecture change, new modality, held-out evaluation milestone, generation/runtime capability, memory system or model-quality claim is added by v0.4.
