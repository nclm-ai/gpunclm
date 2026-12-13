# NCLM — Stage B v0.4: Persistent Checkpoints and Resume

**Implementation status:** Implemented and tested in the development environment; Termux/Android validation remains required.  
**Model lineage:** `nclm_unified`  
**Architecture version:** `0.2.0` (unchanged)  
**Active modality:** Text only  
**Runtime target:** CPU-first

Stage B v0.4 upgrades the v0.3 training pipeline so the same unified Transformer can preserve its learned parameters and optimizer progress between program runs. It does not create a second model, change the Transformer architecture, or add new modalities.

## 1. What v0.4 adds

- Atomic checkpoint writes using a temporary file followed by replacement.
- SHA-256 integrity verification before a checkpoint is decoded.
- Restricted PyTorch loading with `weights_only=True`.
- Model parameters and AdamW optimizer state.
- Total optimizer step, epoch and mini-batch position within the epoch.
- Linear-warmup scheduler progress.
- Python and CPU PyTorch random-number generator states.
- Model and tokenizer configuration metadata.
- A fingerprint of the exact training and validation token windows and stable dataset provenance metadata.
- Accumulated training and validation history.
- Compatibility validation before model state is restored.
- `train-neural --checkpoint`, `train-neural --resume` and `checkpoint-info` CLI support.

The model architecture and parameter count are preserved from v0.2/v0.3. The default model remains a 1,090,048-parameter text-only prototype.

## 2. Checkpoint lifecycle

```text
                  New training run
                         |
                         v
              Build the same NCLM model
                         |
                         v
                Train with AdamW
                         |
                         v
              Optimizer step completes
                         |
                         v
       Save model + optimizer + progress + RNG
                         |
                         v
                Atomic checkpoint
                         |
             close process / Termux
                         |
                         v
              Start a later process
                         |
                         v
            Verify checksum and metadata
                         |
                         v
        Validate architecture/tokenizer/data
                         |
                         v
       Restore model + optimizer + progress
                         |
                         v
             Continue same model lineage
```

A checkpoint is a state snapshot of `nclm_unified`, not a new model family. A later run loads this snapshot into a newly constructed instance of the same architecture and continues updating those restored parameters.

## 3. Files added or changed

```text
nclm/
├── checkpoints/
│   ├── __init__.py
│   └── manager.py
├── training/
│   └── loop.py               # resume-aware training loop
└── cli.py                    # checkpoint/resume/info commands

configs/
└── stage_b_v0_4.json

docs/
└── STAGE_B_V0_4.md

tests/
└── test_checkpoint_resume_v0_4.py

artifacts/
└── checkpoints/              # created automatically at runtime
```

## 4. What is stored

| Item | Purpose |
|---|---|
| `model_state` | Learned Transformer parameters and persistent buffers |
| `optimizer_state` | AdamW moments, variances and parameter-group settings |
| `progress.global_step` | Total completed optimizer updates |
| `progress.epoch` | Current data-pass number |
| `progress.batch_in_epoch` | Number of mini-batches already consumed in that epoch |
| `scheduler_state` | Linear warmup type, warmup duration, last step and last learning rate |
| `rng_state.python` | Python random state |
| `rng_state.torch_cpu` | PyTorch CPU random state |
| `model_config` | Exact Transformer configuration |
| `tokenizer_config` | Byte tokenizer version, vocabulary and special token IDs |
| `dataset_fingerprint` | SHA-256 fingerprint of train/validation token windows and stable provenance |
| `training_signature` | Optimization settings that must remain compatible |
| history fields | Training-loss and validation-loss records |

`max_steps` is not part of the compatibility signature. It is the target total optimizer step and can be increased on resume. Learning rate, weight decay, batch size, accumulation, clipping, warmup, validation interval, seed and device must match the checkpoint's training settings.

## 5. Checkpoint format and safety

The file uses an NCLM header, a SHA-256 digest of the serialized PyTorch payload and the payload bytes. The write path is:

1. Serialize to memory.
2. Compute the digest and build the file envelope.
3. Write a temporary file in the destination directory.
4. Flush and `fsync` the temporary file.
5. Atomically replace the destination path.
6. Best-effort `fsync` the parent directory.

Loading verifies the header and digest before asking PyTorch to decode the payload. `torch.load(..., weights_only=True)` is used; unrestricted pickle loading is not enabled. Only load checkpoint files created by NCLM. The integrity digest detects accidental or malicious modification; it does not prove who created a file.

A checkpoint is saved after a completed optimizer update, never halfway through gradient accumulation. On resume, the deterministic per-epoch batch order is regenerated from the configured seed and the saved mini-batch position is skipped. This supports correct continuation within an epoch as well as across epoch boundaries.

## 6. Commands

Run the CPU backend probe first:

```bash
python scripts/check_neural_backend.py
```

### Start a new run and save checkpoints

```bash
python -m nclm.cli train-neural \
  --max-steps 10 \
  --checkpoint artifacts/checkpoints/nclm_unified_latest.pt \
  --save-every-steps 5
```

The default configuration is `configs/stage_b_v0_4.json`, and the default checkpoint path is `artifacts/checkpoints/nclm_unified_latest.pt`. A new run will not silently overwrite an existing checkpoint; resume it, select a new output path, or deliberately pass `--overwrite-checkpoint`.

### Resume and increase the total target step

```bash
python -m nclm.cli train-neural \
  --resume artifacts/checkpoints/nclm_unified_latest.pt \
  --max-steps 20
```

If the checkpoint is at step 10, this command continues to total step 20; it does not run 20 additional steps. It loads the checkpoint and writes updated checkpoint states to `--checkpoint` (which defaults to `artifacts/checkpoints/nclm_unified_latest.pt`).

For a different input checkpoint or output path:

```bash
python -m nclm.cli train-neural \
  --resume artifacts/checkpoints/previous.pt \
  --checkpoint artifacts/checkpoints/continued.pt \
  --max-steps 20
```

### Inspect and verify a checkpoint

```bash
python -m nclm.cli checkpoint-info \
  artifacts/checkpoints/nclm_unified_latest.pt
```

This verifies the integrity envelope and displays safe metadata including lineage, architecture version, step, epoch, dataset fingerprint and digest.

### Use a custom manifest

```bash
python -m nclm.cli train-neural \
  --manifest datasets/my_corpus/manifest.jsonl \
  --max-steps 20
```

The exact train and validation token windows and manifest fingerprint must be unchanged when resuming. If the source data changes, create a new training run or explicitly design a later data-migration procedure; do not silently resume against different data.

## 7. Output files

| Path | Purpose |
|---|---|
| `artifacts/checkpoints/nclm_unified_latest.pt` | Persistent model and optimizer checkpoint |
| `artifacts/training/stage_b_v0_4_metrics.json` | Metrics/history summary; not a checkpoint |
| `logs/stage_b_training.jsonl` | Start, step, validation, checkpoint and completion events |

Checkpoint and metrics files are generated artifacts and are ignored by Git. Keep private datasets, credentials and personal information out of committed files and logs.

## 8. Compatibility and failure behavior

Resume is rejected if any of these differ:

- Checkpoint format version.
- Transformer architecture configuration or model lineage.
- Tokenizer version, vocabulary or special token IDs.
- Dataset fingerprint.
- Optimization settings, including seed and warmup.

The `max_steps` target may be increased, but must be greater than the saved global step. A corrupted file, missing checkpoint or incompatible metadata produces an error instead of silently starting from random parameters.

## 9. Verification performed

The new tests cover:

- Checkpoint creation and metadata inspection.
- Exact model and optimizer restoration through a resumed run.
- Controlled equivalence between uninterrupted and stop/resume training.
- Dataset and optimizer-configuration mismatch rejection.
- Architecture mismatch rejection.
- Rejection when the new total target is not above the saved step.
- Protection against accidental replacement of an existing checkpoint, plus explicit overwrite support.
- SHA-256 corruption detection.

Run the full project suite and backend probe:

```bash
python -m pytest -q
python scripts/check_neural_backend.py
```

Development-environment verification performed for this package:

- `python -m pytest -q`: **65 passed**.
- `python scripts/check_neural_backend.py`: CPU tensor operation passed with PyTorch 2.10.0+cpu on the build host.
- CLI smoke test: new run saved step 2; `checkpoint-info` verified the file; resume restored step 2 and completed step 3.

Re-run both commands on the target Termux/Android installation before considering target-device validation complete.

## 10. Boundaries: what v0.4 does not add

- No change to Transformer architecture or parameter count.
- No image, audio, speech, video or spatial neural pathways.
- No held-out test/perplexity evaluation milestone.
- No text generation/chat runtime.
- No persistent semantic memory or online self-modification.
- No claim that the sample corpus creates useful language ability.

The next sensible milestone is a dedicated evaluation/generation foundation and then a carefully designed English curriculum. The same unified model lineage must be retained, with earlier examples replayed as new skills are introduced.
