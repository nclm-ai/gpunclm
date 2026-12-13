# Project status and source audit

## Release position

The active release baseline is **NCLM v0.3 — Text-training foundation**. The model architecture version remains `0.2.0`; the project release number and the model architecture number describe different things.

| Area | Source status | Evidence / boundary |
|---|---|---|
| Unified neural architecture | Implemented as a specification | One model lineage and shared-backbone contracts are documented and tested. |
| Text Transformer | Implemented | `nclm/neural/transformer.py`, `nclm/neural/tokenizer.py`; forward, causal masking, loss and gradient tests. |
| Text data pipeline | Implemented | `nclm/training/text_data.py`; provenance checks, split isolation, duplicate checks and sequence windows. |
| Text training | Implemented | `nclm/training/loop.py`; AdamW, gradient accumulation/clipping, validation and metrics/logging. |
| Checkpoint manager | Present as v0.4 groundwork | `nclm/checkpoints/manager.py`; not activated by the default v0.3 training command. Requires the v0.4 acceptance gate. |
| Visual alphabet | Separate experiment | `nclm/training/visual_alphabet.py` and experiment documentation. Not joint multimodal training. |
| Audio/video/live interaction | Not implemented | Target architecture references only. |

## Known cleanup completed in this source package

- Active project instructions are consolidated in `README.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md` and this file.
- Earlier Stage A / Stage B milestone documents have been moved to `docs/archive/legacy_foundation/` so they do not compete with the active register. The old Stage A and curriculum CLI commands are no longer registered in the active command surface.
- Visual-alphabet and Colab instructions are grouped under `docs/experiments/visual_alphabet/`.
- The v8.1 target architecture is retained as a reference, not as a description of current implementation.
- The text training and evaluation CLI defaults use the v0.3 config and bundled smoke manifest; checkpoint output is opt-in for the next milestone.

## Verification record for this cleaned snapshot

The test and command results are recorded in the root `PROJECT_AUDIT.md` generated with the cleaned source package. Do not copy results from the previous source snapshot after changes; use the latest audit record.

## Runtime limitation

The text trainer currently supports CPU execution. The Colab CUDA workflow applies to the visual-alphabet experiment, not the v0.3 text trainer. Termux/Android compatibility must be checked on the actual target device before claiming that environment is supported.
