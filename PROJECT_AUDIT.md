# NCLM v0.4.0 integrated LV0 project audit — GPU-enabled upgrade

**Audit date:** 15 December 2026  
**Integrated release:** NCLM v0.4.0  
**Learning target:** LV0 — Basic representations and neural processing  
**Architecture version:** `0.2.0`  
**Model lineage:** `nclm_unified`

## 1. Release boundary

NCLM v0.4.0 integrates the four foundation milestones:

| Version | Development milestone | Status |
|---|---|---|
| v0.1 | Unified neural architecture | Complete |
| v0.2 | Text Transformer | Complete |
| v0.3 | Text-training foundation | Complete |
| v0.4 | Checkpointing, saving, loading, recovery, device-portable resume and CPU/CUDA execution | Implemented |

The package release version (`0.4.0`) is distinct from the Transformer architecture version (`0.2.0`). The GPU support is an implementation upgrade within v0.4.0; it does not change the model architecture or LV0 learning objective.

## 2. GPU-enabled behavior

- Text training accepts `auto`, `cpu`, `cuda` and `cuda:N` device selections.
- `auto` chooses CUDA when `torch.cuda.is_available()` is true and otherwise selects CPU.
- An explicit CUDA request raises an actionable error when CUDA is unavailable; it does not silently fall back.
- Model, training batches and validation batches are moved to the selected device.
- Checkpoint evaluation and text generation can select CPU or CUDA independently.
- Model checkpoint tensors are stored portably; optimizer state is restored through PyTorch's device-aware optimizer loader.
- CUDA random-number-generator state is preserved for CUDA model runs.
- The text-training signature excludes the runtime device, allowing a compatible checkpoint to resume on a different device. An `auto` CLI smoke run resolves to CPU on this host, and an explicit `--device cuda` request correctly stops with a CUDA-unavailable error rather than silently falling back.
- The initial GPU path uses FP32. AMP/mixed precision, distributed training and multi-GPU parallelism are not included.

CPU interrupted/resumed parity remains covered by a deterministic test. CUDA and cross-hardware runs are not promised to be bitwise identical across GPU models, driver versions, CUDA/PyTorch builds or kernels.

## 3. Automated verification in this build environment

| Check | Result | Evidence |
|---|---|---|
| Complete test suite | PASS | `python -m pytest -q` — **128 passed, 1 skipped** |
| Focused training/checkpoint/device tests | PASS | **35 passed, 1 skipped** |
| CUDA integration test | SKIPPED as expected | Current build environment has CPU-only PyTorch and no CUDA device; test runs automatically on a CUDA-enabled host |
| CLI help | PASS | `train-neural`, `evaluate-neural` and `generate-text` expose device selection |
| Backend probe | PASS for CPU | PyTorch CPU tensor operation passed; CUDA probe skipped because CUDA is unavailable |
| CLI training smoke | PASS | Two optimizer steps using bundled smoke data with `--device cpu`; finite loss and checkpoint saved |
| Checkpoint inspection | PASS | `status: valid`, SHA-256 verified, global step 2 |
| Held-out smoke evaluation | PASS | Test split evaluated and report written on CPU |
| Text generation CLI | PASS | Returned a continuation from the saved checkpoint on CPU |
| Compilation | PASS | `python -m compileall -q nclm scripts tests` |

The bundled corpus is a tiny software smoke dataset. These results verify code paths available in this environment, not model quality or the execution of a real CUDA training run.

## 4. Audit environment and GPU limitation

- Python: `3.13.5`
- Platform: Linux x86_64
- PyTorch: `2.10.0+cpu`
- CUDA: unavailable in this build environment
- MPS: unavailable
- Executed training/evaluation/generation smoke device: CPU

A CUDA-enabled Colab runtime still needs to run `python scripts/check_neural_backend.py`, confirm `PyTorch CUDA tensor operation: PASSED`, run the full test suite, and complete a `--device cuda` smoke-training run. This project audit does not claim that this external Colab validation has already happened.

## 5. Checkpoint and recovery behavior

The checkpoint manager performs atomic writes, SHA-256 integrity verification, restricted `weights_only=True` loading and payload-schema checks. The training loop stores model and optimizer states, progress, scheduler metadata, dataset/training signatures, and CPU RNG state; CUDA RNG state is also stored for CUDA training runs. Exact CPU resume is tested separately from cross-device resume. Device switching is allowed when the model, tokenizer, dataset and optimization settings still match.

## 6. Dataset boundary

- Bundled `datasets/text_sample/` is only a smoke corpus (two train, one validation and one test document).
- `scripts/prepare_lv0_tinystories.py` prepares a bounded TinyStories subset and a provenance-aware NCLM JSONL manifest.
- TinyStories' dataset card declares CDLA-Sharing-1.0. The script records that declaration and marks license review as required; it does not provide legal permission.
- The actual TinyStories download/training run has not been performed in this audit. No language-quality claim is made from the smoke run.

## 7. Remaining validation and unsupported claims

- Run the Colab GPU procedure in `docs/guides/NCLM_LV0_V0_4_COLAB_DRIVE_GUIDE.md` to validate the actual selected GPU, Colab PyTorch/CUDA build and Google Drive persistence.
- Android/Termux support has not been verified.
- The visual-alphabet path remains a separate experiment and does not prove joint text-image training.
- Audio/video, instruction tuning, advanced reasoning and a general-purpose assistant are not part of LV0.
- This ZIP has no Git history; commit ancestry and remote state cannot be verified.

## 8. Result

The v0.4.0 LV0 source now supports CPU and NVIDIA CUDA in its text training, validation, checkpoint resume, evaluation and generation workflows. The complete available automated suite passes **126 tests with one CUDA-only test skipped on this CPU-only host**. The CPU smoke path is verified. Actual GPU execution must still be confirmed in the user's CUDA-enabled Colab runtime before describing a training run as GPU-verified.


---

# v0.5.0 dataset-foundation addendum — 21 December 2026

The current package release is now `0.5.0`. The earlier v0.4.0/v0.4.1 audit above is retained as historical evidence for the base model/training system.

- The v0.4.1 Transformer, text-training, checkpoint and GPU-performance paths were preserved.
- Added a catalog of existing visual character/symbol/handwriting datasets with per-source rights status.
- Added a generic pre-split ImageFolder importer which copies existing images unchanged and emits per-sample provenance manifests.
- Added a HASYv2 classification-fold importer; it retains the official fold test data and holds out validation by `user_id` groups from the official training fold.
- Added a generic manifest/file/label/split auditor with optional exact-image duplicate checking.
- No synthetic training samples are created. Fixture images used by unit tests are only test data.
- Third-party dataset archives are not bundled. EMNIST/HASYv2 real-data import and final data acceptance must be performed after the user obtains the upstream files and reviews their terms.


### v0.5.0 automated release verification

| Check | Result | Notes |
|---|---|---|
| Complete test suite | PASS | `python -m pytest -q` — **147 passed, 2 skipped** |
| CUDA-only tests | SKIPPED as expected | This build environment has CPU-only PyTorch; the two skipped tests require CUDA. |
| Python compilation | PASS | `python -m compileall -q nclm scripts tests` |
| Editable package install | PASS | `python -m pip install -e . --no-deps --no-build-isolation` using the installed build tools |
| Package version | PASS | `nclm --version` reports `NCLM 0.5.0` |
| Dataset CLI | PASS | `datasets --help`, `datasets catalog`, and `datasets info hasyv2` |
| Importer/auditor tests | PASS | 11 focused v0.5.0 dataset-foundation tests |

The source archive contains no third-party dataset archives. The importer and auditor were validated against unit-test fixtures; full-data acceptance still requires downloading the selected upstream datasets, reviewing their terms, importing real data, and retaining the resulting audit reports.

See `docs/MILESTONE_V0_5_0_LV1_EXISTING_DATASET_FOUNDATION.md` for command examples and detailed boundaries.
