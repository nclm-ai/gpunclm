# NCLM Stage 1 Phase 1.1 — Implementation Report

> Historical snapshot report: its test-suite and missing-fixture observations describe the pre-cleanup archive state. The current cleaned project audit is recorded in the root `PROJECT_AUDIT.md`.

## Delivered in this source snapshot

- Added a 52-class case-sensitive visual alphabet path inside `NCLMUnifiedTransformer`, sharing the existing Transformer blocks and checkpoint format.
- Preserved the original text forward path and legacy text parameter/optimizer contract; legacy text-only weights remain loadable.
- Added official NIST EMNIST ByClass acquisition, IDX decoding, mapping metadata, upright image conversion, exact-duplicate-aware train/validation splitting, official test preservation, JSONL manifests, memory-mapped arrays, class statistics, and preview generation.
- Added CPU/CUDA training, validation, checkpoint resume, evaluation metrics, and image prediction. `device=auto` selects CUDA when available; `--device cuda` requires a visible CUDA runtime.
- Added cross-device checkpoint resume support, including loading CPU-created optimizer state after moving the model to the selected accelerator; CUDA RNG state is preserved in new GPU checkpoints.
- Added a Google Colab + Google Drive notebook and setup guide for the Phase 1.1 visual-alphabet workflow. Dataset processing and batch reads use Colab local storage; persistent datasets and epoch checkpoints are saved in Drive.
- Scope note: the separate Stage B text-token training loop (`nclm/training/loop.py`) remains CPU-only; this upgrade targets the `visual-alphabet` commands in Phase 1.1.
- Added full and smoke configurations, CLI subcommands, scripts, documentation, and automated tests.

## Verification performed

- `python -m compileall -q nclm scripts tests`: passed after the GPU upgrade.
- `python -m pytest -q tests/test_visual_alphabet_phase1_1.py tests/test_checkpoint_resume_v0_4.py`: 22 passed. The visual-alphabet resume test starts on CPU and resumes with `device=auto`, which exercises CPU-to-CUDA resume when run in a CUDA-enabled test environment.
- Full supplied suite: 87 passed, 16 failed. The 16 failures are pre-existing snapshot omissions: the archive contains no `configs/stage_b_v0_1.json` through `stage_b_v0_7.json` family needed by legacy tests, and no `datasets/text_sample/manifest.jsonl` or its referenced sample corpus.
- This build environment has PyTorch `2.10.0+cpu` and `torch.cuda.is_available() == False`; actual CUDA execution and throughput were therefore not validated here. Run the included Colab notebook on a GPU runtime for that validation.
- CLI help and both standalone acquisition/preparation script help commands: passed.
- Shared/text model initialization was compared against the unmodified uploaded snapshot under the same PyTorch seed; the shared/text state hash and legacy parameter count matched exactly.

## Dataset and result status

The implementation is wired to the official NIST EMNIST ByClass archive and README endpoints. The NIST page describes ByClass as 814,255 handwritten characters over 62 unbalanced classes. No archive was successfully acquired in this build environment, so preparation did not run on real source data. Consequently, the repository does not claim actual per-class counts, a real-data preview, trained weights, or validation/test metrics. The dataset downloader obtains the official README and attempts to parse the mapping table from the archive or README; when neither contains a separate mapping table, it records the canonical ByClass convention explicitly as a fallback.

The usage/license grant for the NIST dataset has not been verified. No license is asserted, and redistribution/commercial use should wait for review of the downloaded README and rights confirmation. The supplementary printed-text candidate Font Atlas 100K advertises CC BY 4.0 but supplies synthetic line images without character-level boxes; it was documented but not incorporated as isolated-letter training data.

## Repository provenance and Git

The supplied ZIP is a source snapshot without `.git`. The stated target branch `stage-b-v0.7` could not be independently verified; Git history and branch metadata were not included. No commit or push was made.

## Completion boundary

The code, configuration, CLI, and test scaffolding are implemented. Phase 1.1 is **not yet empirically complete** under the requested acceptance criteria until the official data are downloaded, the README/license is reviewed, preparation produces real counts and previews, the full model is trained, and validation plus official-test evaluation results are recorded. The provided smoke configuration is intended for a small local run after dataset preparation; no large training job was started here.
