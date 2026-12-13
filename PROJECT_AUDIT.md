# NCLM v0.3 clean-project audit

**Audit date:** 13 December 2026  
**Release baseline:** NCLM v0.3 — Text-training foundation  
**Next engineering milestone:** NCLM v0.4 — Checkpointing, saving, loading, recovery and reproducible training  
**Package version:** `0.3.0`  
**Model architecture version:** `0.2.0`

## 1. Project boundary

The active software milestone register is defined in `docs/ROADMAP.md`:

| Version | Development milestone | Status |
|---|---|---|
| v0.1 | Unified neural architecture | Complete |
| v0.2 | Text Transformer | Complete |
| v0.3 | Text-training foundation | Final baseline |
| v0.4 | Checkpointing, saving, loading, recovery and reproducible training | Next |

Older Stage A / Stage B milestone documents have been archived. Their historical version labels are not active release labels. The previous Stage A and curriculum CLI commands have been removed from the active CLI parser. The associated implementation modules and historical tests are retained for source reproducibility; they are not part of the v0.1–v0.4 active release surface.

The visual-alphabet research workflow remains a separate experiment track. It is not represented as joint text-image training. The design and multimodal learning references remain in `docs/reference/` and describe target architecture/capabilities rather than features demonstrated by v0.3.

## 2. Automated verification

| Check | Result | Notes |
|---|---|---|
| Python compilation | PASS | `python -m compileall -q nclm scripts tests` |
| Complete test suite | PASS | `python -m pytest -q` — **110 passed** |
| v0.4 checkpoint tests | PASS | **10 passed**, including a CLI resume across two fresh processes |
| Backend probe | PASS | PyTorch CPU tensor operation works |
| CLI version | PASS | Displays `NCLM 0.3.0` |
| CLI help | PASS | Active text-model and visual-alphabet commands only; legacy Stage A/curriculum commands are not registered |
| v0.3 training smoke | PASS | Two optimizer steps completed on the bundled smoke corpus; metrics JSON and JSONL log written |
| v0.3 checkpoint boundary | PASS | Default training smoke reports `checkpoint_saved: false` and `checkpoint_path: null` |

## 3. Audit environment

- Python: `3.13.5`
- Platform: Linux x86_64
- PyTorch: `2.10.0+cpu`
- CPU tensor operation: passed
- CUDA: unavailable in this audit runtime
- MPS: unavailable in this audit runtime

The backend probe is an import/CPU-operation check, not a throughput or performance test.

## 4. v0.4 implementation status

The source snapshot contains candidate checkpoint infrastructure in `nclm/checkpoints/manager.py` and opt-in save/resume handling in `nclm/training/loop.py`. The test suite verifies checkpoint round-trip, metadata, controlled resume parity, dataset/configuration mismatch rejection, integrity corruption detection, overwrite protection and a fresh-process CLI resume.

This is not a v0.4 release declaration. The v0.4 acceptance gate in `docs/MILESTONE_V0_4_CHECKPOINTING_RECOVERY.md` remains open. Additional work includes explicit atomic-write failure preservation tests, truncated/missing/schema-invalid checkpoint cases, full scheduler/RNG restoration verification and target-environment validation. Any uncovered edge cases must be fixed before promoting v0.4.

## 5. v0.3 smoke-run interpretation

The bundled text corpus contains two training documents, one validation document and one held-out test document. It is project-authored smoke data used to verify the data and training path. It is not a useful language-quality benchmark and the resulting loss is not evidence of broad language ability.

## 6. Environment and provenance limitations

- Android/Termux was not available in this audit environment, so Android compatibility is not verified.
- CUDA/Colab GPU training for the text Transformer was not tested here. The text trainer is currently CPU-only; the separate visual-alphabet trainer has its own Colab CUDA workflow.
- The supplied source ZIP did not include Git history. A source-control branch, commit ancestry or remote state cannot be verified from this package.
- Dataset licence and redistribution permissions must be checked independently for any external datasets used outside the bundled smoke corpus.

## 7. Result

The cleaned source package passes its active automated test suite and its v0.3 CPU training smoke test. The project is positioned at **v0.3 Text-training foundation — final baseline**. The next engineering task is to complete the v0.4 checkpointing/recovery acceptance gate without changing the v0.2 Transformer architecture or expanding into new modalities.
