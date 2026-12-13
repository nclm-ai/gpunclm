# Stage A implementation status

**Implementation package:** NCLM Stage A Foundation v0.2
**State:** implemented starter with versioned visual features; automated tests and v1/v2 end-to-end smoke evaluations pass in the build environment.

| Capability | Status | Notes |
|---|---|---|
| Local image perception adapter | Implemented | PNG/JPEG/BMP/WebP input, grayscale normalization, SHA-256 provenance |
| Visual feature representation | Implemented | v1: 504 dimensions; v2: v1 prefix plus seven geometry descriptors (511 dimensions) |
| Shape / uppercase A–E baseline | Implemented | Handcrafted-feature nearest-centroid classifier |
| Feature-version registry | Implemented | Checkpoints select the matching extractor; old checkpoints default to v1 |
| Synthetic dataset generation | Implemented | Train, validation and test splits with manifest |
| Cognitive task state | Implemented | Serializable per-task state/checkpoint |
| Working memory | Implemented | Bounded volatile buffer; not durable memory |
| Learning records | Implemented | Append-only JSONL provenance records, including feature version |
| Response interface | Implemented | Structured CLI JSON response |
| Evaluation harness | Implemented | Accuracy, coverage, per-class accuracy, confusion matrix; version-aware data loading |
| Structured logging | Implemented | JSONL events |
| Neural MCR-MoE | Not implemented | Research stage only; not part of Stage A |
| Unified multimodal neural backbone | Not implemented | Stage A is not the unified NCLM model |
| Autonomous loop / external actions | Not implemented | Intentionally excluded |
| Persistent semantic / episodic retrieval | Not implemented | Later memory phase |
| Online model-weight updates | Not implemented | Prediction and memory writes do not train model parameters |

## Verification performed for this package

- Automated test suite: `python -m pytest` — **24 tests passed** in the build environment.
- CLI version check: `python -m nclm.cli --version` — reports `NCLM Stage A 0.2.0`.
- CLI training help exposes the v1 and v2 feature-version choices.
- End-to-end smoke path: generated one dataset with seed `20261204`, trained one v1 checkpoint and one v2 checkpoint, then evaluated both against the same held-out test split.
- Both checkpoints loaded their matching extractors and reported the expected dimensions: v1 = **504**, v2 = **511**.
- In this build environment, both versions produced **282/300 correct (94.0%)**, coverage **99.7%**, and accuracy among covered predictions **94.3%**. Their per-class results were also identical in this run.

These measurements show that the new v2 path operates end to end, but **do not show an accuracy improvement over v1** on this particular synthetic test set. More features do not guarantee better generalization. The result depends on generator behavior, installed fonts, feature scaling and the evaluation environment.

These are results on the package's own synthetic test set, not a real-world benchmark, not calibrated confidence, and not evidence of handwriting or camera-image generalization. Font availability and selection can change results on another machine.

## Before calling Stage A validated

Run the full configured dataset on the target machine, especially in the user's Termux environment. Retain the dataset manifest, both model artifacts and both evaluation reports. Review class-wise errors and test with permitted real images under a documented data policy. Do not tune against a test set and continue to call it held out.
