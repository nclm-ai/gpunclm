# Datasets

## Text-training smoke corpus (v0.3)

`text_sample/` contains four project-authored UTF-8 documents for pipeline verification: two train, one validation and one test. Its JSONL manifest records source, license, permission basis, source group and split. The corpus is deliberately tiny and is not a language-capability benchmark.

For real text training, create a separate corpus and manifest. Keep documents from the same source group in one split, reject exact duplicates across splits, and record accurate rights/provenance. Do not commit private or third-party source data without an explicit data-governance review.

## Visual-alphabet experiment

The directory `stage1_phase1_1_visual_alphabet/` is an optional experiment workspace. The raw dataset, processed arrays, manifests and previews are not bundled by default. See `../docs/experiments/visual_alphabet/STAGE1_PHASE1_1_VISUAL_ALPHABET.md` for acquisition, preparation, provenance and evaluation instructions.
