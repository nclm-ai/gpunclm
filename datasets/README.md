# Datasets

## Bundled text smoke corpus

`text_sample/` contains four project-authored UTF-8 documents for pipeline verification: two train, one validation and one test. Its JSONL manifest records source, license, permission basis, source group and split. The corpus is deliberately tiny and is not a language-capability benchmark.

## LV0 TinyStories starter corpus

Use `scripts/prepare_lv0_tinystories.py` to stream a bounded subset from `roneneldan/TinyStories` and create a manifest accepted by NCLM's text loader. By default it prepares up to 10,000 unique documents and creates deterministic 90/5/5 train/validation/test splits.

The dataset card declares CDLA-Sharing-1.0. Review the agreement and comply with its conditions before use, redistribution or commercial deployment. The generated data folder is ignored by Git and should be stored separately from source code. The script records source/license metadata but does not grant rights.

## Visual-alphabet experiment

`stage1_phase1_1_visual_alphabet/` is an optional separate experiment workspace. Raw data, processed arrays, manifests and previews are not bundled by default. See `../docs/experiments/visual_alphabet/STAGE1_PHASE1_1_VISUAL_ALPHABET.md` for acquisition, preparation, provenance and evaluation instructions.
