# Datasets

## Bundled text smoke corpus

`text_sample/` contains four project-authored UTF-8 documents for pipeline verification: two train, one validation and one test. Its JSONL manifest records source, license, permission basis, source group and split. The corpus is deliberately tiny and is not a language-capability benchmark.

## LV0 TinyStories starter corpus

Use `scripts/prepare_lv0_tinystories.py` to stream a bounded subset from `roneneldan/TinyStories` and create a manifest accepted by NCLM's text loader. By default it prepares up to 10,000 unique documents and creates deterministic 90/5/5 train/validation/test splits.

The dataset card declares CDLA-Sharing-1.0. Review the agreement and comply with its conditions before use, redistribution or commercial deployment. The generated data folder is ignored by Git and should be stored separately from source code. The script records source/license metadata but does not grant rights.

## Visual-alphabet experiment

`stage1_phase1_1_visual_alphabet/` is an optional separate experiment workspace. Raw data, processed arrays, manifests and previews are not bundled by default. See `../docs/experiments/visual_alphabet/STAGE1_PHASE1_1_VISUAL_ALPHABET.md` for acquisition, preparation, provenance and evaluation instructions.


## LV1 existing-dataset foundation (v0.5.0)

`lv1/` is the location for separately acquired/imported existing character and symbol datasets. Use `python -m nclm.cli datasets catalog` to review source candidates and rights status. The v0.5.0 importers do not synthesize samples: HASYv2 imports one published classification fold and generic ImageFolder import copies existing image files unchanged. Use `python -m nclm.cli datasets audit <dataset-root> --hash-images` to validate manifests and check exact image duplicates across splits.

Third-party source files are not included in this repository. See `../docs/MILESTONE_V0_5_0_LV1_EXISTING_DATASET_FOUNDATION.md` for license notes, import steps, and acceptance boundaries.
