# Stage 1 Phase 1.1 — Visual Alphabet Recognition

## Objective and status

Phase 1.1 adds visual recognition for 52 distinct classes: uppercase `A`–`Z` and lowercase `a`–`z`. Case is part of the class identity (`A` ≠ `a`). The primary visual domain is **handwritten** EMNIST ByClass; printed text is not represented by the primary source and is not silently mixed into its counts.

The implementation adds a visual input path inside the existing `NCLMUnifiedTransformer`. It does not create an independent model or change the `nclm_unified` lineage. The existing UTF-8 byte tokenizer, text forward method, and shared Transformer blocks remain available.

## Source, mapping, attribution, and licensing

Primary dataset: [NIST EMNIST ByClass](https://www.nist.gov/itl/products-and-services/emnist-dataset), downloaded from the [official NIST binary archive](https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip) with the [official README](https://biometrics.nist.gov/cs_links/EMNIST/Readme.txt). NIST identifies EMNIST as handwritten characters derived from NIST Special Database 19 and documents ByClass as a 62-class unbalanced split. The dataset paper is Cohen, Afshar, Tapson, and van Schaik (2017), [“EMNIST: an extension of MNIST to handwritten letters”](https://arxiv.org/abs/1702.05373v1).

ByClass label IDs used by this implementation are the official task convention: 0–9 are digits, 10–35 are `A`–`Z`, and 36–61 are `a`–`z`. The full 62-label source map is preserved in metadata; only the letter classes are emitted in Phase 1.1 manifests. If the NIST archive contains a mapping text member, the downloader parses it. If it does not, the downloader writes the documented canonical ByClass order and records that it used this fallback rather than claiming that it downloaded a mapping file.

Attribution: Gregory Cohen, Saeed Afshar, Jonathan Tapson, André van Schaik, The MARCS Institute for Brain, Behaviour and Development, Western Sydney University; NIST hosts the dataset page. Cite the 2017 EMNIST paper when using the data.

**License status is unverified by this repository.** The NIST landing page and accessible official source material used here do not provide an explicit dataset license grant sufficient for this implementation to claim a license. No public-domain, MIT, or Creative Commons license is assumed. Review the downloaded README and obtain clarification before redistribution or commercial use. `metadata/source_acquisition.json` and `metadata/dataset_report.json` record this limitation.

Additional printed-domain investigation is recorded separately in [`SOURCES.md`](../../../datasets/stage1_phase1_1_visual_alphabet/SOURCES.md). No printed data is incorporated at this phase because the reviewed candidates either lack character-level localization or have unclear domain provenance.

## Classes and labels

The class order is uppercase A–Z at indices 0–25 followed by lowercase a–z at indices 26–51. The JSON mapping contains `class_index`, `character`, `class_label`, `character_case`, and one-based `alphabet_position`. Every sample manifest retains `original_label`, `original_sample_index`, `source_dataset`, `source_split`, and `dataset_version` in addition to the NCLM sample fields.

## Dataset download and preparation

Install the existing project dependencies and optional PyTorch extra where a compatible PyTorch wheel is available:

```bash
python -m pip install -e '.[dev]'
python -m pip install -e '.[neural]'
```

Acquire the official archive and README:

```bash
python -m nclm.cli visual-alphabet download
```

The downloader uses a partial file, HTTP Range resume where supported, retries, an archive integrity check, SHA-256 hashes, and safe extraction of the ByClass IDX files. It does not fabricate counts.

Prepare the 52-class data and create manifests, statistics, and a preview sheet:

```bash
python -m nclm.cli visual-alphabet prepare --validation-ratio 0.1 --seed 20261212
python -m nclm.cli visual-alphabet inspect
```

EMNIST image bytes are stored transposed relative to displayed orientation. Preparation transposes every glyph exactly once and creates upright 28×28 images. Train and validation are deterministically grouped by exact upright pixel hashes so identical samples do not cross those splits. Any train-source image whose exact hash is present in the official test source is excluded from train/validation. The test manifest retains every ByClass test letter sample, including any duplicates that occur within the official test split. Digit records are ignored for this task.

Processed samples are stored in split-level `.npy` shards (uint8 `[N,28,28]`) with aligned class-label and source-index arrays. JSONL manifests point to the shard via `image_path` and `image_index`, avoiding one file per sample. At load time, pixel values become float32 `[0,1]` tensors. Exact duplicates, malformed IDX headers/payloads, class counts, dimensions, and source split provenance are reported.

The default output tree is:

```text
datasets/stage1_phase1_1_visual_alphabet/
├── README.md
├── SOURCES.md
├── raw/                 # downloaded archive, README, ByClass gzip IDX files
├── processed/           # train/validation/test image, label, and source-index NPY files
├── manifests/           # train.jsonl, validation.jsonl, test.jsonl
├── metadata/            # class_mapping.json, class_counts.json, dataset_report.json
└── previews/            # alphabet_samples.png
```

Raw and generated data, manifests, reports, and image previews are ignored by Git. Do not commit large dataset shards or model checkpoints.

## Unified architecture integration

`NCLMUnifiedTransformer` now contains:

- a 4×4 stride-4 image patch projection for 28×28 grayscale inputs;
- a learned visual query token appended after patch tokens;
- the existing modality embeddings (image modality ID 1);
- the exact existing shared `TransformerBlock` stack and final normalization;
- an internal 52-way visual classifier reading the query token.

Because the visual query is the final token, the existing causal attention mechanism can attend to all patch tokens. The text `forward(input_ids, ...)` path is unchanged. Visual state is part of the same model `state_dict` and NCLM checkpoint manager. Legacy text-only `nclm_unified` checkpoints can still restore their shared weights; newly introduced `visual_*` parameters retain their fresh initialization. This makes a legacy text checkpoint a shared-backbone warm start, not a trained visual recognizer.

## Training

A full-data configuration is provided at `configs/stage1_phase1_1_visual_alphabet.json`; a deliberately small smoke configuration is `configs/stage1_phase1_1_visual_alphabet_smoke.json`. The smoke configuration caps samples per class in memory and does not alter or fabricate the on-disk dataset.

```bash
# Small smoke run (after real dataset preparation)
python -m nclm.cli visual-alphabet train \
  --config configs/stage1_phase1_1_visual_alphabet_smoke.json \
  --device auto

# Full-data run
python -m nclm.cli visual-alphabet train \
  --config configs/stage1_phase1_1_visual_alphabet.json \
  --device auto

# Continue an interrupted run with the same hyperparameters and dataset
python -m nclm.cli visual-alphabet train \
  --config configs/stage1_phase1_1_visual_alphabet.json \
  --resume artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt

# Optional: initialize shared layers from a compatible text checkpoint
python -m nclm.cli visual-alphabet train \
  --config configs/stage1_phase1_1_visual_alphabet.json \
  --initialize-from artifacts/checkpoints/nclm_unified_v0_7.pt
```

Training supports CPU and CUDA. The configuration value `device: "auto"` selects CUDA when PyTorch reports it available and otherwise uses CPU; pass `--device cuda` to require a GPU. The trainer moves the model and batches to the selected device, validates after each epoch, emits JSONL events, and saves through the shared integrity-checked checkpoint manager. Checkpoints can be resumed on CPU or CUDA, including a CPU-saved checkpoint resumed on a GPU; CUDA RNG state is stored when available. Moving devices may change floating-point results and is not guaranteed to be bit-identical. Existing output checkpoints are not overwritten; choose another output path or resume the existing run. A large job is never started automatically by installation or tests.

Long-running CLI operations print progress to standard output (with flushing so notebook cells show updates while commands run). Training progress includes current epoch and batch, percentage complete, average loss, sample throughput, elapsed time and ETA. Dataset download/preparation, manifest validation, validation evaluation, held-out evaluation and checkpoint saves also announce their current stage. This uses the Python standard library and adds no progress-bar dependency.

## Evaluation and prediction

```bash
python -m nclm.cli visual-alphabet evaluate \
  --checkpoint artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt \
  --device auto

python -m nclm.cli visual-alphabet predict path/to/letter.png \
  --checkpoint artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt
```

Evaluation reports accuracy, macro precision/recall/F1, per-class accuracy, class distribution, a 52×52 confusion matrix, validation loss, and untouched official-test loss. It includes the specific confusable pairs `O/o`, `C/c`, `S/s`, `P/p`, `W/w`, `X/x`, and `I/l`. The CLI prediction output includes top-five class probabilities and notes that the trained domain is handwriting.

## Limitations and acceptance status

- No dataset archive was downloaded as part of source implementation in the current offline build environment. Therefore no per-class sample counts, preview image, training result, or test metric is claimed here. Run `download`, then `prepare`, to generate actual measurements.
- The NIST dataset usage/license terms were not verified sufficiently to assert a license; do not redistribute the data until clarified.
- EMNIST is handwritten. This phase does not establish printed-font recognition or out-of-domain robustness.
- The model's shared decoder uses causal attention and a lightweight patch projection; larger visual architectures and multimodal pretraining are future experiments, not prerequisites to this 52-class software pipeline.
- Tests use tiny generated fixtures only to validate IDX parsing, orientation, data isolation, checkpointing, and model contracts. These fixtures are not training data and do not replace EMNIST.

Results should be recorded only after running full preparation, training, and held-out evaluation. Training accuracy alone is not evidence of successful recognition.


## V2 weak-character follow-up

The optional follow-up that adds independently collected handwriting, training-only augmentation, hard-example loss and a new case-confusion evaluation matrix is documented in [`VISUAL_ALPHABET_V2.md`](VISUAL_ALPHABET_V2.md). It preserves the V1 checkpoint and the official EMNIST held-out validation/test splits.
