# NCLM LV0 v0.4.0 — Google Colab GPU + Google Drive Guide

**Package/model release:** NCLM v0.4.0  
**Learning version:** LV0 — Basic representations and neural processing  
**Architecture version:** 0.2.0  
**Training devices:** CPU and NVIDIA CUDA (PyTorch)  
**Notebooks:** No project `.ipynb` file is required or included.

This guide runs the existing integrated NCLM v0.4 project in a temporary Google Colab runtime. Google Drive stores the source archive, prepared data, checkpoints, metrics, logs and evaluation reports. The working copy runs on Colab's local `/content` storage for better file I/O.

## 1. What the GPU upgrade changes

The text-learning path used for LV0 can now run on CPU or NVIDIA CUDA:

- `--device auto` selects CUDA when PyTorch reports it available; otherwise it uses CPU.
- `--device cuda` requires an available CUDA device and reports an error rather than silently falling back.
- `--device cuda:0` or another valid index selects a specific GPU.
- `--device cpu` forces CPU execution.
- Training batches, validation batches, evaluation and generation use the selected device.
- Checkpoints store model weights in a portable form and preserve CUDA RNG state for CUDA training runs. A checkpoint can be restored on CPU or CUDA.
- The training signature treats the device as an execution choice, so the same run can resume on a different device when the model, tokenizer, dataset and actual training settings remain compatible.

**Important reproducibility boundary:** CPU resume is tested for deterministic parity in the existing suite. CUDA resume restores saved training state and random states, but GPU results are not guaranteed to be bit-for-bit identical across different GPU models, drivers, CUDA/PyTorch builds or kernels. Keep the same runtime environment when reproducibility is important.

The default reference model is approximately 1.09 million parameters and uses FP32. This upgrade does not add mixed-precision/AMP training or change the Transformer architecture, tokenizer, learning objective or model version.

## 2. LV0 model/version map

| Model version | Included development work | LV0 learning objective |
|---|---|---|
| v0.1 | Unified neural architecture | LV0.1 — Basic representations and neural processing |
| v0.2 | Text Transformer, byte tokenizer, embeddings, causal attention and next-token loss | LV0.2 — Token processing, embeddings and attention |
| v0.3 | Text manifest, sequence preparation, training, validation and metrics | LV0.3 — Basic text patterns and next-token prediction |
| v0.4 | Checkpoint integrity, safe loading, recovery, resume and CPU/CUDA execution | LV0.4 — Preserve learned representations and resume training |

**NCLM v0.4.0 = v0.1 + v0.2 + v0.3 + v0.4.** The GPU work is an implementation upgrade within v0.4; it does not create a new model version or mean that LV0 is already trained to completion.

The tokenizer remains fixed `utf8_byte_v1` with 259 IDs: bytes 0–255, PAD 256, BOS 257 and EOS 258. The model learns embeddings and attention parameters from next-token training; no tokenizer-vocabulary training is part of LV0.

## 3. Prepare the Google Drive folders

Upload the supplied upgraded ZIP into `MyDrive/NCLM/LV0_V0_4/source/` with this filename:

```text
NCLM_LV0_V0_4_GPU_CLEAN_PROJECT.zip
```

The guide expects this Drive layout:

```text
MyDrive/
└── NCLM/
    └── LV0_V0_4/
        ├── source/
        │   └── NCLM_LV0_V0_4_GPU_CLEAN_PROJECT.zip
        ├── datasets/
        ├── checkpoints/
        ├── metrics/
        ├── logs/
        ├── evaluations/
        └── backups/
```

## 4. Start a Colab GPU runtime and mount Drive

1. Open Google Colab and create a temporary blank notebook/runtime.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU runtime).
3. Save no notebook into the NCLM source project. Paste the following snippets into temporary Colab cells.

Mount Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Create folders and locate the uploaded ZIP:

```python
from pathlib import Path

DRIVE_ROOT = Path('/content/drive/MyDrive/NCLM/LV0_V0_4')
for folder in ['source', 'datasets', 'checkpoints', 'metrics', 'logs', 'evaluations', 'backups']:
    (DRIVE_ROOT / folder).mkdir(parents=True, exist_ok=True)

SOURCE_ZIP = DRIVE_ROOT / 'source' / 'NCLM_LV0_V0_4_GPU_CLEAN_PROJECT.zip'
assert SOURCE_ZIP.is_file(), f'Upload the upgraded ZIP first: {SOURCE_ZIP}'
print('Source archive:', SOURCE_ZIP, 'bytes:', SOURCE_ZIP.stat().st_size)
```

## 5. Extract the source to Colab local storage

```python
import zipfile
from pathlib import Path

WORK_ROOT = Path('/content/nclm-work')
WORK_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(SOURCE_ZIP) as archive:
    archive.extractall(WORK_ROOT)

PROJECT = WORK_ROOT / 'NCLM_LV0_V0_4_CLEAN_PROJECT'
assert (PROJECT / 'pyproject.toml').is_file(), f'Project was not extracted: {PROJECT}'
print('Project:', PROJECT)
```

Change the shell working directory in a Colab cell:

```bash
%cd /content/nclm-work/NCLM_LV0_V0_4_CLEAN_PROJECT
```

## 6. Check PyTorch and GPU before installing anything

Colab usually provides a CUDA-enabled PyTorch build already. Check it first; do not replace a working Colab PyTorch build with a CPU-only wheel.

```python
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('CUDA runtime:', torch.version.cuda)
else:
    raise RuntimeError('No CUDA GPU detected. Recheck Runtime > Change runtime type and select a GPU.')
```

Install the project and development/data tools without forcing a new PyTorch wheel:

```bash
python -m pip install --upgrade pip
python -m pip install -e '.[dev,data]'
```

If PyTorch is not installed at all, install the `neural` extra:

```bash
python -m pip install -e '.[neural,dev,data]'
```

If that changes PyTorch to a build without CUDA, select the correct PyTorch CUDA wheel for the runtime from the official PyTorch installation selector, restart the runtime, and repeat the GPU check. Do not guess the CUDA wheel version.

Verify the package and both compute paths:

```bash
python -m nclm.cli --version
python -m nclm.cli --help
python scripts/check_neural_backend.py
```

The backend script reports a CPU tensor operation and, when available, performs a CUDA tensor operation. Continue with the GPU workflow only when it reports `PyTorch CUDA tensor operation: PASSED`.

## 7. Run the full software tests

```bash
python -m pytest -q
```

The CUDA integration test runs when a CUDA device is available and is skipped otherwise. CPU-resume parity remains covered separately. Save the actual Colab test output with the run records; do not assume a test pass from a different environment guarantees the current runtime is configured correctly.

## 8. First smoke test before downloading a large dataset

The bundled `datasets/text_sample/manifest.jsonl` is a small software smoke dataset, not a meaningful language corpus. Use it first to check the end-to-end GPU path:

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4.json \
  --manifest datasets/text_sample/manifest.jsonl \
  --device cuda \
  --max-steps 2 \
  --checkpoint /content/nclm_smoke_checkpoint.pt \
  --save-every-steps 1 \
  --metrics /content/nclm_smoke_metrics.json \
  --logs /content/nclm_smoke_training.jsonl
```

The JSON output must show a device beginning with `cuda`. If it shows `cpu`, do not treat the run as GPU training. If CUDA was explicitly selected and is unavailable, the command should stop with a clear error.

Inspect the checkpoint:

```bash
python -m nclm.cli checkpoint-info /content/nclm_smoke_checkpoint.pt
```

## 9. Prepare the LV0 training dataset

### Starter recommendation: TinyStories sample

Dataset page: <https://huggingface.co/datasets/roneneldan/TinyStories>  
Dataset card: <https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/README.md>  
Declared license: `cdla-sharing-1.0`  
License text: <https://cdla.dev/sharing-1-0/>

The project script streams a bounded subset, removes exact duplicate story text and assigns deterministic train/validation/test splits. The held-out test split is kept separate from training.

**License caution:** a public dataset download does not itself grant unrestricted use. Review CDLA-Sharing-1.0, preserve source/provenance information and assess its sharing requirements before redistribution or commercial use. The helper script records the declared license and flags the required review; it does not grant legal permission.

Prepare 10,000 records:

```bash
python scripts/prepare_lv0_tinystories.py \
  --output-root datasets/lv0_tinystories \
  --max-records 10000 \
  --seed 20261215
```

Inspect split counts and manifest details:

```python
from pathlib import Path
from nclm.training.text_data import load_text_manifest, build_split_sequences
from nclm.neural.tokenizer import ByteTokenizer
from nclm.neural.transformer import TransformerConfig

manifest = Path('datasets/lv0_tinystories/manifest.jsonl')
corpus = load_text_manifest(manifest)
model_config = TransformerConfig.from_json('configs/nclm_v0_4.json')
for split in ['train', 'validation', 'test']:
    documents = corpus.split_documents(split)
    windows = build_split_sequences(
        corpus, split,
        context_length=model_config.context_length,
        tokenizer=ByteTokenizer(),
    )
    print(f'{split}: documents={len(documents):,}, sequence_windows={len(windows):,}')
print('Manifest SHA-256:', corpus.manifest_sha256)
```

Stop if a split is empty, the manifest is invalid, or provenance/license fields are missing. Do not edit the manifest after training begins unless you intend to start a new run.

## 10. Back up the prepared dataset to Google Drive

```bash
mkdir -p /content/drive/MyDrive/NCLM/LV0_V0_4/datasets

tar -czf /content/drive/MyDrive/NCLM/LV0_V0_4/datasets/tinystories_lv0_10k.tar.gz \
  datasets/lv0_tinystories
```

Keep the active dataset on `/content` during training for faster reads. The Drive archive is the durable backup.

## 11. Train LV0 on the GPU

Start with a modest step budget. Increase it only after the smoke run, dataset checks, GPU test and storage backup succeed.

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device cuda \
  --max-steps 100 \
  --checkpoint /content/drive/MyDrive/NCLM/LV0_V0_4/checkpoints/nclm_lv0_v0_4_latest.pt \
  --save-every-steps 5 \
  --metrics /content/drive/MyDrive/NCLM/LV0_V0_4/metrics/nclm_lv0_v0_4_metrics.json \
  --logs /content/drive/MyDrive/NCLM/LV0_V0_4/logs/nclm_lv0_v0_4_training.jsonl
```

The training output records both requested and resolved device. Check that `device` is `cuda` or `cuda:N`. Checkpoints, metrics and logs are written directly to Drive; the data loader reads the local `/content` dataset.

You can also use `--device auto`. The v0.4 config already sets `runtime.device` to `auto`, which prefers CUDA when available and otherwise falls back to CPU. Use explicit `--device cuda` for a GPU-only run that must not fall back.

## 12. Resume after interruption

Use the same manifest, architecture/tokenizer and training settings. Increase `--max-steps` to the new target total; it is not the number of additional steps.

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device cuda \
  --max-steps 200 \
  --resume /content/drive/MyDrive/NCLM/LV0_V0_4/checkpoints/nclm_lv0_v0_4_latest.pt \
  --checkpoint /content/drive/MyDrive/NCLM/LV0_V0_4/checkpoints/nclm_lv0_v0_4_latest.pt \
  --save-every-steps 5 \
  --metrics /content/drive/MyDrive/NCLM/LV0_V0_4/metrics/nclm_lv0_v0_4_resume_metrics.json \
  --logs /content/drive/MyDrive/NCLM/LV0_V0_4/logs/nclm_lv0_v0_4_resume.jsonl
```

A compatible CPU checkpoint may also be resumed on CUDA, or a CUDA checkpoint on CPU. The device is not considered a data/optimizer hyperparameter. Cross-device or cross-hardware runs can produce slightly different floating-point results and are not guaranteed to be bitwise identical.

## 13. Evaluate and generate using GPU

Validation is used during development. Keep the test split held out until training choices are fixed.

```bash
python -m nclm.cli evaluate-neural \
  --config configs/nclm_v0_4.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --checkpoint /content/drive/MyDrive/NCLM/LV0_V0_4/checkpoints/nclm_lv0_v0_4_latest.pt \
  --split validation --device cuda \
  --report /content/drive/MyDrive/NCLM/LV0_V0_4/evaluations/lv0_validation.json
```

Final held-out test report:

```bash
python -m nclm.cli evaluate-neural \
  --config configs/nclm_v0_4.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --checkpoint /content/drive/MyDrive/NCLM/LV0_V0_4/checkpoints/nclm_lv0_v0_4_latest.pt \
  --split test --device cuda \
  --report /content/drive/MyDrive/NCLM/LV0_V0_4/evaluations/lv0_test.json
```

Generation:

```bash
python -m nclm.cli generate-text \
  --config configs/nclm_v0_4.json \
  --checkpoint /content/drive/MyDrive/NCLM/LV0_V0_4/checkpoints/nclm_lv0_v0_4_latest.pt \
  --prompt 'Once upon a time' \
  --max-new-tokens 80 \
  --device cuda
```

Evaluation and generation JSON also report the resolved device. The model remains a small prototype; a successful run does not demonstrate broad language understanding or assistant-level ability.

## 14. Final LV0 evidence to preserve

Keep these artifacts in Google Drive:

- Upgraded source ZIP and its checksum.
- TinyStories source revision, dataset report and manifest (plus compressed dataset backup).
- Exact v0.4 config and CLI command used.
- Training checkpoint(s), metrics JSON and JSONL logs.
- Validation report and final held-out test report.
- Smoke test output, backend CUDA probe and `pytest` output.
- A short run note recording Colab GPU type, PyTorch version, CUDA runtime and dates.

## 15. What this upgrade does not claim

- It does not change `NCLM v0.4.0`, architecture `0.2.0`, model lineage or LV0 learning objectives.
- It does not add mixed precision, distributed training, multi-GPU data parallelism or a larger model.
- It does not make the model a capable assistant or prove broad language understanding.
- It does not include an `.ipynb` notebook.
- It does not automatically download large datasets or start long training jobs.
