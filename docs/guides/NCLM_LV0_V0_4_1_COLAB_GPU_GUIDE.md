# NCLM LV0 v0.4.1 — Google Colab GPU guide

This guide runs NCLM v0.4.1 in a temporary Colab runtime and stores durable files in Google Drive. Use the new v0.4.1 experiment paths; do not write over the v0.4.0 checkpoint.

## 1. Drive layout

Create this layout in `MyDrive/NCLM/`:

```text
NCLM/
├── LV0_V0_4/
│   ├── checkpoints/nclm_lv0_v0_4_latest.pt
│   ├── datasets/tinystories_lv0_10k.tar.gz
│   └── source/NCLM_LV0_V0_4_GPU_CLEAN_PROJECT.zip
└── LV0_V0_4_1/
    ├── source/NCLM_LV0_V0_4_1_GPU_PERFORMANCE_OPTIMIZATION.zip
    ├── checkpoints/
    ├── datasets/
    ├── metrics/
    ├── logs/
    ├── evaluations/
    ├── benchmarks/
    └── backups/
```

The v0.4.0 checkpoint and dataset archive are not included in the source ZIP. Copy them from the existing v0.4.0 Drive workspace without renaming or modifying the originals. Back up the v0.4.0 checkpoint before any experiment.

## 2. Select a GPU and mount Drive

In Colab, select **Runtime → Change runtime type → T4 GPU** (or another available CUDA GPU). Then:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
from pathlib import Path

OLD_ROOT = Path('/content/drive/MyDrive/NCLM/LV0_V0_4')
NEW_ROOT = Path('/content/drive/MyDrive/NCLM/LV0_V0_4_1')
for folder in ['source', 'checkpoints', 'datasets', 'metrics', 'logs', 'evaluations', 'benchmarks', 'backups']:
    (NEW_ROOT / folder).mkdir(parents=True, exist_ok=True)

SOURCE_ZIP = NEW_ROOT / 'source' / 'NCLM_LV0_V0_4_1_GPU_PERFORMANCE_OPTIMIZATION.zip'
OLD_CHECKPOINT = OLD_ROOT / 'checkpoints' / 'nclm_lv0_v0_4_latest.pt'
DATA_ARCHIVE = OLD_ROOT / 'datasets' / 'tinystories_lv0_10k.tar.gz'
assert SOURCE_ZIP.is_file(), SOURCE_ZIP
assert OLD_CHECKPOINT.is_file(), OLD_CHECKPOINT
assert DATA_ARCHIVE.is_file(), DATA_ARCHIVE
print('v0.4.1 source:', SOURCE_ZIP)
print('v0.4.0 checkpoint preserved:', OLD_CHECKPOINT)
```

## 3. Extract locally and restore the dataset

Keep training data and working files on Colab local storage. Use Drive for persistent copies of datasets, checkpoints, metrics and logs.

```python
import zipfile, tarfile, shutil
from pathlib import Path

WORK = Path('/content/nclm-v041-work')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
with zipfile.ZipFile(SOURCE_ZIP) as archive:
    archive.extractall(WORK)
PROJECT = WORK / 'NCLM_LV0_V0_4_CLEAN_PROJECT'
assert (PROJECT / 'pyproject.toml').is_file()
with tarfile.open(DATA_ARCHIVE, 'r:gz') as archive:
    archive.extractall(PROJECT)
MANIFEST = PROJECT / 'datasets' / 'lv0_tinystories' / 'manifest.jsonl'
assert MANIFEST.is_file(), MANIFEST
print('Project:', PROJECT)
print('Manifest:', MANIFEST)
```

```python
import os
os.chdir(PROJECT)
```

## 4. Verify PyTorch/CUDA before installation

Do not overwrite a working Colab CUDA build with a generic CPU-only PyTorch wheel.

```python
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU runtime and confirm the CUDA-enabled PyTorch build.')
print('GPU:', torch.cuda.get_device_name(0))
print('CUDA runtime:', torch.version.cuda)
print('Capability:', torch.cuda.get_device_capability(0))
```

Install the project and test dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e '.[dev,data]'
```

If PyTorch is not installed, install the neural extra separately and re-check CUDA. Do not guess a CUDA wheel version; use the official PyTorch installation selector if the Colab image lacks a CUDA-enabled build.

## 5. Run tests and a short FP32 smoke test

```bash
python -m nclm.cli --version
python scripts/check_neural_backend.py
python -m pytest -q
```

Run a short FP32 smoke test before a long job:

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device cuda --precision fp32 --max-steps 5 \
  --checkpoint /content/nclm_v041_smoke.pt \
  --save-every-steps 1 \
  --metrics /content/nclm_v041_smoke.json \
  --logs /content/nclm_v041_smoke.jsonl
```

Inspect the new checkpoint and ensure the JSON output shows `device: cuda`:

```bash
python -m nclm.cli checkpoint-info /content/nclm_v041_smoke.pt
```

## 6. Start a new v0.4.1 experiment from v0.4.0 weights

This is the recommended default upgrade workflow. It preserves the original checkpoint and starts a new optimizer and step counter.

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device cuda --precision fp32 \
  --batch-size 2 --gradient-accumulation-steps 2 \
  --max-steps 10000 \
  --initialize-from "$OLD_CHECKPOINT" \
  --checkpoint "$NEW_ROOT/checkpoints/nclm_lv0_v0_4_1_latest.pt" \
  --save-every-steps 100 \
  --metrics "$NEW_ROOT/metrics/nclm_lv0_v0_4_1_metrics.json" \
  --logs "$NEW_ROOT/logs/nclm_lv0_v0_4_1_training.jsonl"
```

The first v0.4.1 optimizer step is step 1. The checkpoint metadata reports the source v0.4.0 step under `initialized_from_checkpoint`; optimizer state and progress are not imported.

## 7. Exact resume from the original v0.4.0 checkpoint

Use this only when the dataset fingerprint and all training-signature settings match the saved v0.4.0 run. The v0.4.0 source config used validation every 10 steps; v0.4.1 defaults to every 100, so explicitly restore the legacy cadence. Keep the source checkpoint read-only and save the resumed run to a new path.

The following example continues a checkpoint at step 10,000 to target step 12,000:

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device cuda --precision fp32 \
  --batch-size 2 --gradient-accumulation-steps 2 \
  --validation-interval-steps 10 \
  --max-steps 12000 \
  --resume "$OLD_CHECKPOINT" \
  --checkpoint "$NEW_ROOT/checkpoints/nclm_lv0_v0_4_1_resumed_latest.pt" \
  --save-every-steps 100 \
  --metrics "$NEW_ROOT/metrics/nclm_lv0_v0_4_1_resume_metrics.json" \
  --logs "$NEW_ROOT/logs/nclm_lv0_v0_4_1_resume.jsonl"
```

If the trainer rejects a signature, do not bypass it. Compare the saved settings, dataset fingerprint, context length and optimizer configuration. Use `--initialize-from` for a new trajectory instead.

## 8. FP16 mixed-precision experiment

After validating FP32, run FP16 as a distinct experiment. Do not resume an FP32 optimizer checkpoint as if it were an exact FP16 continuation. Initialize from model weights or start from a new model and write a separate checkpoint:

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device cuda --precision fp16 \
  --batch-size 2 --gradient-accumulation-steps 2 \
  --max-steps 10000 \
  --initialize-from "$OLD_CHECKPOINT" \
  --checkpoint "$NEW_ROOT/checkpoints/nclm_lv0_v0_4_1_fp16_latest.pt" \
  --save-every-steps 100 \
  --metrics "$NEW_ROOT/metrics/nclm_lv0_v0_4_1_fp16_metrics.json" \
  --logs "$NEW_ROOT/logs/nclm_lv0_v0_4_1_fp16_training.jsonl"
```

Check the loss history for NaN/Inf, watch skipped AMP optimizer-step events and verify a fresh-process resume from the FP16 checkpoint before scaling the run. FP16 is implemented but was not tested on a Tesla T4 in the implementation environment.

## 9. Benchmark v0.4.0 against v0.4.1 on the same GPU

Extract the original source ZIP separately, unchanged, to `/content/nclm-v040`. Then run the benchmark runner against the real LV0 manifest:

```bash
python scripts/benchmark_training.py \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --baseline-source /content/nclm-v040/NCLM_LV0_V0_4_CLEAN_PROJECT \
  --batch-sizes 2,4,8,16 \
  --gradient-accumulation-steps 1 \
  --warmup-steps 20 --steps 100 \
  --validation-interval-steps 100 \
  --checkpoint-interval-steps 100 \
  --device cuda --precision fp32 \
  --output-dir "$NEW_ROOT/benchmarks/v0_4_1_t4_fp32"
```

Every batch size is a separate experiment with a potentially different effective batch and optimization trajectory. Benchmark a stable training workload long enough to reduce timing noise. Record Colab GPU type, PyTorch/CUDA versions and the manifest fingerprint. To evaluate FP16, run a separate v0.4.1-only benchmark with `--precision fp16` and a different output directory.

## 10. Monitor and evaluate

The CLI prints the live dashboard to the cell's stderr stream, while JSON summary remains on stdout. `nvidia-smi` fields display as unavailable when the runtime does not expose telemetry.

```bash
nvidia-smi
nvidia-smi dmon -s pucm -d 2
```

Validate and test the final checkpoint without changing the training dataset/split:

```bash
python -m nclm.cli evaluate-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --checkpoint "$NEW_ROOT/checkpoints/nclm_lv0_v0_4_1_latest.pt" \
  --split validation --device cuda \
  --report "$NEW_ROOT/evaluations/lv0_validation_v0_4_1.json"

python -m nclm.cli evaluate-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --checkpoint "$NEW_ROOT/checkpoints/nclm_lv0_v0_4_1_latest.pt" \
  --split test --device cuda \
  --report "$NEW_ROOT/evaluations/lv0_test_v0_4_1.json"
```

Copy the final logs, metrics, benchmark report and evaluations to Drive. Do not delete or replace the v0.4.0 source checkpoint.
