# Google Colab + Google Drive GPU workflow

This workflow is for Stage 1 Phase 1.1 visual-alphabet training. The original source snapshot forced this trainer to CPU; this upgraded snapshot supports CPU and NVIDIA CUDA. The separate Stage B text-token training loop in `nclm/training/loop.py` remains CPU-only in this upgrade; this patch targets the `visual-alphabet` command sequence listed in the README.

## 1. Select a GPU runtime

Open the notebook in Google Colab. Choose **Runtime → Change runtime type → GPU** (the exact GPU model depends on current Colab availability). Run the notebook's GPU check cell before installing or training. A GPU runtime alone is not enough: `torch.cuda.is_available()` must return `True` for PyTorch to use CUDA.

Colab resources are not guaranteed and runtimes can be terminated. The notebook therefore stores the dataset and training outputs in Drive, while code and active dataset processing stay on `/content` local storage for performance. Google also recommends reducing repeated I/O against mounted Drive; see the official Colab FAQ and Drive I/O notebook linked below.

## 2. Configure the source repository

The supplied ZIP is a source snapshot, not a Git checkout: it contains no `.git` directory, remote URL, or verifiable branch. Therefore this package cannot infer a valid `git clone` URL. In `notebooks/nclm_visual_alphabet_colab_gpu.ipynb`, replace `REPO_URL` with the actual repository URL. Leave `BRANCH = None` to clone the repository's default branch, or set it to a branch that you have verified exists.

If the repository is not yet pushed to GitHub, upload this upgraded ZIP to Google Drive and use the notebook's optional ZIP-source mode instead of the Git clone mode.

## 3. Install and verify PyTorch

```bash
python -m pip install -e '.[dev,neural]'
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Colab images generally include PyTorch already. The `neural` extra ensures the project dependency is installed; the check is authoritative. Do not continue with `--device cuda` unless CUDA is available.

## 4. Persist the dataset and outputs

The notebook mounts Drive at `/content/drive` and uses:

- `/content/nclm` for the cloned source code and the active local working copy;
- `/content/nclm/datasets/stage1_phase1_1_visual_alphabet` for local dataset processing and training reads;
- `/content/drive/MyDrive/NCLM/visual_alphabet/datasets/...` as the persistent dataset copy;
- `/content/drive/MyDrive/NCLM/visual_alphabet/artifacts/...` for checkpoints and reports;
- `/content/drive/MyDrive/NCLM/visual_alphabet/logs/...` for JSONL logs.

At the start of a new runtime, the notebook restores the dataset from Drive to local storage. On first use, it downloads and prepares the official EMNIST ByClass dataset on local storage, then syncs the prepared dataset to Drive. Checkpoints are written to Drive at the end of every epoch by the existing training loop. This reduces training reads from Drive while retaining resumable checkpoints.

The Drive mount gives notebook code access to the user's Drive. Only run notebooks whose source you trust, and do not share a notebook containing private data or credentials.

## 5. Run training

The notebook runs the smoke config first, then the full config. `--device cuda` explicitly requires GPU use. The full model config default batch size is 32; omit `--batch-size` to use the config value. Choose an override only after benchmarking the Colab GPU.

The upgraded CLI prints live status updates directly into the Colab cell output. Download reports file transfer and extraction stages; preparation reports image-hash scans, per-split image conversion and manifest writes; inspection reports each checked split; training reports the current epoch/batch, percent complete, running average loss, samples/second, elapsed time and estimated time remaining; validation/evaluation report batch progress; and successful epoch checkpoints are announced with their metrics. The output is flushed as it runs, and the implementation does not require `tqdm`.

For a manual Colab workflow, run these cells in order; progress reporting is built into each command:

```python
DATA = "/content/nclm/datasets/stage1_phase1_1_visual_alphabet"

!python -m nclm.cli visual-alphabet download --root "$DATA"
!python -m nclm.cli visual-alphabet prepare --root "$DATA" --validation-ratio 0.1 --seed 20261212
!python -m nclm.cli visual-alphabet inspect --root "$DATA"
!python -m nclm.cli visual-alphabet train --config configs/stage1_phase1_1_visual_alphabet_smoke.json --root "$DATA" --device cuda
!python -m nclm.cli visual-alphabet train --config configs/stage1_phase1_1_visual_alphabet.json --root "$DATA" --device cuda
!python -m nclm.cli visual-alphabet evaluate --checkpoint artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt --root "$DATA" --device cuda
```

The train command uses the config's batch size when `--batch-size` is omitted.

If a Colab session is interrupted, rerun the setup and data-restore cells, then invoke training with both `--resume CHECKPOINT` and `--checkpoint CHECKPOINT` pointing to the same Drive checkpoint. The training signature ignores the execution device, so a compatible CPU checkpoint can also resume on CUDA. Do not change architecture, dataset, sampling, learning rate, or weight decay when using exact resume.

Validation is evaluated each epoch. Run the separate `visual-alphabet evaluate` command to obtain metrics on the untouched official test split. Do not report validation metrics as test performance.

## 6. CLI alternative

When running outside the notebook, the device can also be selected from the config (`training.device` / `evaluation.device`) or overridden on the command line:

```bash
python -m nclm.cli visual-alphabet train \
  --config configs/stage1_phase1_1_visual_alphabet.json \
  --device cuda --batch-size 64

python -m nclm.cli visual-alphabet evaluate \
  --checkpoint artifacts/checkpoints/nclm_stage1_phase1_1_visual_alphabet.pt \
  --device cuda
```

Use `--device auto` to select CUDA when available and otherwise fall back to CPU. Use `--device cpu` to force CPU execution.

## Official Colab references

- [Colab FAQ: runtime types, resource limits, Drive I/O](https://research.google.com/colaboratory/faq.html)
- [Colab notebook: external data, Google Drive mounting and file I/O](https://colab.research.google.com/notebooks/io.ipynb)

## 7. Visual alphabet V2 — use additional writer data

The V2 workflow is documented in [`VISUAL_ALPHABET_V2.md`](VISUAL_ALPHABET_V2.md). It starts from the accepted V1 checkpoint using `--initialize-from`, imports T-H-E Version VI English originals as a training-only dataset, and saves to a separate V2 checkpoint. Do not use `--resume` for the V1-to-V2 transition.

The T-H-E CSV is not included in the project. Download it separately only after confirming your rights to use it. Upload it to Drive and run the importer; inspect the generated preview for correct polarity and orientation before training. The importer requires the user to record a rights note, but does not verify that note or determine legal permission.

The V2 configuration uses batch size 128, learning rate 0.0001, 16 epochs, small affine augmentation, focal loss and a low-weight margin objective for selected confusable case pairs. Start with batch size 128 on an L4 and reduce to 64 if memory is insufficient. These are starting values to test, not a promise of improved accuracy. The held-out EMNIST test split remains unchanged and must be used only for the final V1-versus-V2 comparison.

> **LV0 package note:** The cleaned NCLM v0.4.0 LV0 project bundle intentionally excludes `.ipynb` files. Visual Alphabet remains a separate historical experiment; use its CLI commands in the source tree or retain the original project ZIP if you need the historical notebook files. This Visual Alphabet workflow is not required for LV0 text training.
