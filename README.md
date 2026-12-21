# NCLM — Unified Neural Model (software v0.5.0)

**Current software release:** v0.5.0 — LV1 Existing Dataset Foundation. It extends the existing v0.4.1 model/training repository without changing the v0.4.1 Transformer architecture, text trainer, tokenizer or checkpoint format. The LV1 milestone in this release is dataset infrastructure; visual-model training with expanded datasets is not yet part of v0.5.0.


NCLM v0.4.1 is the GPU execution and training-system optimization release built on the existing v0.4.0 LV0 foundation. It preserves the unified model, Transformer architecture, tokenizer, learning objective and checkpoint format while adding optional CUDA FP16, optimized batch transfer, configurable training intervals, live telemetry and reproducible throughput benchmarks.

This is a small research prototype, not a general-purpose assistant or a proven language-understanding system. Passing software tests demonstrates implementation behavior, not broad model capability.

## Software release sequence

| Release | Development objective | Status |
|---|---|---|
| v0.1 | Unified neural architecture | Complete |
| v0.2 | Text Transformer | Complete |
| v0.3 | Text-training foundation | Complete |
| v0.4.0 | Checkpointing, saving, loading, recovery and reproducibility | Preserved baseline |
| v0.4.1 | GPU execution, AMP option, live monitoring and benchmarking | Implemented; target Colab GPU measurements pending |
| v0.5.0 | LV1 existing-dataset catalog, importers, provenance and integrity audits | Software foundation implemented; real-data acceptance pending |

The architecture lineage remains `nclm_unified`, architecture version `0.2.0`. v0.4.1 is not a new model architecture or learning stage.

## Current model contract

| Setting | Value |
|---|---:|
| Model lineage | `nclm_unified` |
| Architecture version | `0.2.0` |
| Tokenizer | UTF-8 byte-level `utf8_byte_v1` |
| Vocabulary | 259 IDs (bytes 0–255, PAD 256, BOS 257, EOS 258) |
| Hidden size | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Head dimension | 32 |
| Feed-forward | SwiGLU, inner width 512 |
| Context length | 128 |
| Trainable parameters | 1,090,048 |
| Text training devices | CPU + NVIDIA CUDA |
| Default precision | FP32 |

The tokenizer is fixed byte-level tokenization; it is not a learned BPE/word tokenizer. The LV0 objective remains causal next-token prediction.

## Install and test

```bash
python -m pip install -e '.[neural,dev]'
python scripts/check_neural_backend.py
python -m nclm.cli --version
python -m pytest -q
```

Optional Hugging Face data-preparation dependencies:

```bash
python -m pip install -e '.[data]'
```

## Prepare the LV0 TinyStories manifest

```bash
python scripts/prepare_lv0_tinystories.py \
  --output-root datasets/lv0_tinystories \
  --max-records 10000 \
  --seed 20261215
```

The dataset card declares CDLA-Sharing-1.0. Review and comply with its terms before training or redistribution. The helper records provenance and flags the required review; it does not grant legal permission.

## Start a new v0.4.1 experiment

Use the v0.4.1 config and a separate experiment/checkpoint location. FP32 remains the default:

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device auto --precision fp32 \
  --batch-size 2 --gradient-accumulation-steps 2 \
  --max-steps 10000 \
  --initialize-from artifacts/checkpoints/nclm_lv0_v0_4_latest.pt \
  --checkpoint artifacts/experiments/nclm_lv0_v0_4_1/checkpoints/nclm_lv0_v0_4_1_latest.pt \
  --save-every-steps 100 \
  --metrics artifacts/experiments/nclm_lv0_v0_4_1/metrics/training.json \
  --logs artifacts/experiments/nclm_lv0_v0_4_1/logs/training.jsonl
```

`--initialize-from` imports compatible model weights only and starts a new optimizer and step count. It is not exact resume.

For exact resume, use `--resume PATH` and match the saved training settings, dataset fingerprint and training signature. See the [v0.4.1 milestone](docs/MILESTONE_V0_4_1_GPU_PERFORMANCE_OPTIMIZATION.md) for the v0.4.0 legacy-cadence note.

## GPU performance options and live dashboard

- `--precision fp32|fp16` selects numerical precision; FP16 requires CUDA and is never enabled implicitly.
- `--batch-size`, `--gradient-accumulation-steps`, `--validation-interval-steps` and `--save-every-steps` control workload/cadence.
- `--pin-memory` and `--non-blocking-transfer` select CUDA batch transfer options.
- `--dashboard-interval-steps` controls live progress output; `--no-monitor-gpu` disables optional `nvidia-smi` sampling.

The dashboard shows optimizer-step progress, loss, LR, saved-checkpoint step, elapsed/ETA, measured throughput and available GPU telemetry. Structured events are written to the JSONL log. Missing GPU telemetry is shown as unavailable rather than fabricated.

## Reproducible benchmark

Extract the original v0.4.0 source archive into a separate folder, then run:

```bash
python scripts/benchmark_training.py \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --baseline-source /path/to/extracted-v0.4.0-project \
  --batch-sizes 2,4,8,16 \
  --gradient-accumulation-steps 1 \
  --warmup-steps 20 --steps 100 \
  --validation-interval-steps 100 --checkpoint-interval-steps 100 \
  --device cuda --precision fp32 \
  --output-dir artifacts/benchmarks/v0_4_1
```

The report records both source variants' configuration, data fingerprint, wall-clock throughput, validation/checkpoint time and available GPU telemetry. Different batch sizes change effective batch and training trajectory; compare those experiments accordingly. The current local CPU-only smoke comparison did not demonstrate a speedup; a target Colab GPU benchmark is still required. See [`docs/experiments/V0_4_1_BENCHMARK_PROTOCOL.md`](docs/experiments/V0_4_1_BENCHMARK_PROTOCOL.md).

## Documentation

- [v0.4.1 GPU optimization milestone](docs/MILESTONE_V0_4_1_GPU_PERFORMANCE_OPTIMIZATION.md)
- [Configuration reference](docs/CONFIGURATION_V0_4_1.md)
- [Google Colab GPU guide](docs/guides/NCLM_LV0_V0_4_1_COLAB_GPU_GUIDE.md)
- [Benchmark protocol](docs/experiments/V0_4_1_BENCHMARK_PROTOCOL.md)
- [v0.4.0 checkpoint/recovery milestone](docs/MILESTONE_V0_4_CHECKPOINTING_RECOVERY.md)

The bundled `datasets/text_sample/` corpus is a software smoke test only. It is not enough to demonstrate meaningful language capability. Keep train/validation/test splits isolated, retain dataset fingerprints and do not use the test split for development decisions.

## v0.5.0 — LV1 Existing Dataset Foundation

The v0.5.0 software release adds `nclm datasets` commands for reviewing the existing dataset catalog, importing HASYv2 published folds, importing existing ImageFolder splits, and auditing manifests/split leakage. It does not generate training data or start visual-model training. Read the [v0.5.0 milestone and commands](docs/MILESTONE_V0_5_0_LV1_EXISTING_DATASET_FOUNDATION.md).

```bash
python -m nclm.cli datasets catalog
python -m nclm.cli datasets info hasyv2
python -m nclm.cli datasets download-hasyv2
python -m nclm.cli datasets import-hasyv2 --source-root /path/printed/as/dataset_root --output-root datasets/lv1/hasyv2_fold1 --fold 1
python -m nclm.cli datasets audit datasets/lv1/hasyv2_fold1 --hash-images
```

The source ZIP does not contain third-party dataset archives. Review each source's terms and import only datasets whose intended use is permitted.
