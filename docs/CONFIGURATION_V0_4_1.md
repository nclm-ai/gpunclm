# NCLM v0.4.1 configuration reference

The primary config is `configs/nclm_v0_4_1.json`. The v0.4.0 config and its defaults remain available unchanged.

## Training settings

| JSON field | CLI override | Meaning |
|---|---|---|
| `training.batch_size_sequences` | `--batch-size` | Number of sequences per micro-batch |
| `training.gradient_accumulation_steps` | `--gradient-accumulation-steps` | Micro-batches per optimizer update |
| `training.validation_interval_steps` | `--validation-interval-steps` | Full validation cadence in optimizer steps |
| `training.max_steps` | `--max-steps` | Target total optimizer steps, not additional steps on resume |
| `training.learning_rate` | config only | AdamW base learning rate |
| `training.weight_decay` | config only | AdamW weight decay |
| `training.gradient_clip_norm` | config only | Maximum gradient norm |
| `training.warmup_steps` | config only | Linear learning-rate warm-up steps |
| `training.seed` | config only | Python/PyTorch/CUDA seed |

## Runtime settings

| JSON field | CLI override | Meaning |
|---|---|---|
| `runtime.device` | `--device auto|cpu|cuda|cuda:N` | Device selection; explicit CUDA fails when unavailable |
| `runtime.precision` | `--precision fp32|fp16` | FP32 is default; FP16 requires CUDA and GradScaler |
| `runtime.pin_memory` | `--pin-memory` / `--no-pin-memory` | Pin host batches for CUDA copies |
| `runtime.non_blocking_transfer` | `--non-blocking-transfer` / `--no-non-blocking-transfer` | Request asynchronous host-to-device copies |
| `runtime.dashboard_interval_steps` | `--dashboard-interval-steps` | Successful optimizer steps between dashboard updates |
| `runtime.monitor_gpu` | `--monitor-gpu` / `--no-monitor-gpu` | Enable best-effort NVIDIA telemetry collection |

Pinned memory and non-blocking transfers are active only on CUDA. They do not change the training signature because they do not change the optimization objective.

## Checkpoint settings

`checkpoint.save_every_steps` can be overridden with `--save-every-steps`. Periodic saves are atomic and integrity checked. The final target step is saved automatically when a checkpoint path is supplied.

Do not use the original v0.4.0 checkpoint path as the v0.4.1 output path. Use a new filename under `artifacts/experiments/nclm_lv0_v0_4_1/checkpoints/`.

## Exact resume and initialization

- `--resume PATH` restores optimizer, progress, RNG and compatible scaler state. Keep trajectory-changing settings fixed.
- `--initialize-from PATH` imports only model weights. It starts a new optimizer and step counter.
- These flags are mutually exclusive.

The v0.4.1 default validation interval is 100. An exact resume from a v0.4.0 checkpoint created with validation interval 10 must pass `--validation-interval-steps 10` to match the stored legacy training signature.

## Examples

```bash
# Conservative FP32 run
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device auto --precision fp32 --batch-size 2 \
  --gradient-accumulation-steps 2 --max-steps 10000 \
  --checkpoint artifacts/experiments/nclm_lv0_v0_4_1/checkpoints/nclm_lv0_v0_4_1_latest.pt

# Explicit CUDA FP16 run after a successful FP32 smoke test
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --device cuda --precision fp16 --max-steps 10000 \
  --checkpoint artifacts/experiments/nclm_lv0_v0_4_1/checkpoints/nclm_lv0_v0_4_1_fp16_latest.pt
```
