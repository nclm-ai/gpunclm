# NCLM v0.4.1 — GPU Performance Optimization

**Software release:** `0.4.1`  
**Learning version:** `LV0`  
**Model lineage:** `nclm_unified`  
**Architecture version:** `0.2.0` (unchanged)  
**Default precision:** FP32  
**Checkpoint format:** version 1 (unchanged)

## 1. Release boundary

NCLM v0.4.1 improves execution, observability and experiment controls around the v0.4.0 trainer. It does not replace the model, change its parameter structure, alter the UTF-8 byte tokenizer, change LV0 next-token prediction, or modify the train/validation/test methodology.

The architecture configuration in `configs/nclm_v0_4_1.json` is checked against `configs/nclm_v0_4.json` by the release tests. The 1,090,048-parameter model, hidden size 128, four Transformer layers, four attention heads, 32-dimensional heads and context length 128 remain unchanged.

The original `configs/nclm_v0_4.json` and v0.4.0 checkpoint format remain supported. A checkpoint binary was not part of the supplied source archive; the original checkpoint must be retained separately.

## 2. What changed

### Training and transfer path

- Token counts for gradient-accumulation weighting are calculated while masks are still on CPU. This removes avoidable device-to-host `.item()` synchronization for every micro-batch.
- The causal-LM loss path in the trainer avoids the separate GPU `any().item()` validity check. The CPU mask count is checked before launching a batch, and cross-entropy retains the same shifted targets and `ignore_index=-100` objective.
- CUDA batches can be pinned before transfer. `non_blocking_transfer` is configurable and only enabled on the CUDA path when selected. CPU execution remains ordinary CPU tensors and blocking-free of accelerator assumptions.
- Gradient accumulation remains target-token weighted. A final partial accumulation group uses the actual number of valid targets and updates only once.
- Optional FP16 AMP uses `torch.autocast` and `torch.amp.GradScaler` (with a compatibility fallback). The scaler unscales gradients before clipping. FP32 remains the default and does not enable autocast or scaling.
- FP16 is explicitly rejected on CPU rather than silently falling back to another precision.

### Validation and checkpoint controls

- Validation interval is configurable in JSON and CLI. Validation still evaluates every sequence in the selected validation split and computes a target-token-weighted loss.
- Checkpoint interval is configurable with `--save-every-steps`. The final optimizer step is saved even when it does not coincide with the periodic interval.
- Checkpoint saves remain atomic and SHA-256 protected. The payload can now contain optional `scaler_state`; existing format-v1 files without that key remain readable.
- FP16 exact resume restores GradScaler state as well as model, optimizer, scheduler metadata, position and RNG. FP32 exact resume preserves the old v0.4 signature shape.

### Live monitoring and metrics

- The training process emits a compact, multi-line console dashboard to stderr at the configured interval. Keeping the dashboard on stderr preserves machine-readable JSON on stdout for existing CLI callers.
- Dashboard values include current/target step, progress, training and available validation loss, learning rate, last successfully saved checkpoint step, elapsed time, observed ETA, steps/s, target tokens/s, sequences/s, average optimizer-step duration and training error state.
- GPU name comes from PyTorch when available. Utilization, used/total memory and temperature are queried through optional `nvidia-smi`. Missing telemetry is represented as unavailable (`null` in logs), never as a synthetic zero.
- JSONL events include per-step duration and throughput, validation duration, checkpoint duration, dashboard snapshots, skipped AMP updates and training errors. The final metrics JSON includes a performance summary.

### Training-loop scope decisions

`torch.compile`, custom CUDA kernels, asynchronous data-loader workers and a separate architecture were not introduced. No measured evidence in the supplied environment justified that additional complexity. The current data set is already materialized as a sequence list; the main safe reductions were removing redundant GPU synchronization points and enabling pinned/non-blocking transfers when appropriate.

## 3. v0.4.1 configuration

Use `configs/nclm_v0_4_1.json` for new experiments. The config uses the established micro-batch size 2 and accumulation 2 until a target GPU benchmark supports a change. It retains FP32 by default. Long-run intervals are set to validation every 100 optimizer steps, checkpoint every 100 steps, and a dashboard update every 10 steps.

The v0.4.0 config is intentionally unchanged and retains its prior shorter intervals for compatibility and debugging.

| Setting | v0.4.1 default | Purpose |
|---|---:|---|
| `training.batch_size_sequences` | 2 | Sequences per micro-batch |
| `training.gradient_accumulation_steps` | 2 | Micro-batches per optimizer update |
| `runtime.precision` | `fp32` | Explicitly safe numerical default |
| `runtime.pin_memory` | `true` | Pin CPU batches for CUDA copies |
| `runtime.non_blocking_transfer` | `true` | Allow asynchronous CUDA copies from pinned memory |
| `training.validation_interval_steps` | 100 | Full validation cadence |
| `checkpoint.save_every_steps` | 100 | Atomic checkpoint cadence |
| `runtime.dashboard_interval_steps` | 10 | Live dashboard cadence |
| `runtime.monitor_gpu` | `true` | Best-effort `nvidia-smi` telemetry |

All values can be overridden from the CLI. See [`CONFIGURATION_V0_4_1.md`](CONFIGURATION_V0_4_1.md).

## 4. Exact resume versus weight initialization

These workflows are intentionally separate.

### Exact resume

`--resume` restores the model, optimizer state, saved step, epoch and batch position, scheduler metadata and RNG. FP16 checkpoints also restore the scaler state. The training signature rejects changed trajectory settings such as batch size, accumulation, optimizer values or precision.

The v0.4.1 default validation cadence is 100, whereas v0.4.0's baseline config used 10. Because validation cadence is included in the legacy training signature, resuming the original v0.4.0 run exactly requires setting the original value (normally `--validation-interval-steps 10`) and matching the original batch size, accumulation, seed and optimizer settings. The new v0.4.1 checkpoint should be written to a new path; do not overwrite the source v0.4.0 file.

### Weight initialization

`--initialize-from` validates the original architecture and tokenizer, then loads model weights only. It starts a new optimizer, step counter, scheduler and RNG stream under the v0.4.1 configuration. This is not an exact continuation and may follow a different training trajectory.

## 5. Reproducible benchmark procedure

The benchmark runner is `scripts/benchmark_training.py`. It:

1. Runs disposable-model warm-up steps and excludes that run from the measured model experiment.
2. Reinitializes each experiment from the same seed.
3. Uses the same config architecture, manifest and selected split for the v0.4.0 and v0.4.1 source trees.
4. Records the batch size, accumulation, effective sequences per full update, precision, device, data fingerprint and run timing.
5. Measures end-to-end steps/s, target tokens/s, sequences/s, average wall time per optimizer step, validation duration and checkpoint-save duration.
6. Stores a structured report and JSONL logs for each experiment.

Batch-size changes are not numerically identical experiments: they alter how many examples contribute to an optimizer update. The output records effective batch size so the trajectory difference is visible. For a controlled v0.4.0/v0.4.1 comparison, use the same batch size, accumulation, precision (FP32 for the legacy baseline), seed, dataset, validation cadence, checkpoint cadence, target steps and hardware.

Example on Colab after extracting the original v0.4.0 source to `/content/nclm-v040`:

```bash
python scripts/benchmark_training.py \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --baseline-source /content/nclm-v040/NCLM_LV0_V0_4_CLEAN_PROJECT \
  --batch-sizes 2,4,8,16 \
  --gradient-accumulation-steps 1 \
  --warmup-steps 20 \
  --steps 100 \
  --validation-interval-steps 100 \
  --checkpoint-interval-steps 100 \
  --device cuda \
  --precision fp32 \
  --output-dir artifacts/benchmarks/v0_4_1_t4_fp32
```

The baseline comparison currently requires FP32 because v0.4.0 did not implement AMP. For FP16 experiments, benchmark v0.4.1 separately and record precision explicitly. Run a second benchmark with fixed settings for each batch-size/accumulation pair you want to compare. Do not infer a speedup from GPU utilization alone.

The JSON report is written to `benchmark_report.json`; each variant also receives a JSONL event log and checkpoint. Do not use the bundled `datasets/text_sample` smoke data for performance decisions.

## 6. Actual measurements in the implementation environment

The supplied archive did not include the 10,000-record TinyStories manifest/archive or the original v0.4.0 checkpoint binary. This implementation environment used PyTorch `2.10.0+cpu`, an Intel Xeon Platinum 8370C CPU with 3 logical CPUs and no `nvidia-smi`; CUDA was unavailable.

A controlled smoke comparison was run with the original source snapshot (v0.4.0) and the upgraded source (v0.4.1), same model architecture, seed, bundled smoke manifest, batch size 1, accumulation 1, two measured optimizer steps, one disposable warm-up step, one validation and one final checkpoint. These results are real but are not representative training benchmarks:

| Metric | v0.4.0 baseline | v0.4.1 | Notes |
|---|---:|---:|---|
| End-to-end steps/s | 7.62 | 6.32 | Two measured steps only |
| Target tokens/s | 503.0 | 416.9 | 132 target tokens in each run |
| Sequences/s | 7.62 | 6.32 | Two sequence windows processed in each run |
| Average wall time/step | 0.1312 s | 0.1583 s | Includes validation/checkpoint overhead |
| Validation duration | 0.0474 s | 0.0137 s | Single run; timing noise is material |
| Checkpoint-save duration | 0.1256 s | 0.1154 s | Single save per run |
| Total measured duration | 0.2624 s | 0.3166 s | Excludes disposable warm-up |
| GPU utilization / memory / temperature | unavailable | unavailable | CPU-only runtime |

Both runs produced the same final training loss (`5.601595`) and validation loss (`5.593930`) on the tiny smoke dataset. The v0.4.1 smoke result was slower in this CPU sample; **no performance improvement is claimed** from this measurement. It only verifies the comparison harness, unchanged FP32 objective on this sample, logging and checkpoint path.

The full 2/4/8/16 CPU batch sweep exceeded the execution window and was not accepted as a result. Re-run the documented sweep on the target Colab GPU with the real LV0 manifest. No Tesla T4 utilization, memory, temperature, FP16 stability or GPU throughput result is claimed here.

The captured smoke report is retained at [`experiments/benchmark_reports/v0_4_1_cpu_smoke_benchmark.json`](experiments/benchmark_reports/v0_4_1_cpu_smoke_benchmark.json).

## 7. Tests and known limits

- CPU training, accumulation, checkpoint, exact resume, weight-only loading and dashboard fallback are covered by automated tests.
- CUDA-specific tests, including FP16 AMP/GradScaler training and scaler-state resume, skip cleanly on a CPU-only host and must be run on Colab before enabling FP16 for a long run.
- GPU telemetry depends on `nvidia-smi`. Missing executable/driver permissions do not interrupt training; unavailable fields remain null.
- Pinned-memory/non-blocking performance depends on the driver, host allocator and transfer size. These features are not guaranteed to improve every workload.
- No `torch.compile` or CUDA graph path is provided.
- The original v0.4.0 checkpoint is not bundled. Retain the original binary separately and use a distinct v0.4.1 output directory.

## 8. Commands

Run the full suite:

```bash
python -m pytest -q
```

Run a brief GPU smoke test with FP32:

```bash
python -m nclm.cli train-neural \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/text_sample/manifest.jsonl \
  --device cuda --precision fp32 --max-steps 2 \
  --checkpoint artifacts/experiments/nclm_lv0_v0_4_1/checkpoints/smoke.pt \
  --save-every-steps 1 \
  --metrics artifacts/experiments/nclm_lv0_v0_4_1/metrics/smoke.json \
  --logs artifacts/experiments/nclm_lv0_v0_4_1/logs/smoke.jsonl
```

After validating FP32 on the selected CUDA runtime, FP16 can be explicitly tested with `--precision fp16`. Do not set it implicitly or assume a successful FP32 run establishes FP16 stability.
