# NCLM v0.4.1 benchmark protocol

## Purpose

Measure useful training throughput under the original v0.4.0 training path and the upgraded v0.4.1 path. This procedure is designed to avoid claiming a speedup from a single GPU-utilization snapshot.

## Required controlled variables

Use the same hardware, PyTorch build, CUDA driver/runtime, model configuration, tokenizer, dataset manifest/fingerprint, train/validation/test split, sequence context, random seed, optimizer values, target optimizer steps, validation cadence and checkpoint cadence.

For the v0.4.0/v0.4.1 comparison, precision must be FP32 because v0.4.0 had no mixed-precision option. FP16 is evaluated as a separate v0.4.1 experiment. Each batch-size/accumulation pair is a separate configuration; changing the effective batch changes the training trajectory and should not be represented as the same experiment.

## Run the benchmark

Extract the original v0.4.0 source ZIP in a separate directory without modifying it. Keep the v0.4.1 project in its own directory. Restore the same real LV0 TinyStories manifest for both runs.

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

The runner warms up using a disposable model, then initializes a fresh measured model from the same seed for each variant. It fails if the v0.4.0 and v0.4.1 raw architecture JSON differs. It logs the effective sequence batch, data fingerprint, warm-up duration, total measured wall duration, optimizer step count, target-token/sequence throughput, average wall time per optimizer step, validation wall time, checkpoint-save wall time, final losses and available GPU telemetry.

The output directory contains one checkpoint and JSONL log per variant plus `benchmark_report.json`. Use a new output directory for each benchmark; the runner does not overwrite existing checkpoint files.

## Optional v0.4.1 FP16 benchmark

Run separately without `--baseline-source`:

```bash
python scripts/benchmark_training.py \
  --config configs/nclm_v0_4_1.json \
  --manifest datasets/lv0_tinystories/manifest.jsonl \
  --batch-sizes 2,4,8 \
  --gradient-accumulation-steps 1 \
  --warmup-steps 20 --steps 100 \
  --validation-interval-steps 100 --checkpoint-interval-steps 100 \
  --device cuda --precision fp16 \
  --output-dir artifacts/benchmarks/v0_4_1_t4_fp16
```

Review the run log for non-finite loss, non-finite gradients and `neural_optimizer_step_skipped` AMP overflow events. Verify a fresh-process resume from the saved FP16 checkpoint. FP16 training must not be enabled implicitly.

## Metrics and interpretation

| Metric | Source | Interpretation |
|---|---|---|
| Optimizer steps/s | Successful optimizer-step count / measured wall time | Main end-to-end training throughput |
| Target tokens/s | Non-padding next-token targets / measured wall time | Tokens on which the next-token loss is computed |
| Sequences/s | Sequence windows processed / measured wall time | Includes partial final micro-batches |
| Average wall step time | Measured wall time / successful optimizer steps | Includes cadence overhead amortized over steps |
| Validation time | Timed complete validation calls | Full validation split; no sample-size reduction |
| Checkpoint time | Timed atomic checkpoint writes | Includes state transfer/serialization, integrity hash and disk write |
| GPU utilization/memory/temperature | Dashboard `nvidia-smi` snapshots | Snapshot data only; use `nvidia-smi dmon` for a time series |
| Total benchmark duration | Full measured run wall time | Excludes the disposable warm-up run |

When comparing batch sizes, keep in mind that the micro-batch is not necessarily the optimizer batch. Effective sequences per optimizer update are `batch_size_sequences * gradient_accumulation_steps`, subject to a partial final group at an epoch boundary. Larger batch sizes may require more GPU memory and can change gradient statistics.

Do not claim improvement if a result is faster only because it performed less validation, saved fewer checkpoints, processed fewer tokens or used different hardware. Report all relevant configuration fields beside each result.

## Implementation-host smoke result

A two-step CPU-only smoke comparison is captured in [`benchmark_reports/v0_4_1_cpu_smoke_benchmark.json`](benchmark_reports/v0_4_1_cpu_smoke_benchmark.json). It used the bundled smoke manifest (3 training windows, 2 validation windows), batch size 1, accumulation 1, one disposable warm-up step and one checkpoint save. On the tested CPU-only environment, v0.4.1 was slower in that small sample; no speedup is claimed. It verifies the benchmark runner's baseline/new-source path and the shared FP32 objective only.

A larger 2/4/8/16 CPU batch sweep was attempted in the constrained implementation environment and exceeded the tool's execution window before all variants completed. Partial files were not used in the report. Run the full sweep on the intended Colab GPU with the full LV0 dataset.

## Report template for target Colab hardware

Copy actual values from each generated `benchmark_report.json`; do not fill unavailable telemetry with zero. Add the Colab GPU model, PyTorch version, CUDA version, manifest SHA-256, and run ID.

| Metric | v0.4.0 | v0.4.1 FP32 | v0.4.1 FP16 |
|---|---:|---:|---:|
| Steps/s | pending | pending | pending |
| Target tokens/s | pending | pending | pending |
| Sequences/s | pending | pending | pending |
| Average wall step time | pending | pending | pending |
| Validation duration | pending | pending | pending |
| Checkpoint duration | pending | pending | pending |
| GPU utilization | pending | pending | pending |
| GPU memory used / total | pending | pending | pending |
| GPU temperature | pending | pending | pending |
| Total benchmark duration | pending | pending | pending |
