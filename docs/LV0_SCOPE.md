# NCLM Learning Version LV0 — Scope and acceptance

**Learning version:** LV0  
**Name:** Basic representations and neural processing  
**Integrated software release:** NCLM v0.4.1

LV0 is the first learning foundation. It is delivered by engineering milestones v0.1 through v0.4.1; v0.4.1 optimizes the training system without creating a new learning objective.

| LV0 objective | Implemented in | What is learned or verified | Evidence |
|---|---|---|---|
| LV0.1 — Basic representations and neural processing | v0.1 + v0.2 | Token IDs, tensor shapes, embeddings, sequence representations, forward/backward processing | Architecture and Transformer tests; synthetic smoke sequences |
| LV0.2 — Token processing, embeddings and attention | v0.2 + v0.3 | UTF-8 byte tokenization, learned token embeddings, causal attention and sequence windows | Tokenizer, causal-mask, loss and gradient tests |
| LV0.3 — Basic text patterns and next-token prediction | v0.3 + v0.4 | Language patterns through causal next-token training | Dataset manifest, training logs, validation loss, held-out test report |
| LV0.4 — Preserve representations and resume training | v0.4 + v0.4.1 | Model/optimizer/progress/scheduler/RNG persistence; optional AMP scaler restoration; execution monitoring | Checkpoint tests, exact-resume parity and performance logs |

## Important implementation facts

- Current tokenizer: `utf8_byte_v1`.
- Vocabulary: 259 IDs (UTF-8 bytes 0–255, PAD 256, BOS 257, EOS 258).
- Tokenizer is fixed and byte-based; no tokenizer vocabulary training is part of this release.
- Transformer architecture version: `0.2.0`.
- Default reference model: hidden size 128, 4 layers, 4 attention heads, 512-wide SwiGLU, context length 128, approximately 1,090,048 trainable parameters.
- Text training runtime: CPU and NVIDIA CUDA; `auto` prefers CUDA when available and otherwise uses CPU.
- FP32 is the default precision. FP16 AMP is optional and CUDA-only.
- The bundled `datasets/text_sample` corpus is a smoke test only. It is not enough to train a useful language model.

## LV0 completion evidence

1. Run all architecture, tokenizer, attention, data and training tests.
2. Prepare a sourced and license-documented language dataset with train/validation/test splits.
3. Train with a recorded v0.4.1 config and preserve checkpoints, logs and metrics.
4. Evaluate validation during development and use the held-out test split only for final reporting.
5. Verify checkpoint integrity and exact-resume behavior.
6. Archive the dataset manifest, its hashes, configuration, run logs, final checkpoint and evaluation reports.
7. Benchmark v0.4.0 against v0.4.1 on the target GPU before claiming a GPU speedup.

A lower validation loss shows improvement on the selected corpus; it does not independently prove broad language understanding. Generation quality must be reviewed separately.
