# NCLM — Stage B v0.5: Evaluation, Perplexity and Text Generation

**Status:** Implemented; target-device Termux validation required.  
**Model lineage:** `nclm_unified`  
**Architecture version:** `0.2.0` (unchanged)  
**Parameter count:** 1,090,048 with the default configuration  
**Active modality:** Text only

## 1. Purpose

Stage B v0.5 adds two ways to inspect the existing trained model:

1. Evaluate next-token prediction on validation or held-out test documents.
2. Generate text continuations from saved checkpoint weights.

It does not create another model, alter the Transformer architecture, or add image/audio/video pathways. It does not claim that the small prototype has useful general language or conversation ability.

## 2. Evaluation and perplexity

The `evaluate-neural` command loads the checkpoint weights through the integrity-checked NCLM checkpoint reader, tokenizes the selected manifest split, and calculates:

- Average next-token cross-entropy loss.
- Perplexity (`exp(average cross-entropy)`).
- Number of target tokens.
- Number of sequence windows.

The test split is never passed to the training loop. Use it only for final held-out evaluation. Perplexity depends strongly on the corpus, tokenizer, preprocessing and evaluation protocol; compare runs only on the same held-out corpus and tokenizer.

Example:

```bash
python -m nclm.cli evaluate-neural \
  --checkpoint artifacts/checkpoints/nclm_unified_latest.pt \
  --manifest datasets/text_sample/manifest.jsonl \
  --split test \
  --report artifacts/evaluations/stage_b_v0_5_test_metrics.json
```

Use `--split validation` for development checks. Do not tune training choices repeatedly against the test split.

## 3. Text generation

The `generate-text` command restores model weights from an integrity-checked checkpoint and performs autoregressive next-token generation.

Greedy decoding (deterministic):

```bash
python -m nclm.cli generate-text \
  --checkpoint artifacts/checkpoints/nclm_unified_latest.pt \
  --prompt "NCLM is" \
  --max-new-tokens 40
```

Sampling:

```bash
python -m nclm.cli generate-text \
  --checkpoint artifacts/checkpoints/nclm_unified_latest.pt \
  --prompt "Learning begins with" \
  --max-new-tokens 60 \
  --temperature 0.8 \
  --top-k 40 \
  --seed 123
```

`temperature=0` selects greedy decoding. Positive temperature enables sampling; `top-k` optionally restricts the candidate set. EOS stops generation. PAD and BOS are suppressed. The prompt is truncated to the model's configured context length if necessary.

Generation is a software capability, not proof of language competence. The sample corpus and approximately 1.09M-parameter model are far too small to imply ChatGPT-level answers. Random or repetitive output is expected until substantially better data, tokenization, model capacity and training are developed.

## 4. Continue training

The v0.5 config preserves the v0.4 model and optimization settings. Existing compatible v0.4 checkpoints can therefore be used to continue the same model lineage:

```bash
python -m nclm.cli train-neural \\
  --config configs/stage_b_v0_5.json \\
  --resume artifacts/checkpoints/nclm_unified_latest.pt \\
  --max-steps 20
```

`--max-steps` is the target total optimizer step. Keep the same dataset manifest and training settings when resuming.

## 5. Commands and reports

| Command | Purpose |
|---|---|
| `evaluate-neural` | Validation or held-out test evaluation |
| `generate-text` | Generate a continuation from checkpoint weights |
| `checkpoint-info` | Verify checkpoint integrity and inspect metadata |
| `train-neural` | Continue training the same model lineage |

Default report: `artifacts/evaluations/stage_b_v0_5_test_metrics.json`.

Example report fields include `average_cross_entropy_loss`, `perplexity`, `target_tokens`, `sequence_windows`, checkpoint step and integrity digest, and manifest digest.

## 6. Checkpoint loading

Inference does not need to create an optimizer. `load_model_weights` uses the same integrity envelope and restricted `weights_only=True` decoding as v0.4, validates the exact model and tokenizer configuration, then restores the saved model state. Only load NCLM checkpoint files from trusted sources.

## 7. Verification

Run:

```bash
python scripts/check_neural_backend.py
python -m pytest -q
```

Tests cover safe model-only checkpoint loading, exact parameter restoration, deterministic greedy generation, invalid generation settings, held-out test evaluation, and rejection of training-split evaluation.

## 8. Boundaries

Not implemented in v0.5:

- Large-scale English pretraining or a comprehensive alphabet-to-conversation curriculum.
- A high-quality chatbot or guaranteed coherent text generation.
- Image, audio, speech, video or spatial neural pathways.
- Cross-modal alignment.
- Persistent semantic memory, autonomous learning or real-time voice.
- Human-like intuition, wisdom, consciousness or emotions.

Those remain future research and engineering milestones. All future capabilities must remain integrated into the same unified model lineage rather than becoming independent intelligence models.
