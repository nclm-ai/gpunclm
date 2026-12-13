# NCLM — Stage B v0.2: Unified Neural Model Implementation

**Status:** Text-first Transformer model implementation completed
**Architecture lineage:** `nclm_unified`
**Baseline:** Stage A v0.2 and the Stage B v0.1 specification are preserved
**Important boundary:** This milestone implements the neural forward pass and next-token loss helper. It does not yet implement a training loop, checkpoint system, generation runtime, or multimodal encoders.

**Historical note:** This document records the v0.2 milestone boundary. Stage B v0.3 subsequently added provenance-aware text loading, batching, AdamW training, gradient accumulation/clipping, validation loss, and run metrics. See [`STAGE_B_V0_3.md`](STAGE_B_V0_3.md) for the current training-pipeline implementation and its checkpoint limitations.

---

## 1. What changed in v0.2

Stage B v0.1 specified a compact decoder-only Transformer. Stage B v0.2 implements that design in PyTorch:

- `NCLMUnifiedTransformer`: one model class owning all text and shared-backbone parameters.
- Token and modality embeddings.
- Four configurable pre-normalized Transformer blocks (four in the default prototype).
- Causal multi-head self-attention with RoPE.
- RMSNorm.
- SwiGLU feed-forward layers.
- Final RMSNorm.
- Tied text input/output embeddings.
- `next_token_loss`: shifted causal cross-entropy that ignores padded targets.
- `ByteTokenizer`: deterministic UTF-8 byte IDs and BOS/PAD/EOS handling.
- Runtime probe for PyTorch availability.

The model has one shared Transformer stack. Modality embedding IDs are reserved, but this version has **text bytes only**. It does not contain image, audio, or video encoders.

## 2. Architecture

```text
UTF-8 text
    |
    v
ByteTokenizer (IDs 0..255, BOS=257, EOS=258, PAD=256)
    |
    v
Token embedding + text modality embedding
    |
    v
+------------------------------------------+
|          ONE NCLM UNIFIED MODEL          |
|                                          |
|  RMSNorm -> Causal Attention + RoPE      |
|  Residual                                 |
|  RMSNorm -> SwiGLU                       |
|  Residual                                 |
|                 x 4 blocks               |
|                                          |
|  Final RMSNorm                           |
+------------------------------------------+
    |
    v
Tied token-embedding output projection
    |
    v
Next-token logits [batch, sequence, 259]
```

There is no separate language model, reasoning model, or vision model in this implementation. `NCLMUnifiedTransformer` owns the complete trainable parameter set for this text prototype.

## 3. Default dimensions

| Component | Default |
|---|---:|
| Vocabulary | 259 |
| Hidden size | 128 |
| Transformer blocks | 4 |
| Attention heads | 4 |
| Head dimension | 32 |
| SwiGLU inner size | 512 |
| Context length | 128 |
| Modality embedding slots | 4 |
| Dropout | 0.1 |
| Position encoding | RoPE |
| Normalization | Pre-norm RMSNorm |
| Attention | Causal self-attention |
| Estimated/verified parameter count | 1,090,048 |

The parameter count is calculated from the instantiated model's unique trainable parameters. It is not a model-quality metric.

## 4. Tensor contract

Input:
- `input_ids`: `torch.long`, shape `[batch, sequence]`, token IDs from 0 to 258.
- `attention_mask`: optional boolean or 0/1 tensor with the same shape; 1 means a real token.
- `modality_ids`: optional `torch.long` tensor of the same shape; 0 is text. Other IDs are reserved slots only.

Output:
- `logits`: shape `[batch, sequence, 259]`.
- Position `t` predicts the token at position `t+1`.
- The causal mask prevents a position from attending to future positions.
- Padding keys and padded loss targets are excluded.
- Sequences with no real tokens, invalid IDs, incorrect ranks, or lengths above the configured context are rejected.

The attention mask does not turn raw image, audio, or video data into tokens. Those encoders are future work.

## 5. Source files

| File | Responsibility |
|---|---|
| `nclm/neural/transformer.py` | Config, RMSNorm, RoPE, attention, SwiGLU, Transformer block, unified model, next-token loss |
| `nclm/neural/tokenizer.py` | UTF-8 byte tokenizer and special token IDs |
| `configs/stage_b_v0_2.json` | Machine-readable implementation configuration |
| `tests/test_stage_b_v0_2_model.py` | Forward, shape, mask, loss, gradient, tokenizer, and parameter-count tests |
| `scripts/check_neural_backend.py` | Checks whether PyTorch can import and execute a small CPU tensor operation |

The older `nclm/neural/classifier.py` remains the Stage A nearest-centroid visual baseline. It is not replaced by or converted into the Transformer.

## 6. Installation and backend verification

PyTorch is an optional dependency so that the Stage A baseline remains installable without it.

On a supported Python platform:

```bash
python -m pip install -e ".[neural,dev]"
python scripts/check_neural_backend.py
```

Run the tests:

```bash
python -m pytest -q
```

The model implementation was tested in the build environment with PyTorch 2.10.0 CPU. This does **not** establish compatibility with the user's Termux/Android environment.

The official PyTorch installation selector documents standard Linux, macOS, and Windows installation paths; Termux is not listed as a standard target. Android deployment has a separate mobile inference direction, and the older PyTorch Mobile project is no longer actively supported. Do not assume the normal desktop wheel can be installed in Termux. Check the current [PyTorch installation guide](https://docs.pytorch.org/get-started/) and [additional platforms guide](https://docs.pytorch.org/get-started/additional-platforms/).

If the backend probe reports that PyTorch is missing or fails, do not run a large source build on the phone as the next step. Keep code editing and Stage A tests on Termux and use a supported Linux CPU/GPU environment for the neural prototype until an Android-compatible backend is confirmed.

## 7. Run a neural forward-pass smoke test

After PyTorch is installed and the backend probe passes:

```bash
python - <<'PY'
import torch
from nclm.neural.tokenizer import ByteTokenizer
from nclm.neural.transformer import (
    NCLMUnifiedTransformer,
    TransformerConfig,
    next_token_loss,
)

tokenizer = ByteTokenizer()
tokens = tokenizer.encode("Hello NCLM")
input_ids = torch.tensor([tokens], dtype=torch.long)

model = NCLMUnifiedTransformer(TransformerConfig())
logits = model(input_ids)
loss = next_token_loss(logits, input_ids)

print("Logits shape:", tuple(logits.shape))
print("Parameter count:", model.parameter_count)
print("Initial loss:", float(loss.detach()))
print("Lineage:", model.config_dict()["model_lineage"])
PY
```

This demonstrates model construction, a forward pass, and loss calculation. It does not mean the model has learned language. Randomly initialized weights produce arbitrary predictions until trained.

## 8. Verification completed

The Stage B v0.2 test module checks:

- UTF-8 byte tokenization and Unicode round-trip.
- Stage B v0.1/v0.2 configuration loading.
- Exact prototype parameter count.
- Logit dimensions and finiteness.
- Causal masking: changing a future token cannot change earlier logits.
- Padding mask behavior.
- Next-token loss with padded targets ignored.
- Backpropagation and finite gradients in the embedding, attention, and feed-forward layers.
- Invalid tensor shapes, context lengths, token IDs, and modality IDs.
- Deterministic evaluation-mode output.

The full project test suite must also keep every Stage A and Stage B v0.1 test passing. If PyTorch is unavailable in the target environment, PyTorch-specific tests are skipped by pytest; such a run does not validate the neural forward pass on that target.

## 9. Not implemented in v0.2

- Training loop, optimizer scheduling, gradient accumulation, or data-loader pipeline.
- Provenance-aware text corpus ingestion and train/validation/test splitting.
- Neural checkpoint save/load and training resume.
- Text generation, sampling, or a chat runtime.
- Image, audio, or video encoders and output heads.
- Streaming voice, real-time interruption, persistent memory, or online weight updates.

No reasoning, intuition, feelings, consciousness, or general intelligence is established by implementing this Transformer architecture.

## 10. Stage B v0.3 follow-through

The v0.3 training pipeline is now implemented around this exact model:

1. Document-level source manifest and duplicate checks.
2. Text dataset loader with train/validation separation.
3. Context windows, batching and padding masks.
4. AdamW optimizer, gradient clipping, and gradient accumulation.
5. Validation loss and CPU training smoke tests.
6. Training metrics, JSONL logs and reproducible run metadata.

Model and optimizer checkpoint save/load and resume remain Stage B v0.4 work. The model architecture and single unified model lineage remain stable.
