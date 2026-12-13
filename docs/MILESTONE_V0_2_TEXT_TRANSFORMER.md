# v0.2 — Text Transformer

**Status:** Complete (implementation and automated tests).

## Deliverable

Implement the v0.1 text-first architecture as `NCLMUnifiedTransformer` using PyTorch. The model uses UTF-8 byte tokens, token and modality embeddings, a causal Transformer stack, RoPE, pre-normalized RMSNorm, SwiGLU feed-forward blocks and tied text input/output embeddings.

## Recorded default configuration

| Setting | Value |
|---|---:|
| Vocabulary | 259 IDs |
| Hidden size | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Head dimension | 32 |
| SwiGLU inner width | 512 |
| Context length | 128 |
| Dropout | 0.1 |
| Architecture version | `0.2.0` |
| Model lineage | `nclm_unified` |
| Trainable parameters | 1,090,048 |

## Acceptance evidence

- Deterministic byte tokenization and Unicode round-trip.
- Correct logits shape `[batch, sequence, 259]`.
- Causal masking prevents future-token leakage.
- Padding is excluded from attention/loss as specified.
- Next-token loss is finite and backpropagates finite gradients.
- Instantiated parameter count matches the recorded count.

## Boundary

This is a text Transformer implementation milestone, not a trained language capability. Randomly initialized weights do not demonstrate language understanding. Data ingestion and optimizer training are delivered in v0.3.
