# v0.1 — Unified neural architecture

**Status:** Complete (architecture specification).

## Deliverable

Define NCLM as one continuing trainable model lineage, `nclm_unified`, with one shared neural backbone. Text is the first active pathway. Future modality-specific interfaces must feed the same shared representation/backbone and be versioned as part of the same model.

## Contracts

- Decoder-only causal sequence model for the initial prototype.
- UTF-8 byte-token interface with vocabulary size 259: 0–255 for bytes, PAD 256, BOS 257, EOS 258.
- Prototype hidden width 128, four layers, four heads, head dimension 32, feed-forward width 512 and context length 128.
- Causal attention and exclusion of padding targets from loss.
- Architecture, tokenizer, data and training metadata must be explicit.
- Prediction, logging and memory writes must not silently update model weights.

## Acceptance evidence

- One-model/one-backbone invariants are stated and represented in the configuration.
- Tensor shapes, token IDs, modality boundaries and training objective are specified.
- The implementation gate for v0.2 is documented.

This milestone is an architecture/contract milestone. It does not claim that text training, checkpoint recovery or multimodal learning existed at v0.1.
