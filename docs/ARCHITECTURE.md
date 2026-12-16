# NCLM unified neural architecture

## Architecture rule

NCLM is developed as **one continuing model lineage** (`nclm_unified`) with one shared neural backbone. Modality-specific tokenizers, input adapters, embeddings and output heads may be added inside that model, but they must not be presented as separate NCLM intelligence models.

## Current implemented model — NCLM v0.4.0

The active text path is a decoder-only Transformer implemented by `NCLMUnifiedTransformer`:

```text
UTF-8 text
   |
   v
ByteTokenizer (256 byte IDs + PAD/BOS/EOS = 259 IDs)
   |
   v
Token + modality embeddings
   |
   v
Shared causal Transformer stack
   |  4 layers, hidden size 128, 4 attention heads
   |  RoPE, pre-norm RMSNorm, SwiGLU, context length 128
   v
Final normalization + tied token embedding output
   |
   v
Next-token logits -> causal cross-entropy loss
```

The default text prototype has 1,090,048 trainable parameters. The exact count is calculated from the instantiated model; it is an implementation size, not a measure of language ability.

## Training and recovery path (v0.3 + v0.4)

```text
Provenance-aware JSONL manifest
   |
   v
Path, metadata, source-group and duplicate checks
   |
   v
UTF-8 documents -> byte-token sequences
   |
   v
Document-safe context windows -> padded batches
   |
   v
NCLMUnifiedTransformer -> next-token loss
   |
   v
Gradient accumulation -> clipping -> AdamW update
   |
   +----> validation loss
   +----> metrics JSON + structured JSONL logs
   |
   v
Atomic checkpoint + SHA-256 + model/optimizer/progress/RNG metadata
   |
   v
Verified exact resume in a fresh process
```

The trainer receives only the training split. Validation is used for monitoring. Test records are not used for gradient updates or hyperparameter selection. Resume checks the exact model, tokenizer, data and training signature.

## Boundaries

- v0.1 defines architecture and contracts.
- v0.2 implements the text Transformer and next-token loss.
- v0.3 implements the text data/training foundation.
- v0.4 implements checkpoint persistence and reproducible recovery.
- The model architecture version remains `0.2.0`; the package/release version is `0.4.0`.
- The tokenizer is fixed UTF-8 byte tokenization, not a learned BPE/word vocabulary.
- The active text trainer supports CPU and NVIDIA CUDA in v0.4.0; `auto` prefers CUDA when available.
- Image input is present as a separate visual-alphabet experiment in the same source model, but joint text-image training and cross-modal understanding have not been demonstrated.
- Audio, speech, video, persistent semantic memory, external actions and advanced reasoning are not part of the completed LV0 release.

See [`ROADMAP.md`](ROADMAP.md), [`LV0_SCOPE.md`](LV0_SCOPE.md) and [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for current scope and status.
