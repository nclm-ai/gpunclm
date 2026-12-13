# NCLM unified neural architecture

## Architecture rule

NCLM is developed as **one continuing model lineage** (`nclm_unified`) with one shared neural backbone. Modality-specific tokenizers, input adapters, embeddings and output heads may be added inside that model, but they must not be presented as separate NCLM intelligence models.

## Current implemented model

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

## Training path (v0.3)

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
```

The trainer receives only the training split. Validation is used for monitoring. Test records are not used for gradient updates or hyperparameter selection by the v0.3 training path.

## Boundaries

- v0.1 defines architecture and contracts; a design document alone is not an implemented capability.
- v0.2 implements the text Transformer and next-token loss.
- v0.3 implements the text data/training foundation.
- v0.4 will formalize complete checkpoint persistence and reproducible recovery.
- Image input is present as a separate visual-alphabet experiment in the same source model, but joint text-image training and cross-modal understanding have not been demonstrated.
- Audio, speech, video, live interaction, persistent semantic memory, external actions and advanced reasoning are not part of the completed v0.1-v0.3 baseline.

See [`ROADMAP.md`](ROADMAP.md) for the authoritative milestone register and [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the audited source status.
