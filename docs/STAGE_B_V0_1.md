# NCLM — Stage B v0.1: Unified Neural Core Specification

**Document type:** Architecture and implementation specification
**Status:** Design milestone completed; neural implementation has not started
**Baseline:** Stage A v0.2 remains preserved and unchanged
**Architecture rule:** One unified NCLM model, one shared neural backbone, one continuing model lineage

---

## 1. Purpose

Stage A v0.2 demonstrated a reproducible visual-recognition baseline using handcrafted image features and a nearest-centroid classifier. It is useful as a baseline, but it is not a trainable neural language model.

Stage B begins the transition to a real trainable neural model. This v0.1 release fixes the first neural-core design, tensor contracts, small prototype configuration, training objective, hardware validation rules, and acceptance tests before implementation begins.

**Stage B v0.1 does not add a neural runtime or a PyTorch dependency.** The code that creates the model, calculates gradients, trains parameters, and saves neural checkpoints belongs to the next implementation milestones.

## 2. Non-negotiable architecture rules

1. NCLM is one unified model, not separate language, vision, audio, reasoning, or intuition models.
2. The model has one shared neural backbone and one complete parameter set per accepted checkpoint.
3. Modality-specific tokenizers, input projections, and output projections are interfaces inside the same model definition. They are not independent intelligence models.
4. Text is the first active pathway in the small prototype. Image, audio, and video pathways are reserved for later integration into the same shared backbone.
5. Training updates the same model lineage. A candidate checkpoint is a temporary copy of the same architecture for evaluation, not a separate NCLM product.
6. Prediction, conversation storage, and memory writes do not silently update model weights.
7. A capability is not considered implemented because it appears in an architecture diagram. It must have working code and measurable tests.
8. Stage A remains available as a baseline and must not be rewritten as if its centroid parameters were Transformer weights.

## 3. Proposed unified model

The first research prototype is a small **decoder-only Transformer**. A decoder-only design supports causal next-token prediction and gives NCLM one shared sequence-processing core. This is a deliberately small engineering prototype, not a proposed final ChatGPT-scale model.

```text
                  NCLM INPUTS
       Text        Image       Audio       Video
        |            |           |           |
        v            v           v           v
   Byte tokens   Patch tokens  Audio tokens  Frame tokens
        |            |           |           |
   Text embedding  Integrated modality input projections
        +------------+-----------+-----------+
                         |
                         v
              Shared representation space
                         |
                         v
       +-----------------------------------------+
       |       ONE SHARED NCLM NEURAL CORE       |
       |                                         |
       |  4 causal Transformer blocks (prototype)|
       |  Shared attention and hidden states     |
       |  Shared trainable parameters            |
       +-----------------------------------------+
                         |
                         v
             Integrated output interfaces
                   |             |
                   v             v
               Text output   Audio output
                (first)       (future)
```

At the start of Stage B, only the text input and text output path is active. Future modality interfaces must map into the same hidden width and shared Transformer stack. They must be trained and saved together with that model.

### 3.1 Prototype dimensions

| Component | Initial specification | Reason |
|---|---:|---|
| Model family | Decoder-only Transformer | Causal sequence modeling |
| Tokenizer | UTF-8 byte-level, version `utf8_byte_v1` | Small, deterministic, multilingual byte coverage without a third-party tokenizer dependency |
| Vocabulary | 259 IDs | 256 byte values plus PAD, BOS, EOS |
| Hidden width | 128 | Small research prototype |
| Transformer blocks | 4 | Enough to test a real stacked neural core |
| Attention heads | 4 | 32 dimensions per head |
| Feed-forward | SwiGLU, inner width 512 | Compact gated feed-forward block |
| Position method | Rotary position embeddings (RoPE) | Position information without a learned position table |
| Normalization | RMSNorm, pre-normalization | Stable, compact Transformer block design |
| Context length | 128 tokens/bytes | Initial memory-bounded experiment |
| Text output | Linear projection tied to token embeddings | Avoid a duplicate output embedding matrix |
| Estimated parameter count | About 1.09 million | Approximate count for the dimensions and tied weights above |

The parameter estimate is a design estimate. The implementation must calculate and record the actual parameter count from the instantiated model.

### 3.2 Tensor contracts

For a batch of tokenized text:

| Tensor | Shape | Meaning |
|---|---|---|
| `input_ids` | `[batch, sequence]` | Integer token IDs in `0..258` |
| `attention_mask` | `[batch, sequence]` | 1 for real tokens, 0 for padding |
| `hidden_states` | `[batch, sequence, 128]` | Shared model representation |
| `logits` | `[batch, sequence, 259]` | Next-token scores |
| `labels` | `[batch, sequence]` | Next-token targets; padding positions excluded from loss |

The attention operation must be causal: a position cannot read future positions. Padding must not contribute to attention or the training loss. The model must validate rank, sequence length, token range, and batch dimensions and return clear errors for invalid input.

### 3.3 Token IDs

`utf8_byte_v1` maps every UTF-8 byte to its integer value from 0 through 255. The reserved IDs are:

| Token | ID |
|---|---:|
| `PAD` | 256 |
| `BOS` | 257 |
| `EOS` | 258 |

A tokenizer interface must be kept behind the model/data contract even though this first implementation uses byte IDs. Future tokenizer changes require a new tokenizer version and explicit checkpoint metadata; they must never be silently applied to an old checkpoint.

Byte-level tokenization is intentionally simple but has a trade-off: common words may require several tokens, so a 128-token context holds less linguistic content than a subword tokenizer. This prototype measures whether the neural training pipeline works; it is not expected to deliver fluent or broadly knowledgeable conversation.

## 4. Model behavior and training objective

The initial model learns autoregressive next-token prediction:

```text
Input:  [BOS] bytes("Hello")
Target: bytes("Hello") [EOS]

At each position:
  predict the next token using only the current and previous tokens
```

The initial objective is token-level cross-entropy over valid next-token targets. Padding positions are ignored. Training/validation/test partitions must be separated at the document or source-group level, not by randomly splitting overlapping fragments from the same source.

No claim of reasoning, intuition, emotion, consciousness, or general intelligence follows from a decreasing training loss. These are future capabilities to define and test separately.

## 5. Initial prototype training configuration

The companion configuration is `configs/stage_b_v0_1.json`. Its initial experimental values are:

| Setting | Initial value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | `0.0003` |
| Weight decay | `0.1` |
| Batch size | 8 sequences |
| Sequence length | 128 |
| Gradient accumulation | 4 steps |
| Gradient clipping | 1.0 |
| Warmup | 100 optimizer steps |
| Maximum steps | 1,000 prototype steps |
| Validation interval | 100 optimizer steps |
| Dropout | 0.1 |
| Seed | 20261210 |

These are starting experiment values, not proven optimal settings. They must be adjusted after measuring memory use, throughput, loss behavior, and validation results on the actual training device. Do not train on the held-out test split or use it to select hyperparameters.

### 5.1 Data requirements

Before training, create a text-data manifest containing at least:

- stable document ID and source ID;
- source location or dataset identifier;
- content hash;
- language, when known;
- license/permission basis and collection date;
- train, validation, or test assignment;
- tokenizer version and preprocessing version.

Reject empty records, malformed metadata, duplicate content across splits, and examples without an allowed data-use basis. Keep private or identifying data out of the training corpus unless there is an explicit, documented authorization and retention policy.

## 6. Modality integration contract

The first prototype activates text only. The architecture must nevertheless preserve the shared-model direction:

- **Text:** byte-token embedding into width 128; causal text output uses the tied token embedding matrix.
- **Image (future):** a learned patch projection maps image patches into width 128. It feeds the same shared Transformer blocks; it is not a separate vision model.
- **Audio input (future):** an audio representation interface maps timestamped audio frames or codec tokens into width 128 and the same shared sequence.
- **Video (future):** timestamped image-frame representations, optionally synchronized with audio, enter the same sequence context.
- **Audio output (future):** an integrated output interface is trained as part of the same model and checkpoint. A standalone speech synthesizer must not be presented as the NCLM model itself.

The exact image patch size, audio codec, streaming protocol, and modality loss weights are intentionally not frozen in v0.1. They require their own data and hardware experiments before implementation.

## 7. Checkpoint and model lineage rules

A complete future NCLM checkpoint must identify:

- unified architecture name and architecture version;
- all shared-backbone and active modality-interface weights;
- tokenizer and modality-interface versions;
- model configuration and vocabulary size;
- training step, random seed, and software versions;
- dataset-manifest identifiers and preprocessing versions;
- optimizer/scheduler state when a training run must resume;
- validation report and release decision.

The accepted model and a candidate checkpoint must use the same architecture lineage. Candidate promotion must happen only after automated tests and regression evaluations pass. Rejected candidates must not replace the accepted checkpoint. The exact serialization library and file extension are left for Stage B v0.4, after the framework and runtime are verified.

Stage A JSON checkpoints remain a separate legacy baseline format; they are not loadable as Transformer weight checkpoints.

## 8. Framework and hardware plan

The proposed implementation framework is PyTorch, subject to an installation and performance probe before it becomes a project dependency. The official PyTorch release compatibility matrix currently lists Python 3.11 through 3.15 for PyTorch 2.15, which includes Python 3.14. However, the standard installation guidance does not establish Termux/Android as a supported installation target. Python-version compatibility alone does not guarantee an Android wheel or a successful native build. See the [PyTorch release compatibility matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md#release-compatibility-matrix) and [official installation selector](https://pytorch.org/get-started/locally/).

Therefore:

1. Do not add `torch` to `requirements.txt` in v0.1.
2. In v0.2, probe the actual Termux environment before attempting a large install or source build.
3. Keep repository editing, configuration work, small data preparation, and lightweight tests on the Android device.
4. Use a supported Linux CPU/GPU machine or cloud GPU if the Android environment cannot install the backend or cannot train reliably.
5. Measure peak RAM, model size, step time, temperature/throttling, and battery/power impact before calling a device target supported.

The prototype is small by design, but even a 1.09M-parameter model is not automatically useful just because it can execute on a phone. Dataset quality and training compute determine what it can learn.

## 9. Stage B v0.1 deliverables

- This architecture and implementation specification.
- `configs/stage_b_v0_1.json`, containing the proposed prototype and training defaults.
- A clear boundary between Stage A baseline code and the future trainable neural core.
- Defined tensor, token, training, checkpoint, and modality contracts.
- A framework/hardware verification gate before adding machine-learning dependencies.

## 10. What is deliberately not implemented yet

- No Transformer model class or neural forward pass.
- No gradient/backpropagation or optimizer execution.
- No text corpus or tokenizer training pipeline.
- No training CLI or neural checkpoint writer/loader.
- No image/audio/video neural pathways.
- No live voice, autonomous reasoning loop, persistent memory, or online learning.

Those items are future implementation work, not hidden features of this design package.

## 11. Next implementation milestones

| Milestone | Deliverable | Acceptance evidence |
|---|---|---|
| B v0.2 — Neural model implementation | One model class with token embedding, shared causal Transformer blocks, and tied text output | Shape tests, causal-mask tests, gradient-flow test, parameter-count test, deterministic forward smoke test |
| B v0.3 — Training pipeline | Dataset manifest/loader, batching, next-token loss, optimizer loop, validation | Tiny synthetic corpus overfits a small batch; loss is finite; held-out validation is separate |
| B v0.4 — Checkpoints | Save/load complete model and resumable training state | Save-load parity, metadata validation, interrupted-run resume test |
| B v0.5 — Evaluation | Perplexity/loss report, generation smoke test, data and regression checks | Reproducible report, fixed evaluation corpus, limitations documented |

### B v0.2 implementation gate

Do not start large-scale training until all of these pass:

- exactly one unified model class owns all trainable components;
- the text path runs through one shared backbone;
- output logits have shape `[batch, sequence, 259]`;
- causal masking prevents future-token leakage;
- a loss backward pass produces finite gradients for expected trainable parameters;
- the model can overfit a tiny toy batch (a plumbing test, not a capability claim);
- the instantiated parameter count is recorded;
- Stage A's 24 tests still pass;
- target-device framework compatibility and memory use have been measured.

## Final rule

**One NCLM model. One shared neural core. One continuing model lineage. Many integrated capabilities.**
