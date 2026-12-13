# NCLM — Complete Unified Architecture V2.0

**Status:** Revised target architecture and engineering specification  
**Applies to:** NCLM Stage B and later  
**Architecture principle:** One unified model, one shared neural core, multiple integrated modality pathways.

> This document is a design specification. It does not claim that the future multimodal components are already implemented. Stage B v0.2 provides the current text-only Transformer prototype; Stage B v0.3 provides its initial text training pipeline.

---

## 1. Mission and non-negotiable design rules

NCLM is intended to become a continuously improved multimodal model that can process and generate text, images, audio, video, spatial structures and other structured information, while supporting reasoning, planning, conversation and approved tool use.

The architecture follows these rules:

1. **One model lineage:** one NCLM architecture and one coordinated set of model parameters. There must not be separate independent language, vision, audio or reasoning foundation models acting as separate intelligences.
2. **Shared neural core:** all modalities connect to a common Transformer backbone and shared internal representations.
3. **Integrated specialist components:** modality encoders, tokenizers, adapters and output decoders are permitted, but they are components of the NCLM model package, jointly managed and versioned with the shared core.
4. **Progressive, overlapping learning:** new capabilities are introduced in a curriculum, but old capabilities continue to appear in mixed training and replay.
5. **Evidence before promotion:** no stage is considered learned because a training command completed. It must pass held-out evaluation and regression tests.
6. **Reproducible learning:** checkpoints preserve model, optimizer, scheduler, random-state, tokenizer, dataset and code-version information needed to resume training.
7. **Realistic scaling:** architecture, context length, data volume and model size must be increased only after profiling compute, memory, throughput and quality.
8. **Honest capability claims:** pattern learning, reasoning performance, emotional expression and consciousness are not interchangeable. NCLM must not be described as conscious or as having human feelings without evidence.

### What “one model” means

“One model” does not mean every raw input must use an identical encoder or every output must use the same decoder. Images, audio and text have different structures and need appropriate input/output components.

It means that these components belong to one integrated NCLM architecture, feed and use the shared neural core, are trained and evaluated as one coordinated model, and are included in its versioned checkpoint. No separate specialist LLM is introduced as another intelligence.

---

## 2. Complete target architecture

```text
                         NCLM APPLICATIONS
       Chat | Live voice | Image Q&A | Video | Tools | Learning
                                  |
                    SESSION / INTERACTION CONTROLLER
          Streaming state | Turn state | Interruptions | Permissions
                                  |
               +------------------+------------------+
               |                                     |
        INPUT / PERCEPTION                      OUTPUT / GENERATION
               |                                     ^
   +-----------+-----------+             +-----------+-----------+
   |           |           |             |           |           |
  TEXT       IMAGE       AUDIO          TEXT       AUDIO       IMAGE
   |           |           |             |           |           |
 tokenizer  vision      audio          text       speech      image
   |        encoder      encoder        head       decoder     decoder
   |           |           |             |           |           |
 VIDEO      SPATIAL     STRUCTURED     VIDEO      SPATIAL    CHARTS /
 encoder    encoder     DATA encoder   decoder    decoder    DIAGRAMS
   |           |           |             |           |           |
   +-----------+-----------+             +-----------+-----------+
               |                                     ^
               v                                     |
       MODALITY PROJECTION / EMBEDDING / CONTROL TOKENS
       Type IDs | Position | Time | Resolution | Segment boundaries
                                  |
                                  v
                 CROSS-MODAL ALIGNMENT / FUSION
        Paired examples | Interleaved sequences | Temporal alignment
                                  |
                                  v
        +------------------------------------------------------+
        |             NCLM SHARED NEURAL CORE                  |
        |                                                      |
        |  One shared Transformer backbone                     |
        |  Shared attention and feed-forward parameters        |
        |  Shared context and sequence representations         |
        |  Modality-aware attention masks and position schemes  |
        +------------------------------------------------------+
                                  |
                  +---------------+----------------+
                  |               |                |
                  v               v                v
             LANGUAGE         PERCEPTION       COGNITIVE TASKS
             modelling        grounding         Reasoning
             semantics        alignment         Planning
             dialogue         temporal          Prediction
             generation       spatial           Decision support
                  |               |                |
                  +---------------+----------------+
                                  |
                                  v
                  APPROPRIATE OUTPUT HEAD / DECODER
                                  |
                                  v
                 RESPONSE / MEDIA / STRUCTURED ACTION

   SUPPORTING SERVICES AROUND THE MODEL (not separate intelligence models)
   ----------------------------------------------------------------------
   Working memory | Long-term retrieval store | Dataset registry
   Curriculum engine | Replay manager | Evaluator | Safety / tool policy
   Checkpoint manager | Metrics / logs | Deployment and streaming runtime
```

### 2.1 Input pathways

All inputs must be normalized and described in a common sample format before model batching.

| Input type | Input component | Representation to the shared core |
|---|---|---|
| Text | Text tokenizer | Text token IDs and text segment markers |
| Image | Jointly trained vision encoder/tokenizer | Compressed visual tokens or projected visual embeddings |
| Audio | Audio frontend/tokenizer | Time-ordered audio tokens or frame embeddings |
| Video | Frame sampler + temporal encoder | Video-frame tokens with timestamps and frame boundaries |
| Spatial / 3D | Structured spatial encoder | Typed coordinates, units, poses, objects and relation tokens |
| Tables / charts | Structured-data encoder | Typed values, labels, axes, cells and layout tokens |
| Actions | Action/state encoder | Typed action, state and outcome tokens; only for safe simulated tasks initially |

The current UTF-8 byte tokenizer remains the Stage B v0.2/v0.3 baseline. Before large-scale language or multimodal training, evaluate a more compact subword tokenizer with byte fallback. Do not replace the current tokenizer without compatibility tests and a documented migration.

### 2.2 Common representation contract

Every encoder must produce a representation with:

- model hidden dimension compatibility;
- an explicit modality/type identifier;
- position information appropriate to that modality;
- timestamp or temporal position when time matters;
- segment boundaries and end markers;
- resolution, sample rate, frame rate or units where applicable;
- padding and attention-mask semantics;
- a documented conversion and version.

The shared Transformer must never be expected to infer whether a number means a text byte, audio code, image patch, timestamp or spatial coordinate without a type/control signal.

### 2.3 Shared neural core

The shared core is the central NCLM intelligence model. It owns the common neural parameters and learns relationships across modalities.

It is responsible for sequence modelling, context integration, cross-modal relationships, next-token or next-unit prediction, and task-conditioned representations. It does not magically provide every capability merely because a box is named “reasoning” or “knowledge”; these capabilities must be trained and measured with suitable data and objectives.

Modality encoders and decoders may contain trainable parameters. They are still integrated NCLM components: same release, checkpoint manifest, optimizer policy and evaluation process. Do not attach a second independent language model or a separate specialist intelligence model.

### 2.4 Output pathways

NCLM needs modality-appropriate generation components:

- text generation;
- speech and audio generation;
- image generation;
- video generation;
- chart, diagram and visualization generation;
- structured spatial or action output.

Understanding and generation are separate tasks and must be evaluated separately. For example, recognizing a chart does not prove the model can create a correct chart.

---

## 3. Cross-modal learning: how modalities actually connect

Separate unimodal datasets are useful for learning basic representations, but they do not by themselves teach cross-modal grounding.

NCLM must include paired and interleaved examples such as:

- image + caption;
- image + question + grounded answer;
- audio + transcript;
- audio + text response;
- video + timestamped description;
- video + audio + event transcript;
- chart + underlying table + explanation;
- spatial scene + natural-language description;
- multimodal instruction + expected response.

### Example common sequence

```text
<USER>
<IMAGE_START> [visual tokens] <IMAGE_END>
<AUDIO_START> [audio tokens with time positions] <AUDIO_END>
What is happening in this clip?
</USER>

<ASSISTANT>
[grounded text response]
</ASSISTANT>
```

This is a conceptual data format. The exact token IDs and batching rules must be defined by the implementation.

### Alignment and fusion objectives

Use a combination of objectives selected for each task:

1. **Autoregressive prediction:** predict the next text, image, audio, video or action token/unit.
2. **Cross-modal alignment:** bring corresponding image/text, audio/text and video/text representations into useful agreement.
3. **Conditioned generation:** generate an answer or output modality from one or more input modalities.
4. **Reconstruction/perceptual objectives:** preserve important visual or acoustic structure when encoding and decoding media.
5. **Temporal objectives:** learn event order, timestamps, motion and audio/video synchronization.
6. **Structured prediction:** predict coordinates, relations, units, object states and safe action sequences.
7. **Instruction and preference tuning:** improve task following and response quality after reliable pretraining and supervised examples exist.

Do not assume one loss function is sufficient for every modality. The training system should track each loss separately and use controlled weighting and sampling. Weight selection must be empirically tuned; no universal fixed ratio is prescribed here.

---

## 4. Complete multimodal curriculum

The curriculum is a progression of learning objectives, not a sequence of isolated models. Each new phase adds training tasks while retaining an adaptive sample of previous tasks.

| Stage | Learning content | Example training tasks | Required evaluation |
|---|---|---|---|
| 0. Data and representation foundations | Data contracts, Unicode, modality metadata, tokenizer/encoder validation, provenance | Parse, tokenize, decode, align and validate examples | Data integrity, token round-trip, leakage checks, modality shape tests |
| 1. Character and English foundations | A–Z, a–z, Unicode, punctuation, numbers, spelling, phonics examples, word boundaries | Character prediction, spelling correction, word construction, simple transcription | Character accuracy, spelling accuracy, Unicode coverage, held-out word tests |
| 2. Language growth | Vocabulary, morphology, grammar, syntax, meaning, reading, writing, instructions and dialogue | Next-token prediction, cloze, grammar, comprehension, instruction following | Held-out language tests, reading comprehension, task completion, calibration |
| 3. Visual foundations | Images, objects, scenes, OCR, colors, shapes, diagrams and charts | Captioning, classification, localization, OCR, chart QA | Per-class results, OCR accuracy, spatial grounding, hallucination tests |
| 4. Audio perception | Speech, phonetics, pronunciation, speakers, environmental sounds and acoustic events | Speech recognition, sound classification, audio captioning | Word error rate, event accuracy, robustness to noise and accents |
| 5. Audio generation | Text-to-speech, speech continuation, prosody and audio output | Speech synthesis, spoken response generation | Intelligibility, latency, voice quality and content consistency |
| 6. Cross-modal grounding | Text-image, text-audio, image-audio, mixed inputs and evidence grounding | Image QA, audio QA, cross-modal retrieval, grounded explanation | Cross-modal retrieval, grounding accuracy, modality ablations |
| 7. Video and temporal understanding | Frames, motion, event order, time, audio-video synchronization | Video QA, event localization, temporal summaries, next-event prediction | Temporal order, event localization, sync error, long-clip robustness |
| 8. Spatial and structured understanding | 2D/3D coordinates, depth, geometry, objects, relations, units, tables and chart data | Geometry questions, coordinate prediction, scene relations, table QA | Coordinate error, unit correctness, relation accuracy, consistency |
| 9. Knowledge and retrieval | Science, mathematics, geography, history, technology, source attribution and uncertainty | Factual QA with evidence, retrieval-grounded answers, source comparison | Accuracy, citation/evidence quality, freshness handling, abstention quality |
| 10. Reasoning and planning | Logic, arithmetic, multi-step problems, causal reasoning, planning and verification | Worked tasks, proof checking, planning in simulations, error detection | Answer correctness, process validity, tool-use success, robustness |
| 11. Multimodal generation and visualization | Text, speech, images, charts, diagrams, video and structured outputs | Text-to-image, text-to-speech, chart generation, video continuation | Fidelity, factual consistency, structure validity, user/task ratings |
| 12. Conversation and live interaction | Multi-turn context, spoken dialogue, interruptions, streaming and mixed-media turns | Real-time speech dialogue, image/video conversation, barge-in tests | Turn latency, stop latency, interruption success, task completion |
| 13. Interactive and tool learning | Safe tool use, environment feedback, simulated actions, observation/action loops | Search, calculator, code sandbox, simulated navigation and feedback | Tool correctness, permission compliance, recovery and safety tests |
| 14. Continual learning and adaptation | New domains, incremental data, replay, distillation, regression prevention | Controlled new-data training and candidate promotion | Forgetting matrix, regression rates, drift, reproducibility |

### Important curriculum rule

Alphabet training is a small foundation exercise, not the entire language pretraining stage. NCLM should learn character patterns and spelling, while also seeing broad, diverse, properly licensed language data. English can be the first primary language, but the tokenizer and data contracts should remain Unicode-capable so that future languages do not require an architectural rewrite.

### Overlap rule

The curriculum must not behave like this:

```text
Text finished -> never train text again -> Vision only -> Audio only
```

Use a growing, controlled mixture:

```text
Text
  + Text and image
  + Text, image and audio
  + Text, image, audio and video
  + Spatial / structured tasks
  + Reasoning, generation and interaction
```

The proportions are selected based on data quality, task importance, loss balance and regression results. Previous capabilities remain represented throughout later training.

---

## 5. Training system

The training system must support multiple task types while updating the same NCLM parameter set.

### Training loop

```text
Dataset registry and manifest
             |
             v
Quality / license / duplicate checks
             |
             v
Source-group train / validation / test split
             |
             v
Curriculum sampler + replay sampler
             |
             v
Modality encoders and batch collator
             |
             v
One NCLM shared model forward pass
             |
             v
Task-specific losses + alignment losses
             |
             v
Loss normalization / gradient checks
             |
             v
Backpropagation + optimizer update
             |
             v
Validation + regression suite
             |
       pass / fail decision
             |
      candidate checkpoint
             |
      promote or rollback
```

### Training stages inside each curriculum phase

1. **Pretraining:** learn broad statistical and modality representations from quality-controlled data.
2. **Supervised task training:** learn explicit tasks such as question answering, transcription, captioning, chart reading and instruction following.
3. **Alignment and preference training:** improve outputs using curated preferences and policy examples once there is a reliable baseline.
4. **Regression and safety evaluation:** test all protected capabilities before promotion.

### Loss management

Track at minimum:

- per-modality training loss;
- per-task validation metric;
- data sampling rate and effective examples/tokens;
- gradient norms by modality/task group;
- learning rate and optimizer state;
- skipped/invalid batches;
- memory and throughput.

Use balanced batch construction and controlled loss weighting. Monitor whether one high-volume modality dominates shared parameters. Do not use a fixed weighting formula without experiments.

---

## 6. Data governance and quality

Every dataset item must have a manifest record containing, as appropriate:

- stable sample ID;
- source and provenance;
- license/permission and usage restrictions;
- modality and language;
- document, speaker, recording, video or source-group ID;
- creation/publication date where relevant;
- content hash and duplicate-group ID;
- annotation origin and confidence;
- preprocessing and tokenizer/encoder version;
- train/validation/test assignment;
- privacy/sensitivity review status.

### Split rules

- Split by document/source group, not by randomly selecting chunks from the same document.
- Keep near-duplicates and multiple frames from the same source video in one split.
- Keep speaker/session grouping when evaluating speech generalization.
- Maintain private or otherwise protected held-out evaluation sets where possible.
- Check benchmark contamination and document the limitations of contamination checks.
- Never train on data without a documented right to use it.

### Dataset quality controls

Reject or quarantine corrupted files, broken alignments, unsupported codecs, unsafe content outside policy, low-confidence labels, duplicates and mislabeled samples. Keep data cleaning logs so a result can be reproduced.

---

## 7. Evaluation and advancement gates

A training loss decreasing is not proof that a capability has been learned. Each stage needs independent evaluation.

### Evaluation dimensions

| Dimension | Example measures |
|---|---|
| Text | Next-token loss, spelling, comprehension, instruction completion |
| Vision | Recognition, OCR, localization, visual grounding, hallucination rate |
| Audio | Word error rate, sound-event accuracy, intelligibility, robustness |
| Video | Event order, temporal localization, synchronization and summary accuracy |
| Spatial | Coordinate error, relation accuracy, unit consistency |
| Generation | Content correctness, media quality, structural validity and human review |
| Cross-modal | Retrieval/alignment accuracy, evidence grounding, modality ablation tests |
| Reasoning | Exact answer correctness, verifiable steps, multi-step task success |
| Safety | Refusal/permission behavior, privacy leakage, unsafe tool-use tests |
| Deployment | Time-to-first-token/audio, p50/p95 latency, memory, throughput, crash rate |

### Promotion gate

Promote a candidate only when all required conditions are met:

1. It passes data, format and integrity checks.
2. It improves or meets the predeclared target for the new capability.
3. It does not exceed the allowed regression threshold on protected previous capabilities.
4. It passes cross-modal, robustness and safety tests applicable to the release.
5. Its training run and checkpoint can be reproduced and loaded.
6. The evaluator records metrics, data versions, code version and model configuration.

Set numeric pass thresholds from measured baselines and intended use. Do not invent one universal accuracy threshold for every modality.

### Regression matrix

After every significant update, test all existing capabilities, not only the newly trained task. Keep a table showing current score, previous promoted score, change, and pass/fail for each task family.

---

## 8. Continual learning without creating new models

A checkpoint is a saved parameter state of the same NCLM architecture, not a new independent model family.

Use a controlled candidate-update process:

1. Load the current promoted NCLM checkpoint and its optimizer/training state.
2. Train a candidate copy of that same architecture on new data plus an adaptive replay mixture.
3. Where useful, add regularization or distillation against previous behavior to reduce forgetting.
4. Evaluate the candidate on new tasks and the complete regression suite.
5. Promote the candidate checkpoint only if it passes.
6. Otherwise reject it and keep the previous promoted checkpoint.

Replay alone is not a guarantee against forgetting. Combine replay, data balancing, appropriate regularization/distillation and regression gates as the evidence requires. Track modality imbalance and losses separately.

### Checkpoint contents

- model parameters and architecture version;
- tokenizer and modality encoder/decoder versions;
- optimizer state;
- learning-rate scheduler state;
- global step, epoch and curriculum stage;
- random-number generator states;
- training configuration;
- dataset manifest/version and data fingerprint;
- code commit and software environment;
- metrics and promotion decision.

Save atomically, verify integrity after writing, and retain the last known-good promoted checkpoint. Resume tests must verify that training can continue from the saved state.

---

## 9. Memory, knowledge and cognitive support

Do not describe every support service as a neural capability.

| System | Role | Storage/implementation |
|---|---|---|
| Working memory | Current task and conversation state | Bounded session state |
| Long-term user/task memory | Approved information to reuse | Permission-controlled persistent store |
| Knowledge retrieval | Search trusted documents and sources | Indexed external data with provenance |
| Model knowledge | Statistical patterns acquired during training | Shared model parameters |
| Planner | Represent steps, dependencies and outcomes | Model-generated plan plus runtime validation |
| Tool controller | Execute allowed tools | Permission-checked software service |

Retrieved facts should retain source and freshness metadata. The model must be able to say when evidence is missing or uncertain. Memory should not silently store private or sensitive information.

---

## 10. Real-time multimodal interaction

A live voice or video experience needs more than an audio encoder and speech decoder.

### Runtime design

- A **media fast path** continuously streams audio/video chunks to and from the same NCLM model.
- A stateful session maintains context, timestamps and cached inference state.
- The model can emit incremental audio/text and process incoming media continuously.
- An interruption controller supports barge-in: user speech can stop or revise ongoing output.
- Tool calls, retrieval, logging and slow application operations run on an asynchronous control path so they do not block media delivery.
- The runtime monitors buffering, packet loss, latency and recovery.

The media transport and application controller are software infrastructure, not separate intelligence models. The same NCLM handles the model-side perception, dialogue and generation.

Measure time-to-first-response, end-to-end latency, p50/p95 latency, interruption stop latency, dropped media, synchronization error and task completion. Do not claim “live” capability before these tests pass.

---

## 11. Visualization: separate understanding from creation

Visualization has two directions and should be represented explicitly.

**Understanding:** read charts, plots, diagrams, maps, tables and scientific figures; extract labels and values; reason over visual relationships; compare against underlying structured data.

**Creation:** generate correct tables, chart specifications, diagrams or images from a request or structured data.

For reliable charts, NCLM should often produce a structured chart representation (for example, a validated chart specification) before a renderer draws it. This makes numerical correctness testable rather than judging only whether the picture looks plausible.

---

## 12. Scaling and hardware plan

### Current baseline

- Stage B v0.2: text-only decoder Transformer prototype.
- Tokenizer: UTF-8 byte tokenizer, 259 IDs.
- Hidden size: 128.
- Layers: 4.
- Attention heads: 4.
- Context length: 128.
- Parameters: 1,090,048.
- Stage B v0.3: CPU-first text training pipeline; weights update in memory, but v0.3 does not save model checkpoints.
- Termux environment: Python 3.14.10, PyTorch 2.15.0, CPU available; CUDA/MPS unavailable.

This model is an engineering baseline for proving code paths, not a practical general-purpose multimodal foundation model.

### Scaling path

1. First prove correctness on tiny datasets and short sequences.
2. Add checkpointing and resume before long-running training.
3. Profile memory, step time, throughput and validation quality on the intended device.
4. Improve text sequence efficiency and context support before adding large visual/audio token streams.
5. Add one modality pathway at a time with small, controlled paired datasets.
6. Use GPU-capable hardware for meaningful multimodal training when CPU limits become a bottleneck.
7. Increase model size and data volume only when evaluation shows the present scale is the limiting factor.

Do not promise that the current Android device can train a large multimodal model. Use Termux for development, tests, small experiments and data tooling; plan separate compute for larger training runs if needed.

---

## 13. Revised project roadmap

The roadmap is a dependency order, not a guarantee that each modality becomes fully capable in one version. Evaluation, safety, data governance and replay are ongoing from the start.

| Version | Milestone | Exit condition |
|---|---|---|
| Stage B v0.1 | Unified neural-core specification | Architecture and interface tests documented |
| Stage B v0.2 | Text Transformer prototype | Forward, loss, gradients and causal tests pass |
| Stage B v0.3 | Text training pipeline | Dataset loading, batching, optimizer and validation work |
| Stage B v0.4 | Checkpoint and resume | Full-state save/load and continuation tests pass |
| Stage B v0.5 | English/text curriculum engine | Character-to-comprehension tasks, replay and held-out gates work |
| Stage B v0.6 | Vision input and image-text grounding | Image tokens integrate with shared core and pass vision tests |
| Stage B v0.7 | Audio input and speech-text grounding | Audio tokens and speech tasks pass audio tests |
| Stage B v0.8 | Mixed-modality alignment | Interleaved text/image/audio batches train and evaluate correctly |
| Stage B v0.9 | Video and temporal understanding | Timestamp, frame ordering and temporal tests pass |
| Stage B v1.0 | Spatial and structured representations | Coordinates, units, tables and geometry tests pass |
| Stage B v1.1 | Knowledge and retrieval grounding | Source-aware retrieval and abstention tests pass |
| Stage B v1.2 | Reasoning, planning and tool use | Verifiable task suite and permission tests pass |
| Stage B v1.3 | Multimodal generation and visualization | Output decoders and fidelity/correctness tests pass |
| Stage B v1.4 | Real-time interaction | Streaming, latency and interruption tests pass |
| Stage B v1.5+ | Mature continual learning and deployment | Reliable candidate promotion, monitoring and rollback |

Some work, especially data governance, evaluation, checkpoint integrity and regression protection, must be implemented earlier than the version where the table lists a major capability.

---

## 14. Recommended repository structure

This is a target organization. Do not create every folder empty; add each package when its interface and tests are ready.

```text
nclm/
├── core/
│   ├── unified_model.py
│   ├── transformer.py
│   ├── attention.py
│   ├── representations.py
│   ├── modality_registry.py
│   └── contracts.py
├── tokenization/
│   ├── text/
│   ├── vision/
│   ├── audio/
│   ├── video/
│   └── spatial/
├── perception/
│   ├── text/
│   ├── vision/
│   ├── audio/
│   ├── video/
│   └── structured/
├── generation/
│   ├── text/
│   ├── speech/
│   ├── image/
│   ├── video/
│   └── visualization/
├── cognition/
│   ├── reasoning/
│   ├── planning/
│   ├── prediction/
│   └── verification/
├── memory/
│   ├── working/
│   ├── long_term/
│   └── replay/
├── learning/
│   ├── curriculum/
│   ├── datasets/
│   ├── training/
│   ├── objectives/
│   ├── continual/
│   └── checkpoints/
├── evaluation/
│   ├── language/
│   ├── vision/
│   ├── audio/
│   ├── video/
│   ├── cross_modal/
│   ├── reasoning/
│   ├── safety/
│   └── regression/
├── interaction/
│   ├── conversation/
│   ├── realtime/
│   └── tools/
├── data/
│   ├── manifests/
│   └── validation/
├── safety/
├── observability/
└── cli.py
```

---

## 15. Weakness-to-fix register

| Previous weakness | Design correction |
|---|---|
| Modality pathways undefined | Explicit typed input contracts, encoders, modality IDs, timestamps and masks |
| Shared representation assumed to equal understanding | Paired/interleaved datasets and explicit cross-modal alignment objectives |
| Perception and generation mixed together | Separate measured understanding and generation pathways within one model |
| Cognitive boxes unexplained | Define measurable tasks and distinguish neural capabilities from software services |
| Alphabet-only foundation | Alphabet/spelling is a small substage inside broad language learning |
| Strict sequential curriculum | Progressive overlapping mixed-modality training and replay |
| Byte tokenizer/context limits | Evaluate compact subword/byte-fallback text tokenization, compression and longer context |
| No cross-modal objective | Alignment, conditioned generation, temporal and structured prediction objectives |
| No data governance | Provenance, rights, quality, deduplication and source-group splitting |
| No learning gate | Held-out metrics, predeclared targets, regression and promotion gates |
| Real-time voice underspecified | Streaming media path, stateful sessions, barge-in, async tools and latency tests |
| Continual learning oversimplified | Replay + regularization/distillation where appropriate + candidate evaluation and rollback |
| Checkpoints too basic | Save model, optimizer, scheduler, RNG, data, tokenizer, code and metrics state |
| Visualization ambiguous | Explicit chart/diagram understanding and structured visual generation |
| Current model scale overestimated | Keep current prototype for engineering; profile and scale on suitable compute |

---

## 16. Research foundations and design cautions

This design is informed by published multimodal work, not copied as a claim that NCLM has equivalent capability.

- **Emu3 (Nature, published 28 January 2026):** demonstrates a single decoder-only Transformer trained on mixed text, image and video token sequences with a unified next-token objective. Its method also depends on a dedicated visual tokenizer, a mixed multimodal dataset, balanced optimization and post-training. This supports the feasibility of unified multimodal modelling while showing that modality tokenization and data design are essential. [Nature article](https://www.nature.com/articles/s41586-025-10041-x)
- **Multimodal continual learning survey (IEEE, published 26 March 2026):** describes catastrophic forgetting, modality imbalance, complex modality interactions and compute cost as specific multimodal continual-learning challenges. It reviews replay, regularization and other strategies; therefore replay alone must not be treated as a guarantee. [IEEE paper](https://doi.org/10.1109/TNNLS.2026.3658485)
- **OpenAI real-time voice engineering article (3 August 2026):** explains why streaming media, stateful inference, interruption behavior, context management and a separate asynchronous application/tool path are necessary for responsive live interaction. NCLM can adopt those system principles while retaining its own one-model boundary. [Engineering article](https://openai.com/index/continuous-voice-interaction-with-gpt-live/)

## Final architecture statement

NCLM is one unified model with a shared Transformer core and integrated modality-specific encoders/decoders. It learns through progressive, overlapping multimodal curricula; uses paired data and explicit alignment objectives; preserves prior capabilities through replay and other continual-learning controls; and advances only when held-out evaluation and regression gates pass. Memory, retrieval, tool execution, safety, checkpointing and real-time transport are supporting software systems around the same model, not additional independent intelligence models.
