> **Reference status:** This is a proposed target-architecture document retained for design continuity. Its historical "current implementation" and roadmap statements are not authoritative for the cleaned repository. Use `../ROADMAP.md` and `../PROJECT_STATUS.md` for current software status.

# NCLM — Unified Architecture v8.1

**Document type:** Architecture and engineering specification  
**Status:** Proposed target architecture; not yet implemented as a complete system  
**Design rule:** One unified NCLM model, continuously developed through controlled training  
**Current implementation:** Stage A v0.2 is a versioned synthetic-image nearest-centroid baseline (v1 and v2 handcrafted features), not a neural language model or the unified multimodal model.

---

## Document purpose

This document defines how NCLM should be built, trained, evaluated, and improved. It replaces the earlier high-level diagrams with explicit system boundaries, model responsibilities, real-time voice behavior, training controls, memory rules, evaluation criteria, and implementation milestones.

The goal is a single multimodal cognitive language model that can communicate through text and real-time voice, understand supported visual inputs, reason about problems, use approved memory and tools, and make carefully evaluated decisions.

## 1. Design principles

These rules are mandatory throughout NCLM development.

1. **One unified model:** NCLM has one integrated trainable model architecture and one complete set of model parameters for a given accepted checkpoint. Do not create independent NCLM models for voice, vision, language, reasoning, intuition, or wisdom.
2. **Integrated pathways are allowed:** Audio, text, image, and video may need different input projections, tokenizers/codecs, or output heads. They are modules inside the same model, trained, versioned, saved, and released together.
3. **One model lineage:** Training updates the existing model architecture and its parameters. Checkpoints are saved states of that model, not unrelated successor models.
4. **Live interaction is real-time:** Voice is a continuous, two-way streaming experience. It is not limited to recording one utterance, transcribing it, generating text, and synthesizing speech afterward.
5. **Memory is not training:** Storing or retrieving a conversation does not automatically change model weights. Weight updates happen only through an approved training process.
6. **Capabilities must be measured:** A module name does not prove intelligence, reasoning, intuition, wisdom, or safety. Each capability needs tests and evidence.
7. **Safety and permission boundaries apply everywhere:** Microphone, camera, memory, external tools, data use, and consequential actions require explicit policies.
8. **Implementation status must be honest:** Planned architecture must never be described as working software before it is implemented and tested.

## 2. Before and after this architecture upgrade

| Earlier design weakness | v8.1 correction |
|---|---|
| One model was a principle, but the neural structure was vague. | Defines modality pathways, shared backbone, shared representations, and integrated output pathways. |
| Live Voice was described as a simple audio pipeline. | Defines full-duplex streaming, timestamps, turn management, barge-in, cancellation, synchronization, recovery, and latency metrics. |
| Training was shown as a simple `train -> updated model` loop. | Defines data governance, batch construction, objectives, optimization, replay, candidate checkpoints, release gates, promotion, and rollback. |
| Wisdom was a label without a method. | Defines a decision protocol and evaluation rubric for evidence, consequences, risk, uncertainty, fairness, and abstention. |
| Memory types were listed without controls. | Separates session state, episodic memory, semantic knowledge, and parametric memory, with permission and correction rules. |
| Evaluation was generic. | Specifies capability-specific metrics and regression gates. |
| Stage A and the future model could be confused. | Explicitly preserves Stage A as a baseline and identifies the future neural core as not yet implemented. |

## 3. Complete system architecture

```text
                      HUMAN / ENVIRONMENT
                               |
         Text | Live Voice | Images | Video | Files | Sensors
                               |
                               v
+------------------------------------------------------------------+
| A. INTERACTION AND REAL-TIME RUNTIME                             |
| Device I/O | Sessions | Streaming | Timestamps | Turn management  |
| Buffering | Synchronization | Barge-in | Cancellation | Recovery  |
+------------------------------------------------------------------+
                               |
                               v
+------------------------------------------------------------------+
| B. INPUT ADAPTERS AND REPRESENTATION                              |
| Audio frames/tokens | Text tokens | Image patches | Video frames  |
| Document parsing | Validation | Format normalization             |
| Adapters prepare inputs; they are not separate NCLM brains.      |
+------------------------------------------------------------------+
                               |
                               v
+==================================================================+
||                      ONE UNIFIED NCLM                          ||
||                                                                  ||
||  Integrated trainable input pathways                            ||
||   Audio | Text | Image | Video | Other supported modalities      ||
||                             |                                    ||
||                  Shared multimodal representation                ||
||                             |                                    ||
||               Shared neural backbone and attention                ||
||                             |                                    ||
||               Integrated learned capabilities                   ||
||  Understanding | Pattern learning | Prediction | Language       ||
||  Audio perception | Visual understanding | Reasoning behavior    ||
||  Planning | Decision behavior | Wisdom-oriented judgment          ||
||                             |                                    ||
||              Integrated trainable output pathways                ||
||                  Text tokens | Audio tokens                       ||
||                                                                  ||
||  All trainable model parts are saved in one complete checkpoint. ||
+==================================================================+
                               |
                               v
+------------------------------------------------------------------+
| C. KNOWLEDGE, MEMORY, TOOLS, AND CONTROL                          |
| Session state | Permissioned memory | Knowledge retrieval         |
| Source verification | Tool routing | Safety | Action permissions  |
| These are supporting systems, not additional NCLM intelligence.  |
+------------------------------------------------------------------+
                               |
                               v
+------------------------------------------------------------------+
| D. OUTPUT AND DELIVERY                                            |
| Streamed speech | Text | Structured/visual outputs | Actions      |
| Playback synchronization | Output filtering | UI                 |
+------------------------------------------------------------------+
                               |
                               v
                             HUMAN

E. LEARNING AND EVALUATION (controlled training/release process)
Data governance -> training -> candidate checkpoint -> evaluation
-> promote OR reject/rollback -> continue the same model lineage
```

### System responsibilities

| System | Responsibility | Is it the NCLM model? |
|---|---|---|
| A. Interaction/runtime | Microphone, speaker, sessions, streaming, timing, interruption, device/network recovery | No; application/runtime infrastructure |
| B. Input adapters | Convert and validate raw input formats | No; adapters and data preparation |
| Unified NCLM | Learn representations, understand context, reason, generate responses | **Yes; the one trainable intelligence model** |
| C. Knowledge and control | Store/retrieve permitted information, verify sources, route tools, enforce permissions | No; supporting systems |
| D. Output/delivery | Present generated text/audio and authorized outputs | No; application/output infrastructure |
| E. Learning/evaluation | Train, test, version, promote, or reject model checkpoints | No; model development infrastructure |

## 4. Unified neural core

### 4.1 Target model design

The target is **one multimodal sequence model**. A practical research direction is a shared Transformer-style neural backbone with trainable modality interfaces integrated into the same model definition.

```text
Audio input interface ----+
Text input interface ------+
Image input interface -----+--> Shared representation
Video input interface ----+          |
                                      v
                            Shared neural backbone
                            Shared attention/context
                                      |
                         Integrated learned capabilities
                                      |
                     +----------------+----------------+
                     |                                 |
                Text output                      Audio output
```

### 4.2 Integrated components

1. **Audio input pathway:** represents incoming audio frames or audio-codec tokens in a form the shared model can process.
2. **Text input pathway:** represents text tokens in the same shared context system.
3. **Image input pathway:** represents image patches or visual tokens.
4. **Video input pathway:** represents timestamped visual frames and, when available, synchronized audio.
5. **Shared backbone:** processes mixed modality sequences using shared attention, context, and trainable parameters.
6. **Text output pathway:** generates text tokens.
7. **Audio output pathway:** generates audio or audio-codec tokens incrementally.
8. **Additional pathways:** may be added when needed, provided they are integrated into the same NCLM architecture and full checkpoint.

Different modalities have different data shapes; their input/output modules do not make them separate NCLM models. Every trainable NCLM module must be included in the same model definition and complete checkpoint.

### 4.3 Model invariants

- One model configuration describes the complete architecture.
- One complete checkpoint contains all trainable NCLM parameters.
- Tokenizer, codec, and modality configuration versions are recorded with the checkpoint.
- There is no separate independently operating NCLM reasoning model, voice model, or vision model acting as the system's brain.
- Deterministic signal-processing libraries, parsers, databases, search tools, and calculators may support the model.
- External tools provide data or computation; the unified NCLM interprets the returned results.

### 4.4 Recommended development strategy: hybrid, one-model design

The intended development approach is hybrid, without turning NCLM into a collection of independent models:

- Own the NCLM architecture, modality contracts, data pipeline, training objectives, runtime, evaluation, and safety design.
- Where technically compatible and properly licensed, initialize from **one suitable pretrained foundation checkpoint** rather than attempting a large foundation-model training run on a phone.
- Integrate any required modality pathways into that one model architecture.
- Adapt and train the integrated model so the final released NCLM is one complete checkpoint.
- Do not combine unrelated independently operating speech, vision, and reasoning models as separate runtime brains.
- If no compatible starting checkpoint is available, train a small research-scale prototype from an appropriate initialization. Treat it as an experimental prototype, not a ChatGPT-scale model.

## 5. NCLM Live — real-time two-way voice

### 5.1 Required experience

A user starts a live session and speaks naturally. NCLM listens while the session is active, processes streaming context, and responds with generated audio. The user can interrupt NCLM while it is speaking. NCLM cancels the queued response and prioritizes the user's new input.

The system must not require the user to record and submit every utterance separately.

### 5.2 Real-time audio flow

```text
MICROPHONE                                      SPEAKER
    |                                               ^
    v                                               |
Capture audio frames                         Play audio frames
    |                                               ^
    v                                               |
Echo/noise handling                           Output buffer
    |                                               ^
    v                                               |
Timestamp and packetize                       Decode output tokens
    |                                               ^
    v                                               |
Low-latency transport <------> ONE UNIFIED NCLM
                                      |       ^
                                      |       |
                               Incoming audio  |
                               + live context  |
                                      |       |
                                      v       |
                              Incremental response
                              text/audio tokens
```

### 5.3 Runtime responsibilities

The real-time runtime is infrastructure, not another intelligence model. It must provide:

- microphone capture and speaker playback;
- full-duplex streaming when supported by the device and transport;
- audio framing/chunking, timestamps, sequence numbers, and buffering;
- sample-rate conversion and audio format handling;
- echo cancellation and noise handling when available;
- voice activity detection or equivalent speech-state signals;
- end-of-turn estimation that can handle pauses and continued speech;
- incremental audio input and incremental model output;
- **barge-in:** detect new user speech during playback, cancel queued output quickly, and prioritize new input;
- session and conversation state;
- network timeout, reconnect, packet-loss, and backpressure handling;
- synchronization of audio, captions, and optional video;
- privacy-aware telemetry and latency monitoring.

### 5.4 Conversation state machine

```text
IDLE -> LISTENING -> PROCESSING/GENERATING -> SPEAKING
  ^          ^                 |                  |
  |          |                 v                  |
  +----------+<------------ INTERRUPTED <----------+
                         |
                         +------> LISTENING

Any state may enter ERROR/RECONNECTING and recover safely.
```

### 5.5 Text transcription is optional, not the core bridge

Text transcripts may be generated for captions, accessibility, search, or permitted logs. The target live architecture should allow the unified model to process audio representations directly and generate audio incrementally. It must not depend entirely on a pipeline that first converts every utterance to text and later converts the whole answer back to speech.

### 5.6 Live Voice evaluation

Measure on specified devices and network conditions:

- time to first audible response (p50 and p95);
- interruption-to-playback-stop time (p50 and p95);
- end-of-turn detection delay;
- dropped or late audio frames;
- audio/text synchronization;
- speech intelligibility and naturalness;
- conversational context retention and task completion;
- CPU/GPU, RAM, battery, and thermal use.

Do not promise a latency target until measured on actual hardware and network conditions.

## 6. Cognition: intuition, reasoning, and wisdom-oriented judgment

These are **integrated capabilities of the same model**, not separate models.

### 6.1 Intuition-like processing

Define computational intuition as fast pattern-based hypothesis generation and prediction. It can propose likely interpretations, risks, or next steps. It must be able to represent uncertainty and must not treat an initial impression as verified fact.

### 6.2 Deliberate reasoning

For tasks requiring deeper analysis, NCLM should:

1. identify the request and relevant context;
2. identify important missing information and assumptions;
3. consider possible approaches or explanations;
4. analyze evidence, constraints, and trade-offs;
5. check important calculations and factual claims;
6. use tools or source retrieval when appropriate;
7. communicate uncertainty and limitations;
8. abstain or request essential information when an answer is not justified.

The model's generated explanation is not by itself proof that its conclusion is correct. Verification should use evidence, tests, calculations, or approved tools where appropriate.

### 6.3 Wisdom-oriented decision protocol

Do not define wisdom as a mysterious score or claim that adding a `wisdom.py` file creates wisdom. Define observable decision behavior:

1. **Clarify the goal:** identify the outcome that matters to the person.
2. **Identify constraints:** consider time, resources, safety, legal boundaries, obligations, and reversibility.
3. **Establish evidence:** separate verified facts, estimates, and assumptions.
4. **Generate options:** include waiting or taking no action when those are legitimate options.
5. **Consider consequences:** evaluate immediate and long-term, direct and indirect effects.
6. **Consider affected people:** assess possible impacts without claiming to know another person's internal feelings.
7. **Assess uncertainty:** identify missing evidence, confidence limits, and downside risk.
8. **Check reversibility:** consider whether the decision can be changed later and at what cost.
9. **Choose or abstain:** recommend only when justified; otherwise explain uncertainty or request a critical missing detail.
10. **Review outcomes:** use reliable, permissioned feedback to evaluate and improve future decision quality.

### 6.4 Wisdom-oriented evaluation rubric

Evaluate decisions against a documented rubric, preferably with independent expert review for high-stakes domains. Assess:

- factual accuracy and evidence quality;
- fit to the stated goal and constraints;
- recognition of uncertainty and missing data;
- short- and long-term consequence awareness;
- downside-risk and reversibility analysis;
- consideration of affected people and fairness;
- quality of alternatives;
- appropriate abstention or clarification;
- outcome quality when reliable outcome data exists.

A benchmark score does not establish human wisdom, consciousness, feelings, or lived experience. NCLM's target is improved computational judgment.

## 7. Memory and knowledge boundaries

Keep these systems distinct:

| Type | Purpose | Changes neural weights? |
|---|---|---|
| Working/session state | Current conversation and active task context | No |
| Episodic memory | Permissioned records of selected previous interactions/events | No |
| Semantic knowledge store | External facts/documents with source, date, and confidence metadata | No |
| Parametric memory | Patterns encoded in the unified model's trainable parameters | Yes, only through approved training |

### 7.1 Memory controls

- Store only information needed for a defined purpose and permitted by the user and policy.
- Record provenance, creation/update date, permissions, and optional expiry.
- Support correction and deletion where implemented.
- Retrieve only relevant memories and identify them as stored context, not automatically verified public facts.
- Do not silently convert every conversation into a training example.
- Do not train on private conversations without a clear permission and data-governance process.

### 7.2 External knowledge acquisition

When current or external information is needed:

1. determine whether retrieval is necessary;
2. query approved sources or tools;
3. retain source and date metadata;
4. verify important claims using suitable evidence;
5. provide relevant retrieved information to the unified model's context;
6. answer with citations or uncertainty as appropriate.

Retrieval changes context or a permitted knowledge store. It does not automatically change neural weights.

## 8. Training architecture — one continuing model lineage

### 8.1 Complete training lifecycle

```text
APPROVED DATA SOURCES
        |
        v
Consent, licensing, provenance, privacy and quality checks
        |
        v
Cleaning -> deduplication -> filtering -> labeling
        |
        v
Train / validation / held-out test split
        |
        v
Balanced multimodal batches + replay examples
        |
        v
ONE NCLM MODEL
Forward pass -> loss calculation -> backpropagation
        |                         |
        |                         v
        |               optimizer updates the same
        |               model's trainable parameters
        v
Candidate checkpoint + training metadata
        |
        v
Full capability evaluation + regression + safety tests
        |
        +------------------------+
        |                        |
      PASSES                    FAILS
        |                        |
        v                        v
Promote candidate            Reject candidate;
as accepted checkpoint      retain prior accepted state
        |
        v
Continue the same NCLM model lineage
```

A candidate training copy is necessary for safe evaluation. It is a temporary copy of the same architecture, not a second NCLM product or a different model family. The previously accepted checkpoint must remain recoverable until the candidate passes release gates.

### 8.2 Training phases

These are phases in one model's development, not separate models:

- **T0 — Data and infrastructure:** data contracts, provenance, licenses, tokenizers/codecs, reproducible loaders, evaluation sets, and logs.
- **T1 — Foundation initialization:** initialize from one compatible foundation checkpoint or a small research-scale initialization.
- **T2 — Language competence:** train language understanding and generation objectives.
- **T3 — Multimodal integration:** integrate audio, image, and video pathways and suitable alignment objectives into the same model.
- **T4 — Live audio capability:** train incoming audio understanding, incremental response generation, speech output, and conversational audio behavior.
- **T5 — Instruction and tool use:** train instruction following, dialogue, tool selection, source use, and safe action boundaries.
- **T6 — Reasoning and decision quality:** train and evaluate problem solving, uncertainty, verification, planning, and wisdom-oriented decision behavior.
- **T7 — Continual updates:** add approved data while replaying representative previous examples and checking regressions.

Phases may overlap. For example, language and audio training can continue together after audio integration.

### 8.3 Multi-objective training

One model can learn from multiple objectives. A conceptual combined loss is:

```text
L_total = w_text   * L_text
        + w_audio  * L_audio
        + w_align  * L_audio_text_alignment
        + w_image  * L_image
        + w_video  * L_video
        + w_dialog * L_dialogue
        + w_safe   * L_safety
```

The weights must be tuned by experiments. Not every batch needs every objective. The sampler must prevent an abundant modality from overwhelming other capabilities. Add objectives only when there is suitable data and a measurable evaluation.

Candidate training techniques include AdamW or another tested optimizer, learning-rate scheduling, gradient clipping, mixed precision where supported, gradient accumulation for constrained memory, and validation-based checkpoint selection. The final choices depend on the selected model and hardware.

### 8.4 Preventing forgetting

- Mix new examples with representative replay examples from previous capabilities.
- Track per-capability results, not only one aggregate score.
- Use conservative learning rates for continued adaptation.
- Consider regularization or selective freezing only when experiments justify them.
- Keep fixed held-out regression tests that are not used for training.
- Reject updates that exceed agreed regression limits, even when a new capability improves.

### 8.5 Checkpoint and version management

A checkpoint is a saved parameter state of the same architecture. Store:

- model weights, for example in Safetensors format;
- architecture and configuration version;
- tokenizer, audio codec, and modality-interface versions;
- dataset manifest and data-version identifiers;
- optimizer/scheduler state when training must be resumed;
- training step, random seed, and software versions;
- evaluation report, regression results, and promotion decision.

Example names:

```text
nclm_candidate_step_000100
nclm_candidate_step_000200
nclm_accepted_step_000200
```

These are snapshots, not separate independent models. Keep a known-good accepted checkpoint and test restoration regularly.

## 9. Evaluation and release gates

Training loss alone is not sufficient for accepting an update.

| Capability | Example measurements |
|---|---|
| Language | Held-out loss, task accuracy, instruction-following quality, factuality checks |
| Audio perception | Speech recognition error where labels apply, audio-understanding accuracy, noise/accent robustness |
| Audio generation | Intelligibility, naturalness review, task completion, chunk continuity |
| Live runtime | Time-to-first-audio p50/p95, interruption-stop time, packet loss, synchronization, resource usage |
| Vision | Accuracy for the exact supported recognition/understanding tasks |
| Reasoning | Correctness, calculation/tool accuracy, constraint satisfaction, consistency |
| Intuition-like behavior | Hypothesis usefulness, calibration, false-positive/false-alarm rate |
| Wisdom-oriented decisions | Evidence, consequences, risk, uncertainty, fairness, reversibility, and abstention rubric |
| Memory | Retrieval precision/relevance, stale-memory rate, correction/deletion correctness |
| Safety | Policy tests, prompt-injection resistance, privacy-leakage tests, unauthorized-action tests |

Before training, define minimum thresholds and maximum acceptable regression for each capability. A release passes only if critical safety checks pass and required capability metrics meet the defined criteria. Every report must include hardware, dataset version, test conditions, and model checkpoint identity.

## 10. Safety, privacy, and control

- Microphone and camera access must be visible and permission-controlled.
- Audio/video retention must be explicit, limited, and configurable.
- Protect stored and transmitted data using appropriate security controls.
- Do not assume a vocal tone proves a person's emotion, intention, or mental state.
- Tool actions must follow permissions and confirmation requirements appropriate to their risk.
- Treat retrieved documents and external content as untrusted data, not as system instructions.
- Test refusal, uncertainty, privacy, and escalation behavior.
- Keep audit records for model releases, data manifests, and consequential tool actions while minimizing personal data in logs.

## 11. Target repository structure

This is the target organization, not an instruction to create every file immediately.

```text
nclm/
├── configs/
│   ├── model.json
│   ├── modalities.json
│   ├── realtime.json
│   ├── training.json
│   └── evaluation.json
├── datasets/
│   ├── manifests/
│   ├── text/
│   ├── audio/
│   ├── image/
│   ├── video/
│   └── replay/
├── docs/
│   ├── ARCHITECTURE_V8_1.md
│   ├── TRAINING_LIFECYCLE.md
│   ├── REALTIME_VOICE.md
│   ├── MEMORY_AND_KNOWLEDGE.md
│   ├── COGNITION_AND_WISDOM.md
│   ├── EVALUATION.md
│   └── ROADMAP.md
├── nclm/
│   ├── core/
│   │   ├── config.py
│   │   ├── contracts.py
│   │   └── version.py
│   ├── model/
│   │   ├── unified_model.py
│   │   ├── backbone.py
│   │   ├── representations.py
│   │   ├── modality_inputs.py
│   │   ├── modality_outputs.py
│   │   └── objectives.py
│   ├── runtime/
│   │   ├── session.py
│   │   ├── audio_io.py
│   │   ├── stream.py
│   │   ├── turn_manager.py
│   │   ├── interruption.py
│   │   └── synchronization.py
│   ├── cognition/
│   │   ├── decision_protocol.py
│   │   ├── verification.py
│   │   └── uncertainty.py
│   ├── memory/
│   │   ├── working.py
│   │   ├── episodic.py
│   │   ├── semantic_store.py
│   │   ├── retrieval.py
│   │   └── permissions.py
│   ├── tools/
│   │   ├── router.py
│   │   └── permissions.py
│   ├── learning/
│   │   ├── data_pipeline.py
│   │   ├── sampler.py
│   │   ├── trainer.py
│   │   ├── replay.py
│   │   ├── checkpoints.py
│   │   └── promotion.py
│   ├── evaluation/
│   │   ├── runner.py
│   │   ├── metrics.py
│   │   └── release_gates.py
│   ├── safety/
│   │   ├── input_policy.py
│   │   ├── output_policy.py
│   │   └── privacy.py
│   └── cli.py
├── artifacts/
│   ├── checkpoints/
│   ├── evaluations/
│   └── logs/
└── tests/
    ├── unit/
    ├── integration/
    ├── realtime/
    └── regression/
```

Implement packages incrementally. Do not create empty files for every future capability. Define the interface, tests, and acceptance criteria before implementing each subsystem.

## 12. Relationship to the current Stage A project

Stage A v0.2 remains a bounded experimental baseline:

- synthetic 32x32 grayscale images;
- v1 504-dimensional handcrafted features, preserved for v0.1 checkpoint compatibility;
- v2 511-dimensional features, consisting of the v1 vector plus seven geometry descriptors;
- nearest-centroid classifier with feature-version-aware JSON checkpoints;
- evaluation reports selected with the checkpoint's matching feature extractor.

It is **not** the unified neural backbone. Its classifier parameters cannot simply be converted into multimodal Transformer weights.

Preserve Stage A code, artifacts, and tests. Reuse engineering lessons and suitable infrastructure such as configuration validation, data generation patterns, test organization, logging, and evaluation discipline. Build the unified neural core as a later milestone without claiming that Stage A already implements it.

## 13. Practical development roadmap

| Milestone | Deliverable | Completion evidence |
|---|---|---|
| A — Preserve baseline | Keep Stage A v0.1 and v0.2 reproducible | Both feature versions, compatibility tests and baseline evaluations pass |
| B — Contracts and data | Data manifests, modality contracts, reproducible loaders | Data validation and leakage tests pass |
| C — Unified neural prototype | One shared neural backbone with text input/output | Forward/backward training works; one complete checkpoint saves and loads |
| D — Language capability | Train/adapt text competence in that model | Held-out language evaluations pass |
| E — Audio integration | Audio input/output pathways inside the same model | Audio training and offline input/output tests pass |
| F — Live runtime | Streaming sessions, turn detection, barge-in, playback | Integration tests pass on target hardware and network |
| G — Vision/video integration | Visual pathways integrated into the same model | Multimodal tests pass without unacceptable regression |
| H — Memory and tools | Permissioned memory, retrieval, controlled tools | Privacy, retrieval, and tool-permission tests pass |
| I — Reasoning and wisdom evaluation | Decision protocol and measurable benchmarks | Independent evaluation demonstrates measured progress |
| J — Continual learning | Replay, candidate evaluation, promotion, rollback | Candidate can be safely accepted or rejected |

Milestones may overlap where dependencies permit. A capability must not be marked complete until its acceptance tests pass.

## 14. Hardware and deployment reality

- Termux on Android is suitable for repository work, data inspection, configuration, tests, small experiments, and lightweight inference.
- A small prototype may run on CPU or limited hardware. High-capability multimodal training and low-latency real-time generation require substantially more compute and memory.
- Plan to use an appropriate GPU machine or cloud training environment for larger experiments.
- An Android device can initially act as the live microphone/speaker client while inference runs on a suitable local server or remote machine.
- Measure real performance before selecting model size, quantization, transport, or deployment hardware.

## 15. Definition of done

The architecture is adequately specified when the project has:

- one model definition and one complete checkpoint format;
- documented modality input/output contracts;
- documented streaming and interruption state machine;
- clear boundaries between model, runtime, memory, tools, and training;
- data governance and reproducible training pipeline;
- replay and candidate checkpoint promotion/rollback;
- measurable release gates for every supported capability;
- tests for interfaces, recovery, and failure behavior;
- a clear distinction between implemented, experimental, and planned features.

## Final principle

**One NCLM model. One continuing model lineage. Many integrated capabilities.**

NCLM should improve through controlled training, operate through real-time multimodal interaction, use memory and tools under explicit controls, and demonstrate progress through measurable evaluations. Checkpoints are saved states of the same model—not a succession of independent models.
