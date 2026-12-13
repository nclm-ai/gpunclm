# NCLM — Complete Multimodal Learning Stages

**Document type:** Learning curriculum and development roadmap  
**Project:** NCLM — Neural Cognitive Language Model  
**Architecture principle:** One unified neural model

## 1. Vision and objective

NCLM is intended to develop from a small learning foundation into a unified multimodal model that can process and generate language, images, audio, speech, video, spatial information and structured data. It should also develop useful cognitive capabilities such as understanding, reasoning, intuition-like pattern recognition, judgment, planning, creativity and adaptation.

The objective is **one unified model**, not a collection of independently trained intelligence models. Modality-specific tokenizers, encoders, adapters and output heads may be used, but they must connect to a shared neural core and belong to the same model architecture and checkpoint lineage.

The stages below describe a proposed curriculum. They are not a claim that these capabilities are already implemented.

## 2. Unified architecture overview

```text
                     NCLM INPUTS
      Text | Images | Audio | Video | Spatial | Structured Data
                         |
                         v
            Integrated Modality Input Pathways
       Tokenizers / Encoders / Adapters / Time Metadata
                         |
                         v
              SHARED NEURAL REPRESENTATIONS
                         |
                         v
                 ONE SHARED NEURAL CORE
        Understanding | Learning | Reasoning | Prediction
       Memory Use | Intuition-like Patterns | Planning | Judgment
                         |
                         v
                Integrated Output Pathways
       Text | Speech | Audio | Images | Video | Visualizations
                         |
                         v
                    NCLM OUTPUT
```

The diagram is conceptual. The actual architecture and training objectives must be implemented and tested incrementally.

### Architecture principles

1. **One model lineage:** continue training the accepted model checkpoint rather than creating separate modality-specific intelligence models.
2. **Shared representations:** information from different modalities should become connected through the shared neural core.
3. **Integrated modality pathways:** use suitable input and output components for each modality while keeping them part of the unified architecture.
4. **Joint learning:** progressively mix modalities and tasks instead of training each stage in isolation and permanently abandoning earlier skills.
5. **Preserve earlier abilities:** use replay, balanced sampling, regression tests and other continual-learning methods to reduce catastrophic forgetting.
6. **Separate model from infrastructure:** data preparation, training orchestration, evaluation, checkpoint management, retrieval services and real-time session control support the model but are not themselves neural capabilities.

## 3. Complete multimodal learning curriculum

The curriculum has 16 proposed stages, from basic symbols to adaptive multimodal interaction. Stages are progressive, but they should overlap during training. The stage number is a curriculum label, not a restriction that later capabilities can only begin after earlier stages are completely finished.

### Foundation: learning from basic symbols

#### Stage 0 — Character and symbol foundations

**Learning goals**
- Recognize and represent characters and symbols.
- Learn English uppercase and lowercase letters (A–Z and a–z).
- Learn digits, punctuation and common symbols.
- Learn character ordering, spelling patterns and simple sequences.
- Progress toward additional writing systems and Unicode characters.

**Training tasks**
- Character prediction and recognition.
- Character ordering and sequence completion.
- Spelling correction and character comparison.
- Mapping between characters and their encoded representations.

**Evaluation**
- Character accuracy.
- Sequence completion accuracy.
- Spelling and symbol recognition tests.
- Generalization to fonts and examples not seen during training.

#### Stage 1 — Words and vocabulary

**Learning goals**
- Learn common words and their written forms.
- Learn word meanings, categories and relationships.
- Learn spelling, morphology, prefixes and suffixes.
- Understand how a word can have different meanings in different contexts.

**Training tasks**
- Word prediction and completion.
- Definition matching.
- Word classification and relationship tasks.
- Spelling correction and use-in-context exercises.

**Evaluation**
- Vocabulary and definition accuracy.
- Context-sensitive word understanding.
- Spelling and word-formation tests.

#### Stage 2 — Language and communication

**Learning goals**
- Learn grammar and sentence construction.
- Develop reading comprehension and written expression.
- Understand questions, instructions and explanations.
- Learn paragraphs, stories and dialogue.
- Progress from simple sentences to longer conversations and documents.

**Training tasks**
- Next-token and sequence prediction.
- Reading comprehension and question answering.
- Sentence correction and paraphrasing.
- Instruction following and dialogue.
- Summarization and explanation.

**Evaluation**
- Language modelling metrics.
- Comprehension and instruction-following tests.
- Grammar and writing evaluations.
- Long-context tests as context capacity improves.

### Visual intelligence

#### Stage 3 — Image perception and vision

**Learning goals**
- Recognize shapes, colors, textures and visual patterns.
- Identify objects, animals, people and scenes.
- Understand visual attributes such as size, position and orientation.
- Connect image content with words and descriptions.

**Training tasks**
- Image and text pairing.
- Image classification and visual description.
- Object and attribute recognition.
- Image-question-answer training.

**Evaluation**
- Recognition and classification accuracy.
- Description quality and factual grounding.
- Performance on unfamiliar images and visual conditions.

#### Stage 4 — Visual reasoning

**Learning goals**
- Compare images and identify similarities and differences.
- Understand object relationships and spatial arrangements.
- Follow visual sequences and transformations.
- Solve visual puzzles and multi-step visual problems.

**Training tasks**
- Visual question answering.
- Comparison and relation reasoning.
- Sequence completion and transformation tasks.
- Evidence-based visual explanation.

**Evaluation**
- Accuracy on held-out visual reasoning tasks.
- Consistency between answers and image evidence.
- Ability to identify insufficient visual evidence.

#### Stage 5 — Visualization intelligence

**Learning goals**
- Read and interpret charts, graphs, tables and diagrams.
- Understand how visual structures represent information.
- Generate diagrams, flowcharts and other supported visual outputs.
- Convert between structured information, text and visual representations.

**Training tasks**
- Chart and graph question answering.
- Table and diagram interpretation.
- Text-to-diagram generation.
- Structured-data-to-visualization tasks.

**Evaluation**
- Data interpretation accuracy.
- Structural correctness of generated diagrams.
- Agreement between source data and generated visualization.

### Audio and speech intelligence

#### Stage 6 — Sound perception

**Learning goals**
- Recognize different kinds of sounds.
- Understand audio properties such as pitch, loudness and duration.
- Distinguish speech, music, environmental sounds and noise.
- Recognize patterns and events in audio.

**Training tasks**
- Audio event classification.
- Sound-text pairing.
- Audio tagging and event description.
- Temporal sound-pattern recognition.

**Evaluation**
- Sound classification metrics.
- Event detection and timing accuracy.
- Robustness to background noise and recording variation.

#### Stage 7 — Speech recognition

**Learning goals**
- Convert spoken language into text.
- Recognize phonetic patterns and words.
- Handle different speaking speeds, accents and pronunciation.
- Identify speech segments, pauses and speaker changes where supported.
- Understand spoken questions and instructions.

**Training tasks**
- Audio-to-text transcription.
- Speech segment recognition.
- Speech understanding and spoken question answering.
- Alignment between audio and text.

**Evaluation**
- Word error rate and character error rate.
- Transcription quality across speakers and conditions.
- Speech understanding accuracy.

#### Stage 8 — Speech and audio generation

**Learning goals**
- Generate spoken responses from text or internal output representations.
- Learn pronunciation, intonation, timing and pauses.
- Control speaking speed and appropriate vocal expression.
- Generate other audio outputs where supported by the architecture.

**Training tasks**
- Text-to-speech training.
- Speech continuation and audio generation.
- Text/audio alignment.
- Speech quality and intelligibility evaluation.

**Evaluation**
- Speech intelligibility and naturalness.
- Pronunciation and timing accuracy.
- Alignment between requested content and generated audio.

### Temporal and spatial intelligence

#### Stage 9 — Video understanding

**Learning goals**
- Understand sequences of video frames.
- Recognize actions and movement over time.
- Track objects and identify changes in a scene.
- Understand event order and temporal relationships.
- Connect video with its accompanying audio and speech.

**Training tasks**
- Video and text alignment.
- Frame sequence understanding.
- Action and event recognition.
- Temporal question answering and audio-video alignment.

**Evaluation**
- Event and action recognition accuracy.
- Temporal ordering accuracy.
- Consistency between video, audio and generated descriptions.

#### Stage 10 — Spatial and 3D intelligence

**Learning goals**
- Understand 2D and 3D geometry.
- Learn depth, distance, direction and coordinates.
- Understand object positions and relationships in three-dimensional scenes.
- Represent movement and spatial transformations.

**Training tasks**
- Spatial question answering.
- Coordinate and geometry problems.
- 3D scene and object relationship tasks.
- Movement and transformation prediction.

**Evaluation**
- Spatial relation accuracy.
- Coordinate and geometry correctness.
- 3D scene understanding and generalization tests.

### Knowledge and advanced intelligence

#### Stage 11 — General knowledge and world understanding

**Learning goals**
- Learn mathematics, science, geography and history.
- Understand nature, technology and society.
- Connect facts and concepts across domains.
- Distinguish reliable information from uncertainty and unsupported claims.

**Training tasks**
- Factual question answering with suitable evidence.
- Concept explanation and relationship learning.
- Mathematical and scientific exercises.
- Source-grounded knowledge tasks.

**Evaluation**
- Factual accuracy and calibration.
- Multi-domain knowledge tests.
- Ability to cite or identify supporting evidence when the system provides sources.
- Resistance to fabricated or unsupported answers.

#### Stage 12 — Reasoning and problem-solving

**Learning goals**
- Develop logical, mathematical, critical and abstract reasoning.
- Understand causal relationships.
- Solve multi-step problems.
- Compare evidence and identify uncertainty.
- Explain conclusions with relevant support.

**Training tasks**
- Mathematical and logical problems.
- Multi-step question answering.
- Causal and counterfactual tasks.
- Evidence evaluation and error correction.

**Evaluation**
- Correctness on held-out problems.
- Robustness to changed wording and problem conditions.
- Consistency and evidence quality.
- Recognition of problems that cannot be solved from available information.

#### Stage 13 — Creativity and imagination

**Learning goals**
- Generate useful and original ideas.
- Create stories, explanations, concepts and designs.
- Explore alternative approaches to a problem.
- Combine knowledge from different fields.

**Training tasks**
- Creative writing and generation.
- Design and brainstorming tasks.
- Alternative-solution generation.
- Revision based on constraints and feedback.

**Evaluation**
- Relevance to the task.
- Originality and diversity.
- Coherence, usefulness and constraint satisfaction.
- Human or rubric-based quality review where appropriate.

### Integrated intelligence and interaction

#### Stage 14 — Multimodal conversation

**Learning goals**
- Understand text, images and audio together.
- Answer questions about images, audio and video.
- Maintain conversational context.
- Respond using supported modalities such as text and speech.
- Move between modalities within one interaction.

**Training tasks**
- Mixed-modality dialogues.
- Cross-modal question answering.
- Audio-visual-text alignment.
- Contextual conversation and response generation.

**Evaluation**
- Cross-modal grounding accuracy.
- Conversational consistency.
- Context retention and appropriate uncertainty.
- Correct use of each modality.

#### Stage 15 — Adaptive and interactive intelligence

**Learning goals**
- Pursue user-defined goals and complete multi-step tasks.
- Plan, monitor and revise actions.
- Learn from feedback and outcomes.
- Adapt to unfamiliar but safe situations.
- Use external tools responsibly when available.
- Support real-time interaction, streaming and interruption handling.

**Training tasks**
- Interactive task environments.
- Planning and action selection.
- Tool-use demonstrations and verification.
- Feedback-based improvement.
- Streaming conversation and turn-taking tasks.

**Evaluation**
- Task completion and reliability.
- Plan quality and adaptability.
- Tool-use correctness and safety.
- Latency, interruption handling and session continuity.

## 4. Internal intelligence capabilities across the curriculum

These are target cognitive capabilities, not separate models or guaranteed human-like properties. They should be developed through concrete training objectives, examples, feedback and evaluations.

| Capability | Meaning in NCLM | Main learning opportunities |
|---|---|---|
| Understanding | Interpret inputs, context, intent and relationships | Stages 1–15 |
| Learning and adaptation | Improve performance from training and feedback | All stages |
| Memory use and recall | Retain and retrieve relevant learned or contextual information | Stages 1–15 |
| Reasoning | Draw conclusions from information and evidence | Stages 4–15 |
| Intuition-like pattern recognition | Rapidly identify learned patterns and generate plausible hypotheses | Stages 0–15 |
| Insight | Identify useful relationships or explanations | Stages 4–15 |
| Wisdom-like judgment | Balance evidence, uncertainty, consequences and values | Stages 11–15 |
| Prediction and foresight | Estimate likely outcomes and future states | Stages 4–15 |
| Creativity and imagination | Generate varied, coherent and useful possibilities | Stages 5–15 |
| Curiosity and exploration | Identify information gaps and explore useful questions | Stages 0–15 |
| Empathy and social understanding | Interpret perspectives and social context | Stages 2, 7 and 14–15 |
| Self-reflection and metacognition | Monitor confidence, errors and limits | Stages 12–15 |
| Planning and decision-making | Choose and sequence actions toward goals | Stages 12–15 |

**Important distinction:** A model demonstrating empathy-related language or wisdom-like judgment does not establish that it experiences human feelings, possesses consciousness or has human subjective intuition. NCLM should measure observable capabilities and communicate its limitations honestly.

## 5. How training should work across stages

The curriculum should be progressive but overlapping. It should not use a process in which a stage is trained once, forgotten and replaced by the next stage.

```text
             Accepted NCLM Checkpoint
                       |
                       v
              Curriculum Data Mix
       New Stage Data + Earlier Stage Replay
                       |
                       v
             Train the Same Model Lineage
                       |
                       v
              Validation and Evaluation
                       |
                       v
       Regression + Cross-Modal + Safety Tests
                       |
             +---------+---------+
             |                   |
          Pass tests          Fail tests
             |                   |
             v                   v
       Promote candidate     Reject candidate
       checkpoint           Keep prior checkpoint
             |                   |
             +---------<---------+
                       |
                       v
              Continue Training
```

### Training rules

1. Continue from the accepted model checkpoint.
2. Mix new-stage examples with carefully selected examples from earlier stages.
3. Use balanced sampling and suitable loss weights so one modality or task does not dominate.
4. Use held-out validation and test data; prevent source or document leakage between splits.
5. Evaluate both new skills and previously learned skills after significant training changes.
6. Use cross-modal tasks to teach relationships between modalities.
7. Save complete training state so the same model can be resumed reliably.
8. Promote a candidate checkpoint only after it passes defined quality, regression and safety gates.
9. Keep provenance, licensing and dataset versions for all training data.
10. Treat training loss as one diagnostic, not proof of useful intelligence.

## 6. Model architecture versus supporting systems

The unified model contains the learnable neural components: modality representations, shared neural layers and integrated output pathways. The wider NCLM project also needs software systems that prepare data and operate the model.

| Inside the unified model | Supporting NCLM system |
|---|---|
| Learnable modality input representations | Dataset collection and validation |
| Shared neural core | Training orchestration and hardware management |
| Learned cross-modal associations | Curriculum scheduling and sampling |
| Learned reasoning and generation behaviors | Evaluation and regression framework |
| Integrated output representations and decoders | Checkpoint storage, promotion and rollback |
| Learned language, visual, audio and other capabilities | Retrieval services and external tools, where needed |
| Learned context-processing behaviors | Real-time streaming/session controller |

External memory or retrieval may support the model, but should not be confused with the model's neural parameters. Any external service must be clearly identified as supporting infrastructure.

## 7. Training and evaluation requirements

Every stage needs a written specification before it is treated as complete.

| Requirement | Questions to answer |
|---|---|
| Data | Is it diverse, licensed, documented, deduplicated and representative? |
| Objective | What exactly should the model learn to do? |
| Training | Which loss functions, tasks and sampling strategy are used? |
| Validation | Does performance improve on validation data? |
| Evaluation | Does the capability generalize to unseen test data? |
| Regression | Have earlier capabilities become worse? |
| Cross-modal evaluation | Can the model connect relevant modalities? |
| Safety | Does it handle uncertainty and risky requests appropriately? |
| Checkpointing | Can training resume and can a bad candidate be rolled back? |
| Hardware | Can the model and data pipeline run within available memory and compute? |

A stage is not complete just because its training script runs. Completion requires measurable performance against defined criteria and regression checks.

## 8. Proposed development roadmap

This roadmap translates the curriculum into software milestones. It is a proposal and must be adjusted based on implementation results, compute availability and evaluation outcomes.

| Version | Proposed milestone | Status in the recorded project state |
|---|---|---|
| v0.3 | Unified text-training foundation | Implemented and tested |
| v0.4 | Persistent checkpoints, loading and resume | Planned |
| v0.5 | Character, vocabulary and English curriculum | Planned |
| v0.6 | Integrated vision pathway | Planned |
| v0.7 | Audio perception and speech recognition | Planned |
| v0.8 | Speech generation, visualization and cross-modal learning | Planned |
| v0.9 | Video and temporal understanding | Planned |
| v1.0 | Spatial and 3D representations | Planned |
| v1.1 | Joint multimodal training and regression controls | Planned |
| v1.2 | Knowledge, retrieval and grounding | Planned |
| v1.3 | Reasoning, intuition-like pattern learning, judgment and planning | Planned |
| v1.4 | Multimodal conversation and tool use | Planned |
| v1.5+ | Continual learning, real-time interaction and scaling | Planned |

The roadmap does not require waiting until a version is perfect before researching later stages. It does require protecting the shared model lineage and validating integrations before promoting them.

## 9. Recorded implementation status: Stage B v0.3

The following describes the recorded project state, not a fresh inspection of the repository.

### Implemented

- A small shared Transformer-based text model.
- UTF-8 byte tokenizer with 259 token IDs.
- Four Transformer layers and four attention heads.
- Hidden size 128, SwiGLU feed-forward layers and causal self-attention.
- RoPE positional representation and RMSNorm.
- Context length of 128 bytes.
- Tied text input/output embeddings.
- Approximately 1,090,048 trainable parameters.
- Text dataset loading, batching and training pipeline.
- AdamW optimization, gradient accumulation and gradient clipping.
- Validation metrics, deterministic seeding and JSONL training logs.
- Recorded Termux test run: 56 tests passed.

### Important limitations

- The current model is a small research prototype, not a capable general-purpose language model.
- The recorded v0.3 training used a tiny sample text corpus; low training loss does not demonstrate broad language ability.
- Checkpoint save/load/resume was deferred to v0.4. Training updates were not retained after the training process exited.
- The existing Stage A handcrafted image classifier is not an integrated neural vision pathway in the Stage B shared model.
- Vision, audio, speech, video, spatial and cross-modal training are not yet integrated into the model.
- Intuition, wisdom, empathy, self-awareness and other advanced capabilities are curriculum goals, not implemented features.
- The context length is 128 bytes, not 128 words, and is too limited for many long-context tasks.

## 10. Scaling and practical development

The curriculum is much larger than the current prototype. NCLM should therefore be developed in measurable increments.

- Use Termux and CPU resources for code development, unit tests, data inspection and small experiments.
- Measure memory use, training speed and model quality before increasing model size or context length.
- Plan larger-scale training with suitable accelerator hardware when the project reaches that point.
- Start multimodal integration with small, well-documented datasets and measurable tasks.
- Expand data and model capacity only when evaluation shows a clear need and the required compute is available.
- Keep checkpoint, dataset and architecture versions traceable.

## 11. Final target

The intended NCLM should progressively become able to:

- Read, write, understand and communicate across supported languages.
- Perceive and understand images, scenes and videos.
- Hear, understand and generate speech and other supported audio.
- Understand spatial and 3D information.
- Interpret and create visualizations.
- Reason, predict, plan and solve problems.
- Demonstrate measurable wisdom-like judgment, intuition-like pattern recognition, insight and creativity.
- Maintain conversational context and interact across modalities.
- Use tools safely and learn from feedback while retaining earlier capabilities.

These are long-term goals, not claims about the current prototype.

## 12. Core principle

> **One unified model. One shared neural core. Many learned capabilities. Multiple integrated modalities. Continuous, evaluated improvement.**

All learning stages must contribute to the same NCLM model lineage. Specialized pathways may process different forms of information, but the goal is an integrated model whose capabilities work together rather than separate independent intelligence models.
