# NCLM — Stage B v0.6: English Foundations Curriculum

**Status:** Implemented; Termux/Android validation required.  
**Model lineage:** `nclm_unified`  
**Architecture version:** `0.2.0` (unchanged)  
**Parameters:** 1,090,048 with the default configuration  
**Active modality:** Text only

## 1. Goal

Stage B v0.6 gives the existing unified text model an original, structured English-foundations starter corpus. It begins with the alphabet and advances through spelling, vocabulary, sentences, grammar, reading, conversation, and short writing. It does not create a separate model for each subject or lesson.

The curriculum contains 92 short documents: 76 train, 8 validation, and 8 held-out test documents. Documents carry curriculum-stage and lesson metadata in addition to the existing source, license, permission, and split provenance fields. Source groups are isolated by split and the manifest loader continues to reject duplicate content across splits.

## 2. Eight learning stages

| Stage | Area | Learning focus |
|---:|---|---|
| 1 | Alphabet and letter awareness | A–Z, uppercase/lowercase forms, letter names, example words |
| 2 | Letter patterns and early spelling | Short words, spelling patterns, blends, letter pairs, syllables |
| 3 | Everyday vocabulary | People, places, objects, actions, descriptions, time, numbers and direction |
| 4 | Words into simple sentences | Subject and verb, word order, capitalization, punctuation and questions |
| 5 | Grammar foundations | Nouns, pronouns, verbs, adjectives, articles, plurals, tense and prepositions |
| 6 | Reading and comprehension | Short passages, factual questions, sequence and simple cause |
| 7 | Questions, answers and conversation | Greetings, introductions, polite requests, shopping and directions |
| 8 | Integrated language use and short writing | Paragraphs, messages, descriptions, summaries and review |

Each later training stage replays all earlier stages. For example, `--through-stage 3` includes stages 1, 2, and 3, rather than training only on stage 3. This is a simple replay strategy to reduce forgetting; it does not guarantee mastery or eliminate catastrophic forgetting.

## 3. Build and inspect the curriculum

A generated copy is included at `datasets/english_curriculum_v0_6/`. Regenerate it with:

```bash
python -m nclm.cli curriculum build \
  --out datasets/english_curriculum_v0_6
```

Inspect the outline and document counts:

```bash
python -m nclm.cli curriculum list
```

The output directory contains:

- `manifest.jsonl` — document provenance, split and curriculum metadata.
- `curriculum.json` — stage goals, topics, split counts and limitations.
- `texts/train/`, `texts/validation/`, `texts/test/` — UTF-8 text documents.

The bundled material is original project-authored content under the repository's MIT license. It is a starter corpus, not a comprehensive, professionally reviewed English course.

## 4. Warm-start from the v0.5 checkpoint

A new curriculum changes the training dataset fingerprint. Therefore, do not use the exact `--resume` mechanism with a v0.5 checkpoint and the new v0.6 dataset. `--resume` is reserved for the same dataset, stage selection, model configuration, and optimization settings.

Use `--initialize-from` to integrity-check the old checkpoint and load only its model weights:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_6.json \
  --manifest datasets/english_curriculum_v0_6/manifest.jsonl \
  --initialize-from ../nclm-stage-b-v0.5/artifacts/checkpoints/nclm_unified_latest.pt \
  --through-stage 1 \
  --max-steps 20 \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_6.pt
```

This is a **weights-only warm start**. The Transformer weights are retained, but the AdamW optimizer, scheduler progress, random-number generator state, and step counter start fresh. The new checkpoint records the v0.6 curriculum dataset fingerprint. The output explicitly reports the source checkpoint and confirms that optimizer state was not loaded.

If no compatible checkpoint is available, omit `--initialize-from` and train a new instance of the same `nclm_unified` architecture. That run starts from random weights.

## 5. Advance through the curriculum

After stage 1 completes, train through stage 2 while replaying stage 1. Use a new output checkpoint so the previous milestone remains available:

```bash
python -m nclm.cli train-neural \
  --config configs/stage_b_v0_6.json \
  --manifest datasets/english_curriculum_v0_6/manifest.jsonl \
  --initialize-from artifacts/checkpoints/nclm_unified_v0_6.pt \
  --through-stage 2 \
  --max-steps 20 \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_6_stage2.pt
```

Repeat with `--through-stage 3`, then 4, up to 8, always initializing from the previous stage checkpoint and writing a new checkpoint. Each stage run has a fresh optimizer. Increase `--max-steps` only after checking runtime, losses, and held-out metrics on the target device.

To continue the **same** stage run exactly, use `--resume` with the checkpoint created for that same stage and keep the manifest, `--through-stage` value, and other optimization settings unchanged. `--max-steps` is a target total optimizer step and may be increased.

## 6. Evaluate the selected curriculum level

Example: evaluate stage 1 held-out test documents:

```bash
python -m nclm.cli evaluate-neural \
  --checkpoint artifacts/checkpoints/nclm_unified_v0_6.pt \
  --config configs/stage_b_v0_6.json \
  --manifest datasets/english_curriculum_v0_6/manifest.jsonl \
  --split test \
  --through-stage 1 \
  --report artifacts/evaluations/stage_b_v0_6_stage1_test.json
```

The test split is not used for optimizer updates. Avoid choosing training settings by repeatedly checking the test split; use validation during development and reserve test results for final comparisons.

## 7. What stays unchanged

The v0.6 model configuration is exactly the same as v0.5: the same UTF-8 byte tokenizer, 128-byte context, four Transformer layers, four attention heads, SwiGLU feed-forward blocks, RoPE, RMSNorm, tied text embeddings, model lineage and parameter count. This milestone adds curriculum data and training controls, not a new neural architecture.

The model is still a small next-token-prediction prototype. The training corpus is only about 29 KB of original text. Running this curriculum does not imply that the model has mastered English, learned meanings robustly, become a capable tutor, or developed ChatGPT-level conversation ability. Perplexity alone is not a measure of educational mastery.

## 8. Boundaries

Not implemented in v0.6:

- Dedicated phoneme, pronunciation, or speech-sound perception models.
- Audio input, speech recognition, text-to-speech, or live voice.
- A lesson teacher that grades mastery or gives reliable personalized feedback.
- Large-scale English pretraining, broad world knowledge, or capable open-ended conversation.
- Neural image, audio, video or cross-modal pathways.

The byte tokenizer can represent the text of words but does not hear or pronounce them. Future modalities must be integrated into the same unified model lineage rather than implemented as separate independently trained intelligence models.

## 9. Verification

Run on the target device:

```bash
python scripts/check_neural_backend.py
python -m pytest -q
python -m nclm.cli curriculum list
python -m nclm.cli checkpoint-info artifacts/checkpoints/nclm_unified_v0_6.pt
```

The package tests cover curriculum generation, provenance and split isolation, stage filtering and replay, architecture compatibility, and weights-only initialization from a compatible v0.5-format checkpoint. Target-device training speed and model learning quality still require measurement on the user's device.
