# v0.3 — Text-training foundation

**Status:** Final baseline for the current source release.

## Deliverable

Connect a provenance-aware text corpus to the exact v0.2 `NCLMUnifiedTransformer` and train the same model lineage with next-token prediction.

## Implemented capabilities

- JSONL document manifest with stable document IDs, source groups, split, source, license and permission basis.
- UTF-8 loading with path-traversal protection.
- Source-group split isolation and exact duplicate-content rejection across splits.
- UTF-8 byte tokenization, BOS/EOS handling and context-sized document windows.
- Dynamic padding and attention masks; documents are never concatenated across boundaries.
- AdamW optimization, CPU random seeding, gradient accumulation weighted by valid targets, gradient clipping and optional linear warmup.
- Periodic validation loss using the validation split only.
- Metrics JSON and structured JSONL training events.
- Dedicated `train-neural` CLI path.

## Default smoke configuration

`configs/nclm_v0_3.json` uses CPU, micro-batch size 2, gradient accumulation 2, context length 128, learning rate `0.0001`, gradient clipping 1.0 and 10 optimizer steps. These settings verify the training software path; they are not tuned for language quality.

## Final boundary

The standard v0.3 command saves metrics and logs but does not persist model weights or optimizer state. The checkpoint manager and resume support in the source tree are retained as v0.4 groundwork and are opt-in; they are not part of the default v0.3 baseline.

## Acceptance evidence

- Manifest, source isolation, duplicate, path-safety and sequence-window tests pass.
- Training performs a finite optimizer update and produces validation metrics.
- Metrics and event logs are valid and reproducible under the controlled CPU test setup.
- The complete active test suite passes.

A passing pipeline test proves software behavior, not broad language competence. The bundled smoke corpus is not a capability benchmark.
