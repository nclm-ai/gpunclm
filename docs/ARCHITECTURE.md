# Stage A architecture

```text
Local image file
      |
      v
NCLM-01 Perception adapter ----> percept metadata (source, dimensions, SHA-256)
      |
      v
Visual feature extractor
      |
      v
Nearest-centroid baseline (NCLM-04 minimal model adapter)
      |
      +----> Prediction response (label / uncertainty / abstention)
      |
      +----> Cognitive task state (NCLM-02 minimal)
      |
      +----> Bounded working memory (NCLM-05 working-memory slice)
      |
      +----> Learning record + structured event log
      |
      v
Evaluation harness (train / validation / held-out test)
```

## Mapping to the master architecture

- NCLM-01: local image input adapter; only the image modality is enabled.
- NCLM-02: serializable state for one current user-driven task.
- NCLM-03: not implemented as an independent scheduler; command dispatch is direct and bounded.
- NCLM-04: a simple non-neural nearest-centroid classifier acts as the first baseline/model adapter. It is not the proposed MCR-MoE engine.
- NCLM-05: bounded volatile working memory plus append-only learning records. No semantic or episodic retrieval system yet.
- NCLM-06/07/08: deferred to later phases.
- NCLM-09: only basic visual feature representation for recognition; spatial reasoning and diagram rendering are deferred.
- NCLM-10: no external actions; local read-only image input only.
- NCLM-11: captures evaluation/inference experiences as traceable records; no automatic model training from those records.
- NCLM-12/13: deferred. No autonomous loop or self-modifying model.

## Prediction semantics

The score is produced by a softmax over negative standardized centroid distances. It is a ranking aid, not a calibrated probability. A validation-derived distance threshold enables an out-of-distribution abstention path. A prediction marked `abstained: true` has no asserted label.


# Stage B unified neural model and training pipeline

Stage B v0.2 implements the text-first `NCLMUnifiedTransformer`. Stage B v0.3 connects a provenance-aware text corpus to that same model: document split checks -> UTF-8 byte tokenization -> context windows and padded batches -> next-token loss -> gradient accumulation/clipping -> AdamW updates. Validation uses the separately assigned validation split. The architecture remains version `0.2.0` and the single model lineage remains `nclm_unified`; v0.3 does not create independent language/reasoning/vision models.

The CLI's `train-neural` command writes metrics and JSONL events but intentionally does not persist model weights or optimizer state. Complete checkpoint save/load and resume are reserved for Stage B v0.4. Image, audio and video neural input pathways are not active yet.
