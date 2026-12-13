# NCLM engineering milestone register

This is the active software-development register for the unified NCLM project. It replaces the former Stage A / Stage B numbered foundation roadmap. Do not mix software milestones with the separate learning-curriculum stage numbers in the reference documents.

## Active milestone register

| Version | Development milestone | Scope | Status |
|---|---|---|---|
| **v0.1** | **Unified neural architecture** | Define one unified model lineage, one shared neural backbone, tensor/token contracts, initial text-first path, modality integration boundaries, and engineering constraints. | **Complete** |
| **v0.2** | **Text Transformer** | Implement the PyTorch decoder-only Transformer, UTF-8 byte tokenizer, causal attention, RoPE, RMSNorm, SwiGLU blocks, tied text embeddings, and next-token loss. | **Complete** |
| **v0.3** | **Text-training foundation** | Add provenance-aware text manifests, split isolation, token windows, padded batches, AdamW training, gradient accumulation/clipping, validation loss, metrics and structured logs. | **Final baseline** |
| **v0.4** | **Checkpointing, saving, loading, recovery and reproducible training** | Persist and restore the complete training state, validate integrity/compatibility, recover interrupted runs, and verify resumed-vs-uninterrupted reproducibility. | **Next engineering milestone** |

## v0.3 final boundary

The v0.3 baseline is a small CPU-first text-training system using the same `nclm_unified` model implemented in v0.2. The default training path writes metrics and structured logs. It does not require checkpointing to run. Checkpoint functionality present in this source snapshot is retained as v0.4 implementation groundwork and is not used by the default v0.3 run.

The model's configured architecture remains `0.2.0`; v0.3 is a software/training-pipeline milestone, not a new model architecture. The current reference model has 1,090,048 trainable parameters, a 259-ID UTF-8 byte vocabulary, hidden size 128, four Transformer layers, four attention heads, and context length 128.

## v0.3 exit evidence

- The v0.1 architecture contract and v0.2 model tests pass.
- Text manifests require provenance, license/permission metadata, and document/source-group split isolation.
- Exact duplicate content is rejected across splits.
- UTF-8 tokenization, document-safe context windows, padding and attention masks work.
- A CPU training step updates model parameters with finite loss and gradients.
- Validation loss is computed only from the validation split.
- Metrics JSON and structured JSONL events are written successfully.
- The bundled smoke corpus is small, project-authored, and used only for pipeline verification; it is not a language-capability benchmark.

## v0.4 acceptance gate

v0.4 is not complete until all of the following are demonstrated:

1. Save and restore model weights and optimizer state.
2. Restore epoch, global step, batch position and scheduler state.
3. Restore the supported random-number generator states.
4. Store and validate architecture, tokenizer, data-manifest and training-configuration identity.
5. Write checkpoints atomically and detect corruption before loading.
6. Reject incompatible checkpoints rather than silently starting a new run.
7. Resume in a fresh process from the exact saved position.
8. Compare a controlled interrupted/resumed run with an uninterrupted reference run.
9. Re-run the complete test suite and record environment/device information.

The uploaded source already contains a checkpoint manager and resume-aware training code from the earlier foundation branch. That code is a candidate implementation for v0.4; it must pass this new acceptance gate before v0.4 is released.

## Separate workstreams

- **Visual alphabet research:** retained under `docs/experiments/visual_alphabet/`. It uses an image input pathway in the same `NCLMUnifiedTransformer`, but it is not evidence of joint text-image training or a completed multimodal release.
- **Legacy Stage A baseline and older curriculum experiments:** retained for reproducibility/compatibility in the source snapshot. Their old version labels are archived and are not active engineering milestones.
- **Multimodal target architecture and learning-stage references:** retained under `docs/reference/`. These describe proposed goals, not completed implementation.

No v0.5+ engineering milestones are assigned in this register. They will be defined only after v0.4 is accepted.
