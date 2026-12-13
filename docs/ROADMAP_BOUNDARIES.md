# NCLM stage boundaries and next gates

Stage B v0.1 defines the one shared decoder-only Transformer. Stage B v0.2 implements the text-first PyTorch model and byte tokenizer. Stage B v0.3 adds provenance-checked text data loading, document-safe token windows, batching, AdamW training, gradient accumulation/clipping, validation loss and structured run outputs. Stage B v0.4 adds persistent checkpoints and exact resume. Stage B v0.5 adds held-out evaluation, perplexity and text generation. Stage B v0.6 adds an original eight-stage English foundations curriculum and weights-only warm starts, without changing the Transformer architecture or `nclm_unified` lineage.

The v0.6/v0.7 curriculum provides text-based English foundations. Stage 1 Phase 1.1 adds a real handwritten EMNIST ByClass alphabet domain with separate uppercase/lowercase classes and a visual path into the same `nclm_unified` shared Transformer. The visual corpus is not downloaded with source, and recognition quality is unverified until full training and held-out testing are run.

Later work should be kept out of completed milestones and delivered through explicit gates:

- **Stage B v0.7:** expand the language curriculum, data quality, tokenizer/context capacity, and learning evaluation; add reliable mastery metrics before claiming educational progress.
- **Stage 1 Phase 1.2 / later:** validated printed-letter data in a separately tagged visual domain, followed by cross-domain evaluation; do not mix printed and handwritten sample counts.
- **Stage B later:** carefully scoped audio/video pathways and cross-modal objectives integrated into the same shared model, followed by streaming controls; do not create separate intelligence models.
- **Visual robustness:** broader font families, sizes, rotations, backgrounds, out-of-domain photographs/scans, and per-domain error analysis.
- **Persistent memory:** episodic and semantic stores, retrieval evaluation, correction, deletion, conflict handling and retention.
- **Speech and phonetics:** validated grapheme/phoneme resources, audio datasets, speech recognition and text-to-speech evaluation.
- **Visual cognition:** spatial coordinates, relations and diagram generation.
- **Reasoning/verification/world model:** explicit candidate generation, independent checks and bounded prediction experiments.
- **Autonomy/tools:** approved goals, permission boundaries, budgets, cancellation, audit and stop conditions.
- **Neural adaptation:** curated data, replay, regression tests, approval, versioning and rollback.
- **MCR-MoE:** separate research branch with baselines and ablations; never claim it is implemented by the current baseline.

The current neural prototype is small and experimental. The unified model now has text and handwritten visual-letter input pathways, but no demonstrated cross-modal grounding or printed-domain generalization. Its tests establish software contracts, not human-like reasoning, intuition, consciousness, reliable general intelligence or ChatGPT-level capability.
