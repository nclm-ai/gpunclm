# NCLM — Stage B v0.3: Text Training Pipeline

**Status:** Training pipeline implemented; target-device validation is required  
**Model lineage:** `nclm_unified`  
**Model architecture:** unchanged from Stage B v0.2 (`0.2.0`)  
**Runtime target:** CPU-first, including supported Termux/PyTorch CPU installations

Stage B v0.3 adds data ingestion, provenance checks, token-window creation, batching, and an AdamW training loop around the **same** `NCLMUnifiedTransformer` created in v0.2. It does not create a second model or a separately trained reasoning model.

## 1. What v0.3 implements

- JSONL text manifest with required source, license and permission metadata.
- UTF-8 document loading with path traversal protection.
- Document/source-group split isolation.
- Exact duplicate-content detection across splits.
- UTF-8 byte tokenization and context-sized next-token windows.
- One-token overlap between successive windows from the same long document.
- Dynamic padding and boolean attention masks.
- AdamW optimizer and reproducible CPU-side random seeding.
- Gradient accumulation weighted by valid next-token count.
- Gradient clipping and optional linear learning-rate warmup.
- Validation loss at a configurable interval.
- Structured JSONL training events and a JSON metrics report.
- A dedicated `train-neural` CLI command, separate from Stage A's existing `train` command.

The Stage B v0.2 model dimensions and parameter count are unchanged: 1,090,048 trainable parameters in the default configuration.

## 2. One model, updated in place

```text
JSONL manifest + UTF-8 text files
                 |
                 v
       Provenance/split checks
                 |
                 v
       UTF-8 ByteTokenizer
                 |
                 v
   Context windows + padded batches
                 |
                 v
+---------------------------------------+
|        ONE NCLM UNIFIED MODEL         |
|                                       |
|      Existing v0.2 Transformer       |
|       1,090,048 parameters           |
|       model_lineage: nclm_unified    |
+---------------------------------------+
                 |
                 v
        Next-token cross-entropy
                 |
                 v
   Gradient accumulation + clipping
                 |
                 v
             AdamW
                 |
                 v
     Same model parameters updated
                 |
                 +----> Validation loss
                 +----> JSONL logs / metrics JSON
```

The architecture itself is still `0.2.0`. Version `0.3` identifies the data/training pipeline milestone, not a new model architecture.

## 3. Text manifest format

The manifest is UTF-8 JSON Lines: one JSON object per document. Every record must contain:

| Field | Meaning |
|---|---|
| `document_id` | Unique stable ID for the document |
| `text_file` | Relative path to the UTF-8 text file, inside the manifest directory |
| `split` | `train`, `validation`, or `test` |
| `source_group` | Group identifying a common source, such as a book, website collection or author corpus |
| `source` | Human-readable origin/provenance description |
| `license` | License identifier or clearly described permission status |
| `permission_basis` | Why this project is allowed to use the text |

Example:

```json
{"document_id":"book-chapter-01","text_file":"texts/chapter-01.txt","split":"train","source_group":"book-example-a","source":"Example book, chapter 1","license":"CC-BY-4.0","permission_basis":"License permits reuse with attribution"}
```

Use accurate information. Do not label material public domain or open licensed unless that status is verified. If the project wrote the material itself, say so in `source` and `permission_basis` and use the applicable project license.

### Split and leakage rules

- Every document must have an explicit split before training.
- All documents with the same `source_group` must remain in one split.
- Identical UTF-8 file content cannot appear in different splits.
- The loader requires both train and validation documents.
- The CLI trains only from `train` and calculates progress only from `validation`.
- `test` documents are loaded for manifest integrity but never passed to the trainer. Held-out test evaluation belongs to a later milestone.

A source group should be broad enough to keep closely related documents together. For example, chapters from the same book should not be divided between training and validation.

## 4. Sample data included

`datasets/text_sample/` contains a tiny project-authored example corpus with separate train, validation and test documents. It exists only to test the software path. It is far too small to teach useful language ability and must not be described as a language-training corpus.

For real experiments, create a new manifest and text directory. Keep private/local corpora out of Git unless there is a deliberate rights and privacy review. The starter configuration is deliberately small for a first CPU smoke test.

## 5. Token windows and batches

Each document is encoded with `ByteTokenizer` and receives BOS/EOS markers. Documents are never concatenated together. Long documents are divided into windows no longer than the model context length; adjacent windows overlap by one token so the next-token target at the boundary is retained. Every window carries its document ID, source group and split.

Batches are padded to the longest sequence in that batch. The attention mask marks actual tokens, and the v0.2 `next_token_loss` ignores padded targets. Gradient accumulation combines multiple micro-batches into one optimizer update and weights each micro-batch by its number of valid prediction targets.

## 6. Training command

Check the local backend first:

```bash
python scripts/check_neural_backend.py
```

Then run the small sample training test:

```bash
python -m nclm.cli train-neural --max-steps 2
```

Run the configured starter experiment (10 optimizer steps):

```bash
python -m nclm.cli train-neural
```

Use a different manifest/config explicitly:

```bash
python -m nclm.cli train-neural \
  --manifest datasets/my_corpus/manifest.jsonl \
  --config configs/stage_b_v0_3.json \
  --max-steps 20
```

The command writes:

- `artifacts/training/stage_b_v0_3_metrics.json` — run settings, dataset fingerprint/counts, per-step train loss and periodic validation loss.
- `logs/stage_b_training.jsonl` — start, step, validation and completion events.

These files are ignored/generated experiment outputs; do not commit private corpus data or sensitive logs.

## 7. Important checkpoint boundary

**v0.3 does not save model weights or optimizer state.** The CLI creates one unified model, updates its parameters in memory, writes metrics/logs, and then exits. When the process exits, those updated parameters are not retained. The JSON metrics report is not a checkpoint and cannot be loaded as a model.

Complete model checkpoint serialization, tokenizer/architecture metadata validation, optimizer-state saving and resume are reserved for Stage B v0.4. That boundary is deliberate so checkpoint compatibility can be designed and tested as its own milestone.

## 8. CPU and Termux guidance

The default training setup is deliberately conservative:

| Setting | Default |
|---|---:|
| Device | CPU |
| Sequences per micro-batch | 2 |
| Gradient accumulation | 2 |
| Effective sequences per optimizer update | Up to 4 (last group may be partial; target-token count is weighted) |
| Context length | 128 tokens |
| Optimizer steps | 10 |
| Learning rate | 0.0001 |
| Gradient clip norm | 1.0 |

Start with the included sample manifest and a few steps. Training time depends on device CPU speed, RAM, PyTorch build and corpus size. This is a prototype smoke-test path, not a practical way to pretrain a large language model on a phone. Do not start with a massive corpus on Termux.

## 9. Verification

Run:

```bash
python -m pytest
python scripts/check_neural_backend.py
```

The v0.3 tests cover manifest requirements, split leakage prevention, duplicate-content checks, path traversal protection, token windows, padding, reproducible batching, parameter updates, gradient/optimizer execution, validation metrics and logs. The full suite must preserve all Stage A and v0.2 tests.

A passing test suite confirms code behavior. It does not show that the model has learned useful language, that a tiny sample generalizes, or that the model is comparable to ChatGPT.

## 10. Not implemented

- Model/optimizer checkpoint save, load and resume (v0.4).
- Held-out test evaluation and perplexity reporting (later milestone).
- Text generation, sampling, conversational runtime or streaming.
- Neural image, audio or video pathways.
- Real-time voice or interruption handling.
- Persistent semantic/episodic memory.
- Automatic online weight updates.
