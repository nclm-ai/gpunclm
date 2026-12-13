from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nclm.curriculum.stage1_foundation import (
    STAGE1_UNITS,
    Stage1EvalTask,
    build_stage1_evaluation_tasks,
    build_stage1_foundation,
    stage1_curriculum_summary,
)
from nclm.evaluation.stage1_foundation import (
    _score_options, _score_single_byte_tasks, evaluate_stage1_skills,
)
from nclm.neural.tokenizer import ByteTokenizer
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.training.text_data import build_split_sequences, load_text_manifest


ROOT = Path(__file__).resolve().parents[1]
V07_CONFIG = ROOT / "configs" / "stage_b_v0_7.json"


def _small_model() -> NCLMUnifiedTransformer:
    return NCLMUnifiedTransformer(TransformerConfig(
        vocab_size=259,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        head_dimension=8,
        feed_forward_hidden_size=32,
        context_length=128,
        modality_embedding_count=4,
        dropout=0.0,
    ))


def test_stage1_has_ten_complete_units_and_expected_scope() -> None:
    summary = stage1_curriculum_summary()
    assert len(STAGE1_UNITS) == 10
    assert summary["unit_count"] == 10
    assert summary["core_coverage"]["uppercase_letters"] == 26
    assert summary["core_coverage"]["lowercase_letters"] == 26
    assert summary["core_coverage"]["digits"] == 10
    assert summary["core_coverage"]["ascii_printable_range"] == "U+0020 through U+007E"
    assert "pixel-level recognition" in " ".join(summary["limitations"])


def test_stage1_build_is_split_safe_and_loads_with_existing_manifest_loader(tmp_path: Path) -> None:
    out = tmp_path / "stage1"
    result = build_stage1_foundation(out)
    corpus = load_text_manifest(out / "manifest.jsonl")

    assert result["document_count"] == 30
    assert result["documents_by_split"] == {"train": 10, "validation": 10, "test": 10}
    assert len(corpus.documents) == 30
    assert {item.curriculum_stage for item in corpus.documents} == {1}
    assert all(item.source and item.license and item.permission_basis for item in corpus.documents)

    groups = {
        split: {item.source_group for item in corpus.split_documents(split)}
        for split in ("train", "validation", "test")
    }
    assert groups["train"].isdisjoint(groups["validation"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])


def test_stage1_training_corpus_covers_all_ten_units_and_symbol_families(tmp_path: Path) -> None:
    out = tmp_path / "stage1"
    build_stage1_foundation(out)
    corpus = load_text_manifest(out / "manifest.jsonl")
    train_text = "\n".join(item.text for item in corpus.split_documents("train"))
    assert "A is an uppercase English letter" in train_text
    assert "lowercase a" in train_text
    assert "vowel" in train_text and "consonant" in train_text
    assert "number name zero" in train_text
    assert "plus sign" in train_text
    assert "question mark" in train_text
    assert "backslash" in train_text
    assert "Unicode lesson" in train_text
    assert "Pattern lesson" in train_text
    assert "Mixed-character fact" in train_text


def test_stage1_sequences_are_stage_one_only_and_test_is_held_out(tmp_path: Path) -> None:
    out = tmp_path / "stage1"
    build_stage1_foundation(out)
    corpus = load_text_manifest(out / "manifest.jsonl")
    train = build_split_sequences(corpus, "train", context_length=128, through_stage=1)
    validation = build_split_sequences(corpus, "validation", context_length=128, through_stage=1)
    test = build_split_sequences(corpus, "test", context_length=128, through_stage=1)
    assert train and validation and test
    assert all(item.split == "train" and item.curriculum_stage == 1 for item in train)
    assert all(item.split == "validation" for item in validation)
    assert all(item.split == "test" for item in test)


def test_stage1_test_sequence_patterns_are_absent_from_training_documents(tmp_path: Path) -> None:
    out = tmp_path / "stage1"
    build_stage1_foundation(out)
    corpus = load_text_manifest(out / "manifest.jsonl")
    train_text = "\n".join(item.text for item in corpus.split_documents("train"))
    test_patterns = [
        task.prompt.split("pattern ", 1)[1].split(". Next item:", 1)[0]
        for task in build_stage1_evaluation_tasks("test")
        if task.unit_id == "sequences_and_patterns"
    ]
    assert len(test_patterns) == 9
    assert all(pattern not in train_text for pattern in test_patterns)


def test_stage1_evaluation_tasks_cover_all_units_and_use_equal_byte_length_options() -> None:
    for split in ("validation", "test"):
        tasks = build_stage1_evaluation_tasks(split)
        assert tasks
        assert {item.unit_id for item in tasks} == {item.unit_id for item in STAGE1_UNITS}
        assert all(item.answer in item.options for item in tasks)
        assert all(len({len(option.encode("utf-8")) for option in item.options}) == 1 for item in tasks)
        assert all(item.split == split for item in tasks)


def test_batched_single_byte_scoring_matches_individual_candidate_scoring() -> None:
    model = _small_model().eval()
    tokenizer = ByteTokenizer()
    tasks = (
        Stage1EvalTask("one", "uppercase_alphabet", "Next after A: ", ("B", "C", "D"), "B", "test"),
        Stage1EvalTask("two", "digits_and_numbers", "Digit after 8: ", ("9", "0", "1"), "9", "test"),
        Stage1EvalTask("three", "punctuation", "Mark for a question: ", ("?", "!"), "?", "test"),
    )
    batched = _score_single_byte_tasks(model, tasks, tokenizer, batch_size=2)
    for task in tasks:
        individual = _score_options(model, task.prompt, task.options, tokenizer)
        for option in task.options:
            assert batched[task.task_id][option] == pytest.approx(individual[option], abs=1e-5)


def test_candidate_scoring_and_skill_evaluation_restore_model_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _small_model()
    tokenizer = ByteTokenizer()
    direct_scores = _score_options(model, "The next letter after A is: ", ("B", "C", "D"), tokenizer)
    assert set(direct_scores) == {"B", "C", "D"}
    assert all(torch.isfinite(torch.tensor(value)) for value in direct_scores.values())

    from nclm.evaluation import stage1_foundation as evaluation_module
    monkeypatch.setattr(evaluation_module, "build_stage1_evaluation_tasks", lambda split: (
        Stage1EvalTask("task-1", "uppercase_alphabet", "Capital A has small form: ", ("a", "b"), "a", split),
        Stage1EvalTask("task-2", "digits_and_numbers", "Digit after 1: ", ("2", "3"), "2", split),
    ))
    model.train()
    report = evaluate_stage1_skills(model, split="test")
    assert report["task_count"] == 2
    assert set(report["per_unit"]) == {"uppercase_alphabet", "digits_and_numbers"}
    assert model.training is True


def test_v07_preserves_v06_unified_architecture_and_parameter_count() -> None:
    from nclm.neural.transformer import TransformerConfig

    v06 = TransformerConfig.from_json(ROOT / "configs" / "stage_b_v0_6.json")
    v07 = TransformerConfig.from_json(V07_CONFIG)
    assert v06 == v07
    model = NCLMUnifiedTransformer(v07)
    assert model.config.model_lineage == "nclm_unified"
    assert model.parameter_count == 1_090_048


def test_cli_exposes_foundation_and_epoch_commands() -> None:
    from nclm.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["train-neural", "--epochs", "5", "--config", str(V07_CONFIG)])
    assert args.epochs == 5
    assert args.func.__name__ == "_cmd_train_neural"
    foundation_args = parser.parse_args(["foundation", "build", "--out", "tmp-stage1"])
    assert foundation_args.func.__name__ == "_cmd_foundation_build"
