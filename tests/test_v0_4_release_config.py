"""Tests for the integrated NCLM v0.4 LV0 release configuration."""
from __future__ import annotations

import json
from pathlib import Path

from nclm import __version__
from nclm.neural.transformer import TransformerConfig
from nclm.training.loop import TrainingConfig
from scripts.prepare_lv0_tinystories import _split_for_text

ROOT = Path(__file__).resolve().parents[1]


def test_package_version_is_v0_4_1() -> None:
    assert __version__ == "0.4.1"


def test_v0_4_keeps_v0_3_transformer_architecture() -> None:
    v03 = TransformerConfig.from_json(ROOT / "configs" / "nclm_v0_3.json")
    v04 = TransformerConfig.from_json(ROOT / "configs" / "nclm_v0_4.json")
    assert v04 == v03
    assert v04.model_lineage == "nclm_unified"


def test_v0_4_config_uses_auto_device_and_checkpoint_settings() -> None:
    config_path = ROOT / "configs" / "nclm_v0_4.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    training = TrainingConfig.from_json(config_path)
    assert training.device == "auto"
    assert payload["runtime"]["text_trainer_device_support"] == ["cpu", "cuda"]
    assert payload["milestone"] == "v0.4"
    assert payload["learning_version"] == "LV0"
    assert payload["checkpoint"]["save_every_steps"] == 5
    assert payload["checkpoint"]["atomic_write"] is True


def test_tinystories_split_assignment_is_deterministic() -> None:
    text = "A small example story used to test deterministic splitting."
    assert _split_for_text(text, 20261215) == _split_for_text(text, 20261215)
    assert _split_for_text(text, 20261215) in {"train", "validation", "test"}


def test_tinystories_preparer_writes_valid_provenance_manifest(tmp_path, monkeypatch) -> None:
    import sys
    import types

    from nclm.training.text_data import load_text_manifest
    from scripts.prepare_lv0_tinystories import prepare

    fake_rows = [{"text": f"A unique synthetic test story number {index}."} for index in range(100)]
    fake_datasets = types.SimpleNamespace(
        load_dataset=lambda dataset_id, split, streaming, revision: iter(fake_rows)
    )
    fake_hub = types.SimpleNamespace(
        HfApi=lambda: types.SimpleNamespace(
            dataset_info=lambda dataset_id: types.SimpleNamespace(sha="f" * 40)
        )
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    output = tmp_path / "lv0_tiny"
    report = prepare(output, max_records=100, seed=20261215, overwrite=False)
    corpus = load_text_manifest(output / "manifest.jsonl")

    assert len(corpus.documents) == 100
    assert set(item.split for item in corpus.documents) == {"train", "validation", "test"}
    assert report["license_review_status"] == "USER_REVIEW_REQUIRED"
    assert report["dataset_revision"] == "f" * 40
    assert len(report["manifest_sha256"]) == 64


def test_v0_4_1_keeps_v0_4_transformer_architecture_and_uses_long_run_intervals() -> None:
    v04 = TransformerConfig.from_json(ROOT / "configs" / "nclm_v0_4.json")
    v041 = TransformerConfig.from_json(ROOT / "configs" / "nclm_v0_4_1.json")
    payload = json.loads((ROOT / "configs" / "nclm_v0_4_1.json").read_text(encoding="utf-8"))
    training = TrainingConfig.from_json(ROOT / "configs" / "nclm_v0_4_1.json")
    assert v041 == v04
    assert training.batch_size_sequences == 2
    assert training.gradient_accumulation_steps == 2
    assert training.precision == "fp32"
    assert training.validation_interval_steps == 100
    assert payload["checkpoint"]["save_every_steps"] == 100
    assert payload["model_version"] == "0.4.1"
    assert payload["architecture"]["model_lineage"] == "nclm_unified"
