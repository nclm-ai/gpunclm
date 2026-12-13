"""Phase 1.1 contract tests; tiny in-memory fixtures are not training datasets."""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from nclm.datasets.visual_alphabet import (
    CLASS_CHARS,
    CLASS_LABELS,
    _canonical_byclass_mapping,
    _choose_validation_groups,
    _iter_upright_idx_images,
    _mapping_payload,
    _parse_mapping_text,
    inspect_dataset,
    prepare_emnist,
)
from nclm.evaluation.visual_alphabet import classification_metrics
from nclm.neural.transformer import NCLMUnifiedTransformer, TransformerConfig
from nclm.training.visual_alphabet import (
    VisualTrainingSettings,
    evaluate_visual_alphabet_checkpoint,
    train_visual_alphabet,
    resolve_visual_device,
)
from nclm.training.visual_alphabet_data import VisualAlphabetDataset, load_visual_alphabet_dataset


def _write_idx_images(path: Path, upright_images: list[np.ndarray]) -> None:
    with gzip.open(path, "wb") as stream:
        stream.write(struct.pack(">IIII", 2051, len(upright_images), 28, 28))
        for image in upright_images:
            assert image.shape == (28, 28)
            # EMNIST files hold each image transposed from display orientation.
            stream.write(np.asarray(image, dtype=np.uint8).T.tobytes())


def _write_idx_labels(path: Path, labels: list[int]) -> None:
    with gzip.open(path, "wb") as stream:
        stream.write(struct.pack(">II", 2049, len(labels)))
        stream.write(bytes(labels))


def _tiny_byclass_fixture(root: Path) -> Path:
    raw = root / "raw"
    metadata = root / "metadata"
    raw.mkdir(parents=True)
    metadata.mkdir(parents=True)
    mapping = _mapping_payload(_canonical_byclass_mapping(), "test fixture only")
    (metadata / "class_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
    train_images, train_labels = [], []
    test_images, test_labels = [], []
    for class_index, raw_label in enumerate(range(10, 62)):
        for sample_variant in range(2):
            image = np.full((28, 28), 255, dtype=np.uint8)
            image[2 + class_index % 20, 2 + sample_variant] = 0
            image[3 + class_index % 20, 5 + sample_variant] = 80
            image[10 + sample_variant, 4 + class_index % 19] = 160
            train_images.append(image)
            train_labels.append(raw_label)
        image = np.full((28, 28), 255, dtype=np.uint8)
        image[20 - class_index % 20, 22] = 0
        image[21 - class_index % 20, 19] = 90
        image[5, 2 + class_index % 20] = 170
        test_images.append(image)
        test_labels.append(raw_label)
    # Add a digit to prove raw numeric classes are ignored by the Phase 1.1 view.
    digit = np.full((28, 28), 255, dtype=np.uint8)
    digit[2:10, 3] = 0
    train_images.append(digit)
    train_labels.append(0)
    _write_idx_images(raw / "emnist-byclass-train-images-idx3-ubyte.gz", train_images)
    _write_idx_labels(raw / "emnist-byclass-train-labels-idx1-ubyte.gz", train_labels)
    _write_idx_images(raw / "emnist-byclass-test-images-idx3-ubyte.gz", test_images)
    _write_idx_labels(raw / "emnist-byclass-test-labels-idx1-ubyte.gz", test_labels)
    return root


def _tiny_model() -> NCLMUnifiedTransformer:
    return NCLMUnifiedTransformer(TransformerConfig(
        vocab_size=259,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        head_dimension=8,
        feed_forward_hidden_size=32,
        context_length=64,
        modality_embedding_count=4,
        dropout=0.0,
        architecture_version="0.2.0",
    ))



def test_visual_device_selection_supports_auto_cpu_and_cuda_guard() -> None:
    assert resolve_visual_device("cpu").type == "cpu"
    automatic = resolve_visual_device("auto")
    assert automatic.type in {"cpu", "cuda"}
    if torch.cuda.is_available():
        assert resolve_visual_device("cuda").type == "cuda"
    else:
        with pytest.raises(RuntimeError, match="CUDA was requested"):
            resolve_visual_device("cuda")


def test_exactly_52_distinct_case_sensitive_classes() -> None:
    assert len(CLASS_CHARS) == len(set(CLASS_CHARS)) == 52
    assert len(CLASS_LABELS) == len(set(CLASS_LABELS)) == 52
    assert CLASS_CHARS[:26] == tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert CLASS_CHARS[26:] == tuple("abcdefghijklmnopqrstuvwxyz")
    assert CLASS_CHARS.index("A") != CLASS_CHARS.index("a")
    assert CLASS_CHARS.index("B") != CLASS_CHARS.index("b")


def test_emnist_byclass_mapping_parser_and_source_labels() -> None:
    mapping = _parse_mapping_text("\n".join(f"{i} {code}" for i, code in _canonical_byclass_mapping().items()))
    assert len(mapping) == 62
    payload = _mapping_payload(mapping, "unit-test mapping")
    assert payload["emnist_byclass_label_to_character"]["10"] == "A"
    assert payload["emnist_byclass_label_to_character"]["35"] == "Z"
    assert payload["emnist_byclass_label_to_character"]["36"] == "a"
    assert payload["emnist_byclass_label_to_character"]["61"] == "z"
    with pytest.raises(ValueError):
        _parse_mapping_text("0 48\n1 49")


def test_idx_image_orientation_is_transposed_for_display(tmp_path: Path) -> None:
    expected = np.full((28, 28), 255, dtype=np.uint8)
    expected[2, 9] = 0
    expected[6, 3] = 70
    source = tmp_path / "images.gz"
    _write_idx_images(source, [expected])
    start, batch = next(_iter_upright_idx_images(source))
    assert start == 0
    assert batch.shape == (1, 28, 28)
    assert np.array_equal(batch[0], expected)
    assert batch[0, 2, 9] == 0


def test_prepare_creates_all_52_classes_and_leakage_safe_splits(tmp_path: Path) -> None:
    root = _tiny_byclass_fixture(tmp_path / "dataset")
    report = prepare_emnist(root, validation_ratio=0.5, seed=10)
    assert set(report["class_counts"]["train"]) == set(CLASS_CHARS)
    assert set(report["class_counts"]["validation"]) == set(CLASS_CHARS)
    assert set(report["class_counts"]["test"]) == set(CLASS_CHARS)
    assert report["original_source_counts"]["train_all_labels"] == 105
    assert report["original_source_counts"]["test_all_labels"] == 52
    assert report["class_count_by_split"] == {"train": 52, "validation": 52, "test": 52}
    assert (root / "previews" / "alphabet_samples.png").is_file()
    assert inspect_dataset(root)["visual_domain"] == "handwritten"
    train_rows = [json.loads(line) for line in (root / "manifests" / "train.jsonl").read_text().splitlines()]
    test_rows = [json.loads(line) for line in (root / "manifests" / "test.jsonl").read_text().splitlines()]
    assert train_rows[0]["source_split"] == "train"
    assert test_rows[0]["source_split"] == "test"
    assert train_rows[0]["visual_domain"] == "handwritten"
    assert train_rows[0]["image_width"] == train_rows[0]["image_height"] == 28
    assert "original_label" in train_rows[0] and "original_sample_index" in train_rows[0]
    all_rows = [
        json.loads(line)
        for split in ("train", "validation", "test")
        for line in (root / "manifests" / f"{split}.jsonl").read_text().splitlines()
    ]
    sample_ids = [row["sample_id"] for row in all_rows]
    assert len(sample_ids) == len(set(sample_ids))
    arrays = {
        split: np.load(root / "processed" / f"{split}_images.npy", mmap_mode="r")
        for split in ("train", "validation", "test")
    }
    hashes = {
        split: {hashlib.sha256(image.tobytes()).digest() for image in images}
        for split, images in arrays.items()
    }
    assert not hashes["train"] & hashes["validation"]
    assert not hashes["train"] & hashes["test"]
    assert not hashes["validation"] & hashes["test"]


def test_identical_images_across_case_labels_stay_in_one_split() -> None:
    # Two exact image hashes each contain one uppercase and one lowercase row.
    # The split may not separate equal pixels, but both labels must survive.
    other_labels = [value for raw in range(11, 62) if raw != 36 for value in (raw, raw)]
    labels = np.asarray([10, 36, 10, 36] + other_labels)
    groups: dict[bytes, list[int]] = {b"same-1": [0, 1], b"same-2": [2, 3]}
    cursor = 4
    for raw in range(11, 62):
        if raw == 36:
            continue
        groups[f"{raw}-1".encode()] = [cursor]
        groups[f"{raw}-2".encode()] = [cursor + 1]
        cursor += 2
    validation, totals, validation_counts = _choose_validation_groups(
        groups, labels, validation_ratio=0.5, seed=17
    )
    assert validation <= set(groups)
    assert totals[10] == totals[36] == 2
    assert validation_counts[10] == validation_counts[36] == 1
    assert sum(digest in validation for digest in (b"same-1", b"same-2")) == 1


def test_dataset_loader_dimensions_labels_and_corrupt_manifest_handling(tmp_path: Path) -> None:
    root = _tiny_byclass_fixture(tmp_path / "dataset")
    prepare_emnist(root, validation_ratio=0.5, seed=2)
    dataset = load_visual_alphabet_dataset(root, "train")
    image, label = dataset[0]
    assert image.shape == (1, 28, 28)
    assert image.dtype == torch.float32
    assert 0.0 <= float(image.min()) <= float(image.max()) <= 1.0
    assert 0 <= label < 52
    bad_manifest = root / "manifests" / "bad.jsonl"
    bad_manifest.write_text('{"sample_id":"bad"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing manifest fields"):
        VisualAlphabetDataset(bad_manifest)
    corrupt_shard = root / "processed" / "train_images.npy"
    np.save(corrupt_shard, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="Invalid image array dimensions/dtype"):
        load_visual_alphabet_dataset(root, "train")


def test_model_visual_path_uses_shared_transformer_and_keeps_text_forward() -> None:
    model = _tiny_model()
    images = torch.rand(3, 1, 28, 28)
    logits = model.forward_visual(images)
    assert logits.shape == (3, 52)
    logits.sum().backward()
    assert model.layers[0].attention.q_proj.weight.grad is not None
    text_logits = model(torch.tensor([[257, 65, 258]], dtype=torch.long))
    assert text_logits.shape == (1, 3, 259)


def test_legacy_text_only_state_dict_loads_without_losing_text_compatibility() -> None:
    original = _tiny_model()
    legacy_state = {key: value.clone() for key, value in original.state_dict().items() if not key.startswith("visual_")}
    restored = _tiny_model()
    result = restored.load_state_dict(legacy_state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    for key, value in legacy_state.items():
        assert torch.equal(restored.state_dict()[key], value)


def test_evaluation_metrics_include_macro_scores_confusion_and_case_pairs() -> None:
    targets = list(range(52))
    report = classification_metrics(targets, targets, loss=0.25)
    assert report["accuracy"] == 1.0
    assert report["macro_precision"] == report["macro_recall"] == report["macro_f1"] == 1.0
    assert report["loss"] == 0.25
    assert report["confusion_matrix"]["matrix"][0][0] == 1
    assert report["per_class_accuracy"]["a"] == 1.0
    for pair in ("O_vs_o", "C_vs_c", "S_vs_s", "P_vs_p", "W_vs_w", "X_vs_x", "I_vs_l"):
        assert pair in report["case_distinction_checks"]


def test_visual_training_checkpoint_resume_and_prediction_evaluation(tmp_path: Path, capsys) -> None:
    root = _tiny_byclass_fixture(tmp_path / "dataset")
    prepare_emnist(root, validation_ratio=0.5, seed=4)
    checkpoint = tmp_path / "visual.pt"
    first_settings = VisualTrainingSettings(
        batch_size=52, learning_rate=0.001, weight_decay=0.0, epochs=1,
        seed=23, balanced_sampling=False, device="cpu",
    )
    first = train_visual_alphabet(_tiny_model(), root, settings=first_settings, checkpoint_path=checkpoint)
    assert first["optimizer_steps"] == 1
    assert checkpoint.is_file()
    resumed_settings = VisualTrainingSettings(
        batch_size=52, learning_rate=0.001, weight_decay=0.0, epochs=2,
        seed=23, balanced_sampling=False, device="auto",
    )
    second = train_visual_alphabet(
        _tiny_model(), root, settings=resumed_settings,
        checkpoint_path=checkpoint, resume_from=checkpoint,
    )
    assert second["start_epoch"] == 1
    assert second["completed_epochs"] == 2
    evaluation = evaluate_visual_alphabet_checkpoint(_tiny_model(), checkpoint, root, batch_size=52)
    assert evaluation["validation"]["sample_count"] == 52
    assert evaluation["test"]["sample_count"] == 52
    assert "confusion_matrix" in evaluation["test"]

    progress_output = capsys.readouterr().out
    assert "[train] Epoch 1/1 started." in progress_output
    assert "[train/epoch 1/1]" in progress_output
    assert "[validation/epoch 1]" in progress_output
    assert "[checkpoint] Epoch 1 saved:" in progress_output
    assert "[evaluate/test]" in progress_output

    # Exercise the public CLI image-prediction path with the trained checkpoint.
    from dataclasses import asdict
    from PIL import Image, ImageDraw
    from nclm.cli import main

    config_path = tmp_path / "visual_config.json"
    config_path.write_text(json.dumps({
        "task": "stage1_phase1_1_visual_alphabet",
        "model": asdict(_tiny_model().config),
    }), encoding="utf-8")
    image_path = tmp_path / "letter.png"
    sample_image = Image.new("L", (28, 28), 255)
    ImageDraw.Draw(sample_image).line((5, 22, 14, 3, 23, 22), fill=0, width=2)
    sample_image.save(image_path)
    assert main([
        "visual-alphabet", "predict", str(image_path),
        "--checkpoint", str(checkpoint), "--config", str(config_path),
    ]) == 0
    cli_output = capsys.readouterr().out
    prediction = json.loads(cli_output[cli_output.index("{"):])
    assert prediction["predicted_character"] in CLASS_CHARS
    assert len(prediction["top_k"]) == 5


def test_phase_cli_and_full_smoke_configs_are_wired() -> None:
    from nclm.cli import _load_visual_alphabet_config, build_parser

    parser = build_parser()
    for command in ("download", "prepare", "inspect", "train", "evaluate", "predict"):
        argv = ["visual-alphabet", command]
        if command == "predict":
            argv += ["letter.png", "--checkpoint", "model.pt"]
        elif command == "evaluate":
            argv += ["--checkpoint", "model.pt"]
        args = parser.parse_args(argv)
        assert callable(args.func)
    for config_path in (
        Path("configs/stage1_phase1_1_visual_alphabet.json"),
        Path("configs/stage1_phase1_1_visual_alphabet_smoke.json"),
    ):
        payload, config = _load_visual_alphabet_config(config_path)
        assert payload["task"] == "stage1_phase1_1_visual_alphabet"
        assert len(payload["classes"]) == len({row["character"] for row in payload["classes"]}) == 52
        assert config.model_lineage == "nclm_unified"
        assert payload["evaluation"]["metrics"]


def test_training_refuses_to_overwrite_existing_checkpoint(tmp_path: Path) -> None:
    root = _tiny_byclass_fixture(tmp_path / "dataset")
    prepare_emnist(root, validation_ratio=0.5, seed=5)
    checkpoint = tmp_path / "existing.pt"
    checkpoint.write_bytes(b"leave this file alone")
    settings = VisualTrainingSettings(batch_size=52, epochs=1, balanced_sampling=False)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        train_visual_alphabet(_tiny_model(), root, settings=settings, checkpoint_path=checkpoint)
    assert checkpoint.read_bytes() == b"leave this file alone"
