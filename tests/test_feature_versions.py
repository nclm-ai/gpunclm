import json

import numpy as np
import pytest

from nclm.evaluation.data import load_examples
from nclm.neural.classifier import ModelError, NearestCentroidClassifier
from nclm.visual_cognition.features import (
    FEATURE_VERSION_V1,
    FEATURE_VERSION_V2,
    extract_features,
    extract_features_v1,
    extract_features_v2,
    extract_features_for_version,
    extract_geometry_features,
)


def _wide_rectangle():
    pixels = np.ones((32, 32), dtype=np.float32)
    pixels[12:20, 8:24] = 0.0
    return pixels


def _tall_rectangle():
    pixels = np.ones((32, 32), dtype=np.float32)
    pixels[8:24, 12:20] = 0.0
    return pixels


def test_v1_default_is_unchanged_and_has_504_features():
    pixels = _wide_rectangle()
    original_versioned = extract_features_v1(pixels)
    backward_compatible = extract_features(pixels)
    assert original_versioned.shape == (504,)
    np.testing.assert_array_equal(backward_compatible, original_versioned)


def test_v2_has_511_features_and_preserves_exact_v1_prefix():
    pixels = _wide_rectangle()
    v1 = extract_features_v1(pixels)
    v2 = extract_features_v2(pixels)
    assert v2.shape == (511,)
    np.testing.assert_array_equal(v2[:504], v1)


def test_geometry_descriptors_for_centered_wide_rectangle():
    geometry = extract_geometry_features(_wide_rectangle())
    assert geometry.shape == (7,)
    assert geometry[0] == pytest.approx(2.0)
    assert geometry[1] == pytest.approx(0.125)
    assert geometry[2] == pytest.approx(0.125)
    assert geometry[3] == pytest.approx(1.0)
    assert geometry[4] == pytest.approx(1.0)
    assert geometry[5] == pytest.approx(0.5)
    assert geometry[6] == pytest.approx(0.5)


def test_geometry_captures_position_and_aspect_ratio():
    wide = extract_geometry_features(_wide_rectangle())
    tall = extract_geometry_features(_tall_rectangle())
    assert wide[0] == pytest.approx(2.0)
    assert tall[0] == pytest.approx(0.5)

    shifted = np.ones((32, 32), dtype=np.float32)
    shifted[2:10, 2:18] = 0.0
    shifted_geometry = extract_geometry_features(shifted)
    assert shifted_geometry[5] < 0.5
    assert shifted_geometry[6] < 0.5


def test_blank_image_geometry_is_finite_and_deterministic():
    blank = np.ones((32, 32), dtype=np.float32)
    geometry = extract_geometry_features(blank)
    np.testing.assert_allclose(
        geometry,
        np.asarray([1.0, 0.0, 0.0, 1.0, 1.0, 0.5, 0.5]),
    )
    assert np.isfinite(geometry).all()


def test_geometry_rejects_bad_input():
    with pytest.raises(ValueError, match="2D grayscale"):
        extract_geometry_features(np.ones((32, 32, 3), dtype=np.float32))
    bad = np.ones((32, 32), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        extract_geometry_features(bad)


def test_unknown_feature_version_is_rejected():
    with pytest.raises(ValueError, match="Unsupported feature version"):
        extract_features_for_version(_wide_rectangle(), "unknown-version")


@pytest.mark.parametrize(
    "feature_version, expected_dimension",
    [(FEATURE_VERSION_V1, 504), (FEATURE_VERSION_V2, 511)],
)
def test_model_save_load_and_pixel_prediction_use_its_feature_version(
    tmp_path, feature_version, expected_dimension
):
    wide = _wide_rectangle()
    tall = _tall_rectangle()
    wide_features = extract_features_for_version(wide, feature_version)
    tall_features = extract_features_for_version(tall, feature_version)
    assert wide_features.shape == (expected_dimension,)
    assert tall_features.shape == (expected_dimension,)

    examples = [("wide", wide_features), ("tall", tall_features)]
    model = NearestCentroidClassifier.fit(
        examples,
        examples,
        feature_version=feature_version,
    )
    model_path = tmp_path / "model.json"
    model.save(model_path)
    loaded = NearestCentroidClassifier.load(model_path)

    assert loaded.feature_version == feature_version
    assert loaded.centroids.shape[1] == expected_dimension
    assert loaded.predict_pixels(wide).label == "wide"


def test_old_checkpoint_without_feature_version_defaults_to_v1(tmp_path):
    wide = _wide_rectangle()
    tall = _tall_rectangle()
    examples = [
        ("wide", extract_features_v1(wide)),
        ("tall", extract_features_v1(tall)),
    ]
    model = NearestCentroidClassifier.fit(examples, examples)
    model_path = tmp_path / "old-model.json"
    model.save(model_path)

    payload = json.loads(model_path.read_text(encoding="utf-8"))
    payload.pop("feature_version")
    payload.pop("feature_dimension")
    model_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = NearestCentroidClassifier.load(model_path)
    assert loaded.feature_version == FEATURE_VERSION_V1
    assert loaded.predict_pixels(wide).label == "wide"


def test_model_rejects_wrong_feature_dimension():
    bad_examples = [("one", np.zeros(511, dtype=np.float32))]
    with pytest.raises(ModelError, match="requires vectors"):
        NearestCentroidClassifier.fit(
            bad_examples,
            feature_version=FEATURE_VERSION_V1,
        )


def test_dataset_loader_extracts_selected_version(dataset_dir):
    v1 = load_examples(dataset_dir, "test", FEATURE_VERSION_V1)
    v2 = load_examples(dataset_dir, "test", FEATURE_VERSION_V2)
    assert v1 and v2
    assert v1[0]["features"].shape == (504,)
    assert v2[0]["features"].shape == (511,)
