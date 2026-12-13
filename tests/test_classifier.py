import numpy as np
from nclm.core.labels import ALL_LABELS
from nclm.neural.classifier import NearestCentroidClassifier
from nclm.core.version import __version__

def test_trained_classifier_has_expected_classes(trained_model):
    assert set(trained_model.labels)==set(ALL_LABELS)

def test_prediction_contract(trained_model, dataset_dir):
    from nclm.evaluation.data import load_examples
    sample=load_examples(dataset_dir,"test")[0]
    result=trained_model.predict_features(sample["features"])
    assert 0.0 <= result.confidence_score <= 1.0
    assert result.model_version == __version__
    assert isinstance(result.abstained,bool)

def test_save_load_round_trip(trained_model,tmp_path):
    p=tmp_path/"model.json"; trained_model.save(p)
    loaded=NearestCentroidClassifier.load(p)
    assert loaded.labels==trained_model.labels
