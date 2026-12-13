import pytest
from pathlib import Path
from nclm.datasets.generator import generate_dataset
from nclm.evaluation.data import load_examples
from nclm.neural.classifier import NearestCentroidClassifier

@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory):
    path=tmp_path_factory.mktemp("dataset") / "generated"
    generate_dataset(path,train_per_class=18,validation_per_class=6,test_per_class=6,seed=777)
    return path

@pytest.fixture(scope="session")
def trained_model(dataset_dir):
    train=load_examples(dataset_dir,"train")
    val=load_examples(dataset_dir,"validation")
    return NearestCentroidClassifier.fit([(x["label"],x["features"]) for x in train],
        [(x["label"],x["features"]) for x in val])
