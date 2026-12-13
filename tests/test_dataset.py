import json
from nclm.datasets.generator import generate_dataset

def test_dataset_generator_creates_all_splits(tmp_path):
    result=generate_dataset(tmp_path/"data",train_per_class=2,validation_per_class=1,test_per_class=1,seed=9)
    assert result["examples"]==40
    rows=[json.loads(x) for x in (tmp_path/"data"/"manifest.jsonl").read_text().splitlines()]
    assert {x["split"] for x in rows}=={"train","validation","test"}


def test_render_is_reproducible_for_fixed_seed():
    from nclm.datasets.generator import render_example
    import numpy as np
    first=np.asarray(render_example("triangle",123))
    second=np.asarray(render_example("triangle",123))
    assert np.array_equal(first,second)
