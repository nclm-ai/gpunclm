from nclm.cognitive_state.task_state import CognitiveTaskState

def test_state_round_trip(tmp_path):
    state=CognitiveTaskState(goal="recognize shape")
    state.update(status="completed",prediction={"label":"circle"})
    p=tmp_path/"state.json"; state.save(p)
    loaded=CognitiveTaskState.load(p)
    assert loaded.task_id==state.task_id
    assert loaded.status=="completed"
    assert loaded.prediction["label"]=="circle"
