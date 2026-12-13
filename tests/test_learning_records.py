from nclm.learning.records import LearningRecord, LearningRecordStore

def test_learning_record_has_required_provenance(tmp_path):
    store=LearningRecordStore(tmp_path/"records.jsonl")
    record=LearningRecord.create(label="A",category="letter",source="synthetic:test",
        observation_ref="sample.png",model_version="0.1.0",prediction="A",confidence=.8,
        verification_status="correct",evaluation_split="test")
    store.append(record)
    row=store.read_all()[0]
    for key in ["record_id","concept_id","source","timestamp","model_version","prediction","confidence","verification_status","evaluation_split"]:
        assert key in row
