from nclm.evaluation.runner import evaluate_model

def test_evaluation_reports_split_and_per_class(trained_model,dataset_dir,tmp_path):
    report=evaluate_model(trained_model,dataset_dir,"test",report_path=tmp_path/"report.json")
    assert report["split"]=="test"
    assert report["metrics"]["total"]==60
    assert "circle" in report["metrics"]["per_class"]
    assert (tmp_path/"report.json").exists()
