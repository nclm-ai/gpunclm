from __future__ import annotations
from collections import defaultdict

def classification_metrics(y_true: list[str], y_pred: list[str | None], labels: list[str]):
    if len(y_true) != len(y_pred): raise ValueError("y_true and y_pred lengths differ")
    matrix = {actual: {pred: 0 for pred in labels + ["ABSTAIN"]} for actual in labels}
    correct=0; covered=0
    for actual, predicted in zip(y_true, y_pred):
        key = predicted if predicted in labels else "ABSTAIN"
        matrix[actual][key] += 1
        if key != "ABSTAIN": covered += 1
        if actual == key: correct += 1
    total=len(y_true)
    per_class={}
    for label in labels:
        n=sum(matrix[label].values())
        per_class[label]={"support":n, "accuracy": matrix[label][label]/n if n else 0.0}
    return {"total":total, "correct":correct, "accuracy_including_abstentions": correct/total if total else 0.0,
            "coverage": covered/total if total else 0.0,
            "accuracy_when_covered": correct/covered if covered else 0.0,
            "per_class":per_class, "confusion_matrix":matrix}
