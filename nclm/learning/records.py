"""Append-only JSONL learning records with explicit provenance fields."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json, uuid

def now_iso(): return datetime.now(timezone.utc).isoformat()

@dataclass
class LearningRecord:
    record_id: str
    concept_id: str
    display_label: str
    category: str
    source: str
    observation_ref: str
    timestamp: str
    model_version: str
    prediction: str | None
    confidence: float
    verification_status: str
    evaluation_split: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, *, label: str, category: str, source: str, observation_ref: str,
               model_version: str, prediction: str | None, confidence: float,
               verification_status: str, evaluation_split: str, metadata: dict | None = None):
        return cls(str(uuid.uuid4()), f"visual:{category}:{label}", label, category, source,
                   observation_ref, now_iso(), model_version, prediction, float(confidence),
                   verification_status, evaluation_split, metadata or {})

    def to_dict(self): return asdict(self)

class LearningRecordStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: LearningRecord):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def read_all(self):
        if not self.path.exists(): return []
        records = []
        with self.path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if line.strip():
                    try: records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSONL record at line {line_no}: {exc}") from exc
        return records
