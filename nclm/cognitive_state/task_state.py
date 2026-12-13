"""Serializable state for one user-driven recognition task."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import json
import uuid

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

@dataclass
class CognitiveTaskState:
    goal: str
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "created"
    started_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    input_ref: str | None = None
    prediction: dict | None = None
    checkpoint: str | None = None
    error: str | None = None

    def update(self, **changes):
        allowed = {"status", "input_ref", "prediction", "checkpoint", "error"}
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"Unknown state fields: {sorted(unknown)}")
        for key, value in changes.items():
            setattr(self, key, value)
        self.updated_at = utc_now()

    def to_dict(self):
        return asdict(self)

    def save(self, path: str | Path):
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
