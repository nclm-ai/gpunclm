"""Minimal structured JSONL event logger."""
from pathlib import Path
from datetime import datetime, timezone
import json

class EventLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields):
        row = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        return row
