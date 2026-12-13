"""Bounded volatile working memory; it is intentionally not persistent."""
from collections import deque
from datetime import datetime, timezone
from typing import Any

class WorkingMemory:
    def __init__(self, capacity: int = 32):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = int(capacity)
        self._items = deque(maxlen=self.capacity)

    def add(self, key: str, value: Any):
        if not key:
            raise ValueError("key must not be empty")
        item = {"key": key, "value": value, "stored_at": datetime.now(timezone.utc).isoformat()}
        self._items.append(item)
        return item

    def get_latest(self, key: str):
        for item in reversed(self._items):
            if item["key"] == key:
                return item["value"]
        return None

    def snapshot(self):
        return list(self._items)

    def clear(self):
        self._items.clear()

    def __len__(self):
        return len(self._items)
