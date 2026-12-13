"""Small typed data contracts shared across Stage A modules."""
from dataclasses import asdict, dataclass
from typing import Any

@dataclass(frozen=True)
class Prediction:
    label: str | None
    predicted_category: str | None
    confidence_score: float
    nearest_distance: float
    second_best_distance: float
    abstained: bool
    reason: str | None
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(frozen=True)
class Percept:
    source_ref: str
    modality: str
    width: int
    height: int
    normalized_size: int
    content_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
