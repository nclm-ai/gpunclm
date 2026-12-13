"""Held-out causal language-model evaluation and perplexity metrics."""
from __future__ import annotations

import math
from typing import Sequence

from nclm.neural.transformer import NCLMUnifiedTransformer
from nclm.training.loop import evaluate_loss
from nclm.training.text_data import SequenceExample


def evaluate_language_model(
    model: NCLMUnifiedTransformer,
    examples: Sequence[SequenceExample],
    *,
    batch_size: int = 2,
) -> dict[str, float | int | str]:
    """Evaluate next-token loss and perplexity on a named non-training split."""
    if not examples:
        raise ValueError("evaluation examples cannot be empty")
    splits = {item.split for item in examples}
    if len(splits) != 1 or next(iter(splits)) not in {"validation", "test"}:
        raise ValueError("evaluation examples must come from exactly one validation or test split")
    split = next(iter(splits))
    loss, target_tokens = evaluate_loss(
        model,
        examples,
        batch_size=batch_size,
        pad_token_id=model.config.pad_token_id,
    )
    # Avoid overflow while preserving an explicit finite metric.
    perplexity = math.exp(loss) if loss < 700 else None
    return {
        "status": "evaluated",
        "split": split,
        "sequence_windows": len(examples),
        "target_tokens": target_tokens,
        "average_cross_entropy_loss": loss,
        "perplexity": perplexity,
        "perplexity_overflow": loss >= 700,
    }
