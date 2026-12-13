"""Small dependency-free console progress reporting for long-running NCLM tasks."""
from __future__ import annotations

import time


def _duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def report_progress(
    stage: str,
    current: int,
    total: int,
    *,
    started_at: float | None = None,
    detail: str = "",
) -> None:
    """Print one flushed, notebook-friendly progress update."""
    total = max(1, int(total))
    current = min(max(0, int(current)), total)
    pct = 100.0 * current / total
    suffix = ""
    if started_at is not None:
        elapsed = max(0.0, time.time() - started_at)
        rate = current / elapsed if elapsed > 0 else 0.0
        remaining = (total - current) / rate if rate > 0 else 0.0
        suffix = f" | elapsed {_duration(elapsed)} | ETA {_duration(remaining)}"
    if detail:
        suffix += f" | {detail}"
    print(f"[{stage}] {current:,}/{total:,} ({pct:5.1f}%){suffix}", flush=True)


__all__ = ["report_progress"]
