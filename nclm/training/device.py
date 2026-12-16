"""Runtime device selection for NCLM neural training and inference."""
from __future__ import annotations

import re

import torch


_DEVICE_PATTERN = re.compile(r"^(?:cpu|cuda(?::\d+)?)$")


def resolve_device(requested: str | torch.device | None = "auto") -> torch.device:
    """Resolve ``auto``, ``cpu``, ``cuda`` or ``cuda:N`` to an available device.

    ``auto`` prefers CUDA when PyTorch reports an available CUDA runtime and
    otherwise falls back to CPU. An explicit CUDA request never silently falls
    back: it raises an actionable error when CUDA is unavailable.
    """
    if isinstance(requested, torch.device):
        requested_text = str(requested)
    elif requested is None:
        requested_text = "auto"
    elif isinstance(requested, str):
        requested_text = requested.strip().lower()
    else:
        raise TypeError("device must be a string, torch.device, or None")

    if requested_text == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not _DEVICE_PATTERN.fullmatch(requested_text):
        raise ValueError("device must be 'auto', 'cpu', 'cuda', or 'cuda:N'")
    if requested_text == "cpu":
        return torch.device("cpu")

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device '{requested_text}' was requested, but CUDA is not available. "
            "Select a GPU runtime and install a CUDA-enabled PyTorch build, or use --device cpu/auto."
        )
    device = torch.device(requested_text)
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device index {device.index} was requested, but only "
            f"{torch.cuda.device_count()} CUDA device(s) are available."
        )
    return device


__all__ = ["resolve_device"]
