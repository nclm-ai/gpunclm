"""Probe whether this Python environment can execute a tiny PyTorch operation."""
from __future__ import annotations

import platform
import sys


def main() -> int:
    print("Python:", sys.version.split()[0])
    print("Platform:", platform.platform())
    print("Machine:", platform.machine())

    try:
        import torch
    except ImportError:
        print("PyTorch: NOT INSTALLED")
        print(
            "The legacy visual baseline remains available. For NCLM neural execution, "
            "install the optional PyTorch extra on a supported platform."
        )
        print("Termux/Android installation is not guaranteed.")
        return 2

    print("PyTorch:", torch.__version__)
    print("CPU available: yes")
    print("CUDA available:", torch.cuda.is_available())
    if hasattr(torch.backends, "mps"):
        print("MPS available:", torch.backends.mps.is_available())
    else:
        print("MPS available: no")

    try:
        sample = torch.randn(2, 4)
        result = sample @ sample.transpose(0, 1)
        if tuple(result.shape) != (2, 2) or not torch.isfinite(result).all().item():
            raise RuntimeError("unexpected tensor result")
    except Exception as exc:
        print("PyTorch tensor operation: FAILED")
        print(f"Reason: {type(exc).__name__}: {exc}")
        return 1

    print("PyTorch CPU tensor operation: PASSED")

    if torch.cuda.is_available():
        try:
            device = torch.device("cuda")
            print("CUDA device:", torch.cuda.get_device_name(device))
            sample = torch.randn(2, 4, device=device)
            result = sample @ sample.transpose(0, 1)
            if tuple(result.shape) != (2, 2) or not torch.isfinite(result).all().item():
                raise RuntimeError("unexpected CUDA tensor result")
            torch.cuda.synchronize(device)
            print("PyTorch CUDA tensor operation: PASSED")
        except Exception as exc:
            print("PyTorch CUDA tensor operation: FAILED")
            print(f"Reason: {type(exc).__name__}: {exc}")
            return 1
    else:
        print("PyTorch CUDA tensor operation: SKIPPED (CUDA is not available)")

    print("This is an execution probe, not a training performance or model-quality test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
