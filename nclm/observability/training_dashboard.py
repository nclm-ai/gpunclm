"""Low-overhead console dashboard and optional NVIDIA GPU telemetry."""
from __future__ import annotations

import shutil
import subprocess
import sys
from typing import Any


def query_gpu_telemetry(device: Any) -> dict[str, Any]:
    """Return real GPU telemetry when available; unavailable values are ``None``.

    The implementation has no mandatory NVML dependency. It uses PyTorch for
    the device name and the optional ``nvidia-smi`` executable for utilization,
    memory and temperature. A telemetry failure never interrupts training.
    """
    result: dict[str, Any] = {
        "gpu_name": None,
        "gpu_utilization_percent": None,
        "gpu_memory_used_mib": None,
        "gpu_memory_total_mib": None,
        "gpu_temperature_c": None,
    }
    try:
        import torch

        if getattr(device, "type", str(device).split(":", 1)[0]) != "cuda":
            return result
        if torch.cuda.is_available():
            try:
                index = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
                result["gpu_name"] = torch.cuda.get_device_name(index)
            except Exception:
                pass
    except Exception:
        return result

    executable = shutil.which("nvidia-smi")
    if executable is None:
        return result
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return result
        # Device selection is intentionally kept simple: query the current
        # device index when possible, otherwise use the first visible GPU.
        try:
            import torch
            index = device.index if getattr(device, "index", None) is not None else torch.cuda.current_device()
        except Exception:
            index = 0
        rows = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
        if index >= len(rows):
            return result
        fields = [field.strip() for field in rows[index].split(",")]
        if len(fields) < 5:
            return result
        result["gpu_name"] = fields[0] or result["gpu_name"]
        parsers = (
            ("gpu_utilization_percent", fields[1]),
            ("gpu_memory_used_mib", fields[2]),
            ("gpu_memory_total_mib", fields[3]),
            ("gpu_temperature_c", fields[4]),
        )
        for key, raw in parsers:
            try:
                result[key] = float(raw)
            except (TypeError, ValueError):
                result[key] = None
    except Exception:
        # Monitoring is strictly best-effort and must not break training.
        return result
    return result


def _format_rate(value: float | None, suffix: str) -> str:
    return f"{value:,.1f} {suffix}" if value is not None else "unavailable"


def format_dashboard(snapshot: dict[str, Any]) -> str:
    """Build one concise, newline-separated live training status view."""
    def number(key: str, fmt: str = ",.0f") -> str:
        value = snapshot.get(key)
        return format(value, fmt) if isinstance(value, (int, float)) else "unavailable"

    gpu_name = snapshot.get("gpu_name") or "unavailable / CPU"
    memory_used = snapshot.get("gpu_memory_used_mib")
    memory_total = snapshot.get("gpu_memory_total_mib")
    memory = (
        f"{memory_used:.0f} / {memory_total:.0f} MiB"
        if isinstance(memory_used, (int, float)) and isinstance(memory_total, (int, float))
        else "unavailable"
    )
    utilization = number("gpu_utilization_percent", ".0f")
    temperature = number("gpu_temperature_c", ".0f")
    validation = snapshot.get("validation_loss")
    lr = snapshot.get("learning_rate")
    eta = snapshot.get("eta_seconds")
    return "\n".join((
        f"NCLM v0.4.1 | step {snapshot.get('current_step', 0):,} / {snapshot.get('target_steps', 0):,} "
        f"({snapshot.get('progress_percent', 0.0):.1f}%) | checkpoint step {snapshot.get('last_checkpoint_step', 0):,}",
        f"Loss: {number('training_loss', '.6f')} | validation: "
        f"{validation:.6f}" if isinstance(validation, (int, float)) else
        f"Loss: {number('training_loss', '.6f')} | validation: unavailable",
        f"LR: {lr:.6g}" if isinstance(lr, (int, float)) else "LR: unavailable",
        f"Elapsed: {snapshot.get('elapsed_human', 'unavailable')} | ETA: "
        f"{snapshot.get('eta_human', 'calculating')} | avg step: {number('average_step_seconds', '.4f')} s",
        f"Throughput: {number('steps_per_second', '.2f')} steps/s | "
        f"{_format_rate(snapshot.get('tokens_per_second'), 'tokens/s')} | "
        f"{_format_rate(snapshot.get('sequences_per_second'), 'sequences/s')}",
        f"GPU: {gpu_name} | utilization: {utilization}% | memory: {memory} | temperature: {temperature} C",
        f"Training errors: {snapshot.get('training_errors', 'none')}",
    ))


def emit_dashboard(snapshot: dict[str, Any]) -> None:
    """Print a dashboard update suitable for both terminals and Colab cells."""
    print(format_dashboard(snapshot), file=sys.stderr, flush=True)


__all__ = ["emit_dashboard", "format_dashboard", "query_gpu_telemetry"]
