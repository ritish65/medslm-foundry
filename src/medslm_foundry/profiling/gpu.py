"""GPU inventory and sampling utilities."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSnapshot:
    index: int
    name: str
    memory_total_mb: int
    memory_used_mb: int
    utilization_percent: float
    temperature_c: float | None = None
    power_watts: float | None = None
    source: str = "unknown"


def query_gpus() -> list[GPUSnapshot]:
    """Query NVIDIA GPUs using NVML when available, otherwise `nvidia-smi`.

    Returns an empty list on CPU-only systems. Errors are intentionally not hidden as
    zero utilization because that would corrupt benchmark interpretation.
    """

    try:
        import pynvml

        pynvml.nvmlInit()
        snapshots: list[GPUSnapshot] = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            try:
                temperature = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                temperature = None
            try:
                power = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
            except Exception:
                power = None
            snapshots.append(
                GPUSnapshot(
                    index=index,
                    name=pynvml.nvmlDeviceGetName(handle),
                    memory_total_mb=int(memory.total / 1024**2),
                    memory_used_mb=int(memory.used / 1024**2),
                    utilization_percent=float(utilization.gpu),
                    temperature_c=temperature,
                    power_watts=power,
                    source="nvml",
                )
            )
        pynvml.nvmlShutdown()
        return snapshots
    except ImportError:
        pass
    except Exception:
        return []

    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return []
    snapshots = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 7:
            continue
        snapshots.append(
            GPUSnapshot(
                index=int(parts[0]),
                name=parts[1],
                memory_total_mb=int(float(parts[2])),
                memory_used_mb=int(float(parts[3])),
                utilization_percent=float(parts[4]),
                temperature_c=float(parts[5]) if parts[5] != "[N/A]" else None,
                power_watts=float(parts[6]) if parts[6] != "[N/A]" else None,
                source="nvidia-smi",
            )
        )
    return snapshots


def gpu_environment_report() -> dict[str, object]:
    snapshots = query_gpus()
    return {
        "gpu_count": len(snapshots),
        "gpus": [snapshot.__dict__ for snapshot in snapshots],
        "measurement_note": "Point-in-time measurement; benchmark reports must document sampling methodology and driver/runtime versions.",
    }
