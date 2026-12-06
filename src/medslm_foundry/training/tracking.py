"""Local experiment tracking with immutable run artifacts.

The tracker deliberately uses simple JSON/JSONL artifacts so experiments remain
inspectable without a database. MLflow/W&B can be added behind the same interface,
but local reproducibility is the default rather than an afterthought.
"""

from __future__ import annotations

import json
import platform
import threading
from pathlib import Path

from medslm_foundry.core.utils import atomic_write_json, sha256_json, stable_id, utcnow_iso
from medslm_foundry.schemas.training import ExperimentRecord, TrainingConfig


def collect_hardware_info() -> dict[str, str]:
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "processor": platform.processor() or "unknown",
    }
    try:
        import psutil

        info["cpu_count"] = str(psutil.cpu_count(logical=True))
        info["memory_gb"] = f"{psutil.virtual_memory().total / 1024**3:.2f}"
    except ImportError:
        info["psutil_available"] = "false"
    except Exception as exc:
        info["psutil_error"] = exc.__class__.__name__
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_count"] = str(torch.cuda.device_count())
            info["cuda_device_0"] = torch.cuda.get_device_name(0)
    except Exception:
        info["torch_version"] = "not-installed"
    return info


class LocalExperimentTracker:
    def __init__(self, root: str | Path = "runs") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def start_run(
        self, config: TrainingConfig, *, hardware: dict[str, str] | None = None
    ) -> ExperimentRecord:
        config_hash = sha256_json(config.model_dump(mode="json"))
        run_id = stable_id(config.experiment_name, utcnow_iso(), config_hash, length=20)
        hardware_info = hardware or collect_hardware_info()
        record = ExperimentRecord(
            experiment_name=config.experiment_name,
            run_id=run_id,
            dataset_version=config.dataset_version,
            config_hash=config_hash,
            hardware=hardware_info,
            started_at=utcnow_iso(),
        )
        run_dir = self.run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=False)
        atomic_write_json(run_dir / "config.json", config.model_dump(mode="json"))
        atomic_write_json(run_dir / "hardware.json", hardware_info)
        atomic_write_json(run_dir / "run.json", record.model_dump(mode="json"))
        return record

    def run_dir(self, run_id: str) -> Path:
        return self.root / run_id

    def log_metrics(self, run_id: str, metrics: dict[str, float], *, step: int | None = None) -> None:
        row = {"timestamp": utcnow_iso(), "step": step, **metrics}
        with (
            self._lock,
            (self.run_dir(run_id) / "metrics.jsonl").open("a", encoding="utf-8", newline="\n") as handle,
        ):
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    def finish_run(
        self,
        run_id: str,
        *,
        metrics: dict[str, float] | None = None,
        artifact_uri: str | None = None,
        failure_mode: str | None = None,
    ) -> ExperimentRecord:
        path = self.run_dir(run_id) / "run.json"
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw.update(
            {
                "completed_at": utcnow_iso(),
                "metrics": metrics or {},
                "artifact_uri": artifact_uri,
                "failure_mode": failure_mode,
            }
        )
        record = ExperimentRecord.model_validate(raw)
        atomic_write_json(path, record.model_dump(mode="json"))
        return record

    def list_runs(self) -> list[ExperimentRecord]:
        records: list[ExperimentRecord] = []
        for path in sorted(self.root.glob("*/run.json")):
            records.append(ExperimentRecord.model_validate(json.loads(path.read_text(encoding="utf-8"))))
        return records
