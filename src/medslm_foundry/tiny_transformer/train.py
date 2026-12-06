"""Reproducible tiny-transformer training loop with checkpointing and telemetry."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, cast

import torch
from torch.utils.data import DataLoader, Dataset

from medslm_foundry.core.errors import CheckpointError
from medslm_foundry.core.utils import sha256_json, utcnow_iso, write_jsonl
from medslm_foundry.schemas.training import TinyTransformerConfig, TrainingConfig
from medslm_foundry.tiny_transformer.model import TinyDecoderLM


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def cosine_warmup_learning_rate(
    step: int, *, base_lr: float, warmup_steps: int, max_steps: int, min_ratio: float = 0.1
) -> float:
    if warmup_steps and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if max_steps <= warmup_steps:
        return base_lr
    progress = min(max((step - warmup_steps) / (max_steps - warmup_steps), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def save_checkpoint(
    path: str | Path,
    *,
    model: TinyDecoderLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    model_config: TinyTransformerConfig,
    training_config: TrainingConfig,
    metrics: dict[str, float],
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "model_config": model_config.model_dump(mode="json"),
            "training_config": training_config.model_dump(mode="json"),
            "metrics": metrics,
            "saved_at": utcnow_iso(),
        },
        temporary,
    )
    os.replace(temporary, target)


def load_checkpoint(path: str | Path, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise CheckpointError(f"checkpoint does not exist: {source}")
    try:
        return cast(dict[str, Any], torch.load(source, map_location=map_location, weights_only=False))
    except Exception as exc:
        raise CheckpointError(f"failed to load checkpoint {source}: {exc}") from exc


class TinyTrainer:
    """Small but production-conscious training loop.

    It implements deterministic seeding, gradient clipping, warmup/cosine scheduling,
    mixed precision where CUDA is available, periodic checkpointing, validation, and
    JSONL metrics. Distributed orchestration is intentionally handled by an outer
    launcher/framework rather than hidden global state.
    """

    def __init__(
        self,
        model_config: TinyTransformerConfig,
        training_config: TrainingConfig,
        *,
        device: str | None = None,
    ) -> None:
        self.model_config = model_config
        self.training_config = training_config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        set_reproducible_seed(training_config.seed)
        self.model = TinyDecoderLM(model_config).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
            betas=(0.9, 0.95),
        )
        self.output_dir = Path(training_config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "training_metrics.jsonl"

    def _autocast_context(self) -> torch.autocast | torch.cuda.amp.autocast | Any:
        if self.device.type == "cuda" and self.training_config.mixed_precision in {"fp16", "bf16"}:
            dtype = torch.float16 if self.training_config.mixed_precision == "fp16" else torch.bfloat16
            return torch.autocast(device_type="cuda", dtype=dtype)
        return torch.autocast(device_type="cpu", enabled=False)

    def _validate(self, dataloader: DataLoader[Any]) -> float:
        self.model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                with self._autocast_context():
                    loss = self.model(inputs, targets=targets)["loss"]
                losses.append(float(loss.detach().cpu()))
        self.model.train()
        return sum(losses) / max(len(losses), 1)

    def train(
        self,
        train_dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
        validation_dataset: Dataset[tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        resume_from: str | Path | None = None,
    ) -> dict[str, float]:
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.training_config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=self.device.type == "cuda",
            drop_last=True,
        )
        validation_loader = None
        if validation_dataset is not None and len(validation_dataset):
            validation_loader = DataLoader(
                validation_dataset,
                batch_size=self.training_config.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=self.device.type == "cuda",
            )

        start_step = 0
        if resume_from is not None:
            checkpoint = load_checkpoint(resume_from, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_step = int(checkpoint["step"]) + 1

        use_scaler = self.device.type == "cuda" and self.training_config.mixed_precision == "fp16"
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
        self.model.train()
        metrics_rows: list[dict[str, Any]] = []
        latest_metrics: dict[str, float] = {}
        data_iter = iter(train_loader)
        started = time.perf_counter()
        tokens_processed = 0

        try:
            for step in range(start_step, self.training_config.max_steps):
                try:
                    inputs, targets = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    inputs, targets = next(data_iter)
                inputs = inputs.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                learning_rate = cosine_warmup_learning_rate(
                    step,
                    base_lr=self.training_config.learning_rate,
                    warmup_steps=self.training_config.warmup_steps,
                    max_steps=self.training_config.max_steps,
                )
                for group in self.optimizer.param_groups:
                    group["lr"] = learning_rate

                with self._autocast_context():
                    loss = self.model(inputs, targets=targets)["loss"]
                    loss = loss / self.training_config.gradient_accumulation_steps
                scaler.scale(loss).backward()
                tokens_processed += int(inputs.numel())

                if (step + 1) % self.training_config.gradient_accumulation_steps == 0:
                    scaler.unscale_(self.optimizer)
                    gradient_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.training_config.max_grad_norm
                    )
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                else:
                    gradient_norm = torch.tensor(0.0)

                if (step + 1) % self.training_config.logging_steps == 0:
                    latest_metrics = {
                        "step": float(step + 1),
                        "train_loss": float(loss.detach().cpu())
                        * self.training_config.gradient_accumulation_steps,
                        "learning_rate": learning_rate,
                        "gradient_norm": float(gradient_norm.detach().cpu())
                        if torch.is_tensor(gradient_norm)
                        else float(gradient_norm),
                        "tokens_processed": float(tokens_processed),
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                    if validation_loader is not None and (step + 1) % self.training_config.eval_steps == 0:
                        latest_metrics["validation_loss"] = self._validate(validation_loader)
                        latest_metrics["validation_perplexity"] = float(
                            math.exp(min(latest_metrics["validation_loss"], 20))
                        )
                    metrics_rows.append({"timestamp": utcnow_iso(), **latest_metrics})
                    write_jsonl(self.metrics_path, metrics_rows)

                if (
                    step + 1
                ) % self.training_config.save_steps == 0 or step + 1 == self.training_config.max_steps:
                    save_checkpoint(
                        self.output_dir / f"checkpoint-step-{step + 1}.pt",
                        model=self.model,
                        optimizer=self.optimizer,
                        step=step,
                        model_config=self.model_config,
                        training_config=self.training_config,
                        metrics=latest_metrics,
                    )
        except KeyboardInterrupt:
            save_checkpoint(
                self.output_dir / "checkpoint-interrupted.pt",
                model=self.model,
                optimizer=self.optimizer,
                step=max(start_step, int(latest_metrics.get("step", start_step)) - 1),
                model_config=self.model_config,
                training_config=self.training_config,
                metrics=latest_metrics,
            )
            raise

        metadata = {
            "experiment_name": self.training_config.experiment_name,
            "completed_at": utcnow_iso(),
            "device": str(self.device),
            "cuda_device": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu",
            "model_config": self.model_config.model_dump(mode="json"),
            "training_config": self.training_config.model_dump(mode="json"),
            "training_config_hash": sha256_json(self.training_config.model_dump(mode="json")),
            "final_metrics": latest_metrics,
        }
        (self.output_dir / "training_run.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        return latest_metrics
