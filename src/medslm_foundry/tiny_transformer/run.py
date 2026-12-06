"""Tiny-transformer experiment entrypoint helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from medslm_foundry.core.config import load_yaml_config
from medslm_foundry.core.errors import ConfigurationError
from medslm_foundry.schemas.training import TinyTransformerConfig, TrainingConfig


def load_token_ids(path: str | Path) -> list[int]:
    source = Path(path)
    if not source.exists():
        raise ConfigurationError(f"token id file does not exist: {source}")
    if source.suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(item, int) for item in payload):
            raise ConfigurationError("token id JSON must be a list of integers")
        return payload
    return [int(part) for part in source.read_text(encoding="utf-8").split()]


def run_tiny_training(config_path: str | Path) -> dict[str, float]:
    """Run a tiny training experiment from YAML.

    Expected YAML keys: `model`, `training`, `train_token_ids`, and optionally
    `validation_token_ids`. Token-id generation is intentionally upstream so tokenizer
    provenance remains explicit and inspectable.
    """

    try:
        from medslm_foundry.tiny_transformer.data import TokenChunkDataset
        from medslm_foundry.tiny_transformer.train import TinyTrainer
    except ImportError as exc:
        raise ConfigurationError(
            "tiny training requires PyTorch: pip install 'medslm-foundry[training]'"
        ) from exc
    raw: dict[str, Any] = load_yaml_config(config_path)
    model_config = TinyTransformerConfig.model_validate(raw.get("model"))
    training_config = TrainingConfig.model_validate(raw.get("training"))
    train_path = raw.get("train_token_ids")
    if not train_path:
        raise ConfigurationError("tiny training config requires train_token_ids")
    train_ids = load_token_ids(train_path)
    validation_ids = load_token_ids(raw["validation_token_ids"]) if raw.get("validation_token_ids") else []
    sequence_length = min(
        model_config.max_sequence_length, int(raw.get("sequence_length", model_config.max_sequence_length))
    )
    train_dataset = TokenChunkDataset(train_ids, sequence_length)
    validation_dataset = TokenChunkDataset(validation_ids, sequence_length) if validation_ids else None
    trainer = TinyTrainer(model_config, training_config, device=raw.get("device"))
    return trainer.train(train_dataset, validation_dataset, resume_from=raw.get("resume_from"))
