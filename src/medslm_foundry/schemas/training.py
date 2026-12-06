"""Training, experiment, and artifact contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from medslm_foundry.schemas.common import StrictModel


class TinyTransformerConfig(StrictModel):
    vocab_size: int = Field(gt=0)
    max_sequence_length: int = Field(default=1024, ge=8)
    num_layers: int = Field(default=6, ge=1, le=64)
    hidden_size: int = Field(default=512, ge=32)
    num_attention_heads: int = Field(default=8, ge=1)
    feedforward_multiplier: float = Field(default=4.0, gt=1.0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    rope_theta: float = Field(default=10_000.0, gt=0.0)
    use_bias: bool = False

    @model_validator(mode="after")
    def validate_head_dimensions(self) -> TinyTransformerConfig:
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if (self.hidden_size // self.num_attention_heads) % 2 != 0:
            raise ValueError("per-head hidden dimension must be even for rotary embeddings")
        return self

    @property
    def feedforward_size(self) -> int:
        return int(self.hidden_size * self.feedforward_multiplier)


class TrainingConfig(StrictModel):
    experiment_name: str
    output_dir: Path
    dataset_path: Path | None = None
    dataset_version: str = "unknown"
    model_name_or_path: str | None = None
    seed: int = 17
    max_steps: int = Field(default=100, ge=1)
    batch_size: int = Field(default=8, ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=2e-5, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    warmup_steps: int = Field(default=10, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    mixed_precision: Literal["none", "fp16", "bf16"] = "bf16"
    gradient_checkpointing: bool = True
    eval_steps: int = Field(default=50, ge=1)
    save_steps: int = Field(default=50, ge=1)
    logging_steps: int = Field(default=10, ge=1)
    max_sequence_length: int = Field(default=1024, ge=8)
    estimated_gpu_hour_cost: float = Field(default=0.0, ge=0.0)


class AdapterTrainingConfig(TrainingConfig):
    method: Literal["full", "lora", "qlora"] = "lora"
    lora_rank: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    load_in_4bit: bool = False
    merge_adapter: bool = False


class DPOTrainingConfig(TrainingConfig):
    beta: float = Field(default=0.1, gt=0.0)
    preference_dataset_path: Path | None = None
    reference_model_name_or_path: str | None = None


class ExperimentRecord(StrictModel):
    experiment_name: str
    run_id: str
    dataset_version: str
    config_hash: str
    hardware: dict[str, str]
    started_at: str
    completed_at: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    cost_estimate_usd: float = Field(default=0.0, ge=0.0)
    artifact_uri: str | None = None
    failure_mode: str | None = None


class ModelArtifactManifest(StrictModel):
    artifact_version: str
    model_id: str
    base_model: str | None = None
    artifact_type: Literal["full", "adapter", "quantized", "onnx", "gguf"] = "full"
    created_at: str
    training_config_hash: str | None = None
    dataset_versions: list[str] = Field(default_factory=list)
    evaluation_report_path: str | None = None
    license: str
    safety_limitations: list[str] = Field(default_factory=list)
    hardware_compatibility: dict[str, str] = Field(default_factory=dict)
    quantization: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    model_card_path: str | None = None
