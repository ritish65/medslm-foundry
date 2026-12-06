"""Optional Transformers/PEFT/TRL training adapters.

Heavy ML dependencies are intentionally imported inside functions so the serving and
data-platform installations remain small. These adapters are thin controlled wrappers:
they record configuration, use explicit schemas, save artifacts, and return metrics;
they do not hide experimental assumptions behind managed-training magic.
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

from medslm_foundry.core.errors import ConfigurationError
from medslm_foundry.core.utils import atomic_write_json, read_jsonl, sha256_json
from medslm_foundry.schemas.training import AdapterTrainingConfig, DPOTrainingConfig, TrainingConfig


def require_ml_dependencies() -> tuple[Any, Any, Any]:
    try:
        import datasets
        import torch
        import transformers
    except ImportError as exc:
        raise ConfigurationError(
            "training requires optional dependencies: pip install 'medslm-foundry[training]'"
        ) from exc
    return torch, transformers, datasets


def estimate_training_cost(config: TrainingConfig, *, seconds: float, gpu_count: int = 1) -> float:
    return config.estimated_gpu_hour_cost * gpu_count * seconds / 3600.0


def write_training_metadata(
    config: TrainingConfig, metrics: dict[str, float], output_dir: str | Path
) -> None:
    atomic_write_json(
        Path(output_dir) / "medslm_training_metadata.json",
        {
            "experiment_name": config.experiment_name,
            "dataset_version": config.dataset_version,
            "config_hash": sha256_json(config.model_dump(mode="json")),
            "config": config.model_dump(mode="json"),
            "metrics": metrics,
        },
    )


class PromptCompletionDataset:
    """Prompt-masked causal-LM dataset for strict instruction examples."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_sequence_length: int) -> None:
        import torch

        self.torch = torch
        self.examples: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            raise ConfigurationError("tokenizer must define eos_token_id for SFT")
        for row in rows:
            instruction = row.get("instruction", "")
            input_text = row.get("input", "")
            output = row.get("output")
            if not isinstance(output, dict):
                raise ConfigurationError("SFT rows must contain object field 'output'")
            prompt = f"{instruction}\n\nInput:\n{input_text}\n\nResponse:\n"
            completion = json.dumps(output, ensure_ascii=False, sort_keys=True) + (tokenizer.eos_token or "")
            prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
            completion_ids = list(tokenizer.encode(completion, add_special_tokens=False))
            if len(prompt_ids) >= max_sequence_length - 1:
                raise ConfigurationError("prompt alone exceeds max_sequence_length")
            available = max_sequence_length - len(prompt_ids)
            completion_ids = completion_ids[:available]
            input_ids = prompt_ids + completion_ids
            labels = [-100] * len(prompt_ids) + completion_ids
            self.examples.append({"input_ids": input_ids, "labels": labels})
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.examples[index]
        return {
            "input_ids": self.torch.tensor(example["input_ids"], dtype=self.torch.long),
            "labels": self.torch.tensor(example["labels"], dtype=self.torch.long),
        }

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_length = max(item["input_ids"].shape[0] for item in batch)
        input_ids = []
        labels = []
        attention_mask = []
        for item in batch:
            pad_length = max_length - item["input_ids"].shape[0]
            input_ids.append(
                self.torch.cat(
                    [
                        item["input_ids"],
                        self.torch.full((pad_length,), self.pad_token_id, dtype=self.torch.long),
                    ]
                )
            )
            labels.append(
                self.torch.cat([item["labels"], self.torch.full((pad_length,), -100, dtype=self.torch.long)])
            )
            attention_mask.append(
                self.torch.cat(
                    [
                        self.torch.ones_like(item["input_ids"]),
                        self.torch.zeros(pad_length, dtype=self.torch.long),
                    ]
                )
            )
        return {
            "input_ids": self.torch.stack(input_ids),
            "labels": self.torch.stack(labels),
            "attention_mask": self.torch.stack(attention_mask),
        }


def _training_arguments(transformers: Any, config: TrainingConfig) -> Any:
    kwargs: dict[str, Any] = {
        "output_dir": str(config.output_dir),
        "overwrite_output_dir": False,
        "max_steps": config.max_steps,
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "warmup_steps": config.warmup_steps,
        "max_grad_norm": config.max_grad_norm,
        "logging_steps": config.logging_steps,
        "save_steps": config.save_steps,
        "save_strategy": "steps",
        "seed": config.seed,
        "data_seed": config.seed,
        "bf16": config.mixed_precision == "bf16",
        "fp16": config.mixed_precision == "fp16",
        "gradient_checkpointing": config.gradient_checkpointing,
        "report_to": [],
        "save_safetensors": True,
    }
    parameters = inspect.signature(transformers.TrainingArguments).parameters
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "no"
    elif "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = "no"
    return transformers.TrainingArguments(**kwargs)


def _load_model_and_tokenizer(
    transformers: Any, torch: Any, config: AdapterTrainingConfig | TrainingConfig
) -> tuple[Any, Any]:
    if not config.model_name_or_path:
        raise ConfigurationError("model_name_or_path is required")
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.model_name_or_path)
    kwargs: dict[str, Any] = {"torch_dtype": "auto"}
    if isinstance(config, AdapterTrainingConfig) and (config.method == "qlora" or config.load_in_4bit):
        quantization_config = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if config.mixed_precision == "bf16" else torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        kwargs["quantization_config"] = quantization_config
        kwargs["device_map"] = "auto"
    model = transformers.AutoModelForCausalLM.from_pretrained(config.model_name_or_path, **kwargs)
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False
    return model, tokenizer


def train_sft(config: AdapterTrainingConfig, *, dry_run: bool = False) -> dict[str, float]:
    """Run strict prompt-masked SFT using full, LoRA, or QLoRA adaptation."""

    if config.dataset_path is None:
        raise ConfigurationError("dataset_path is required for SFT")
    rows = list(read_jsonl(config.dataset_path))
    if dry_run:
        return {"examples": float(len(rows)), "dry_run": 1.0}
    torch, transformers, _ = require_ml_dependencies()

    model, tokenizer = _load_model_and_tokenizer(transformers, torch, config)
    if config.method in {"lora", "qlora"}:
        try:
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:
            raise ConfigurationError("peft is required for LoRA/QLoRA training") from exc
        if config.method == "qlora":
            model = prepare_model_for_kbit_training(model)
        lora_config = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)

    dataset = PromptCompletionDataset(rows, tokenizer, config.max_sequence_length)
    trainer = transformers.Trainer(
        model=model,
        args=_training_arguments(transformers, config),
        train_dataset=dataset,
        data_collator=dataset.collate,
    )
    started = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - started
    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))
    metrics = {key: float(value) for key, value in result.metrics.items() if isinstance(value, int | float)}
    metrics["elapsed_seconds"] = elapsed
    metrics["estimated_cost_usd"] = estimate_training_cost(config, seconds=elapsed)
    write_training_metadata(config, metrics, config.output_dir)
    return metrics


def train_continued_pretraining(
    config: TrainingConfig, *, text_column: str = "text", dry_run: bool = False
) -> dict[str, float]:
    """Run domain continued pretraining over a JSONL dataset containing text rows."""

    if config.dataset_path is None:
        raise ConfigurationError("dataset_path is required for continued pretraining")
    rows = list(read_jsonl(config.dataset_path))
    if dry_run:
        return {"examples": float(len(rows)), "dry_run": 1.0}
    torch, transformers, datasets = require_ml_dependencies()
    if not config.model_name_or_path:
        raise ConfigurationError("model_name_or_path is required")
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.model_name_or_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(config.model_name_or_path, torch_dtype="auto")
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    dataset = datasets.Dataset.from_list(rows)

    def tokenize(batch: dict[str, list[str]]) -> Any:
        return tokenizer(batch[text_column], truncation=True, max_length=config.max_sequence_length)

    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    collator = transformers.DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = transformers.Trainer(
        model=model,
        args=_training_arguments(transformers, config),
        train_dataset=tokenized,
        data_collator=collator,
    )
    started = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - started
    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))
    metrics = {key: float(value) for key, value in result.metrics.items() if isinstance(value, int | float)}
    metrics["elapsed_seconds"] = elapsed
    metrics["estimated_cost_usd"] = estimate_training_cost(config, seconds=elapsed)
    write_training_metadata(config, metrics, config.output_dir)
    return metrics


def train_dpo(config: DPOTrainingConfig, *, dry_run: bool = False) -> dict[str, float]:
    """Run preference optimization using TRL when available.

    Preference rows must contain `prompt`, `chosen`, and `rejected`. For structured
    tasks the chosen/rejected values should be canonical JSON strings created by the
    preference-data pipeline rather than free-form unversioned text.
    """

    path = config.preference_dataset_path or config.dataset_path
    if path is None:
        raise ConfigurationError("preference_dataset_path is required for DPO")
    rows = list(read_jsonl(path))
    if dry_run:
        return {"examples": float(len(rows)), "dry_run": 1.0}
    torch, transformers, datasets = require_ml_dependencies()
    try:
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:
        raise ConfigurationError("trl is required for DPO training") from exc
    if not config.model_name_or_path:
        raise ConfigurationError("model_name_or_path is required")
    tokenizer = transformers.AutoTokenizer.from_pretrained(config.model_name_or_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(config.model_name_or_path, torch_dtype="auto")
    reference_model = None
    if config.reference_model_name_or_path:
        reference_model = transformers.AutoModelForCausalLM.from_pretrained(
            config.reference_model_name_or_path, torch_dtype="auto"
        )
    dataset = datasets.Dataset.from_list(rows)
    # TRL versions differ in constructor details. DPOConfig is the stable modern path;
    # pin TRL in deployment environments after integration testing.
    training_args = DPOConfig(
        output_dir=str(config.output_dir),
        max_steps=config.max_steps,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=config.warmup_steps,
        max_grad_norm=config.max_grad_norm,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_strategy="steps",
        seed=config.seed,
        data_seed=config.seed,
        bf16=config.mixed_precision == "bf16",
        fp16=config.mixed_precision == "fp16",
        gradient_checkpointing=config.gradient_checkpointing,
        report_to=[],
        beta=config.beta,
    )
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "ref_model": reference_model,
        "args": training_args,
        "train_dataset": dataset,
    }
    trainer_parameters = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = DPOTrainer(**trainer_kwargs)
    started = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - started
    trainer.save_model(str(config.output_dir))
    tokenizer.save_pretrained(str(config.output_dir))
    metrics = {key: float(value) for key, value in result.metrics.items() if isinstance(value, int | float)}
    metrics["elapsed_seconds"] = elapsed
    metrics["estimated_cost_usd"] = estimate_training_cost(config, seconds=elapsed)
    write_training_metadata(config, metrics, config.output_dir)
    return metrics
