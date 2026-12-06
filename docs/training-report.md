# Training Report

## Status

This repository implements the training lifecycle but the local development environment used for CPU-only verification did not include PyTorch. Therefore no tiny-Transformer or foundation-model fine-tuning result is claimed here. This is intentional honesty rather than a gap hidden behind synthetic metrics.

Implemented components:

- decoder-only tiny Transformer model definition;
- dataset batching and training-loop utilities;
- CPU smoke configuration;
- scaling-comparison helpers;
- local experiment tracking;
- model-selection scorecards;
- preference-pair validation;
- distillation helpers;
- SFT/LoRA/QLoRA/DPO adapter wrappers for Transformers/PEFT/TRL.

## Reproducing the CPU smoke run in a training environment

```bash
python -m pip install -e ".[training]"
python scripts/build_dataset.py --config configs/data/demo.yaml --output artifacts/datasets
python scripts/train_tiny.py --config configs/training/tiny_cpu_smoke.yaml
```

The smoke run is intended to validate forward/backward execution, loss decrease mechanics, checkpoint writing, experiment records, and hardware capture. It is not expected to produce a useful healthcare model.

## Adapter examples

Example configurations are provided in:

- `configs/training/sft_lora.example.yaml`
- `configs/training/sft_qlora.example.yaml`
- `configs/training/dpo.example.yaml`

Before using them, replace placeholder model/dataset paths, verify licenses, choose target hardware, and record a model-selection scorecard. QLoRA/LoRA hyperparameters must be selected through measured experiments rather than copied as canonical values.

## Experiment record contract

Every training run should produce:

- run id;
- immutable config JSON and config hash;
- dataset version and artifact hashes;
- hardware/platform/CUDA/dependency context;
- step-level metrics JSONL;
- final metrics and failure mode if any;
- cost estimate where hardware pricing is configured;
- artifact URI;
- evaluation report links.

The local tracker writes these under a run directory. Production may integrate MLflow/W&B, but must preserve the same lineage contract.

## Required training evidence before release

1. Base-model license and intended-use review.
2. Tokenizer analysis including biomedical term fertility and context utilization.
3. Dataset manifest, quality report, decontamination report, and human-readable dataset card.
4. Training/validation loss curves and checkpoint-selection rationale.
5. Ablation or comparison against base model and approved baseline.
6. Frozen benchmark performance with confidence intervals.
7. Safety and over-refusal evaluation.
8. Bias/slice review appropriate to the workflow.
9. Hardware, energy/time/cost estimate.
10. Failure analysis and explicit residual limitations.

## Data limitations

The bundled corpus is synthetic demonstration data. It is not representative biomedical training data. Real corpus construction requires legal/license review, domain-expert curation, decontamination at source level, demographic/specialty coverage analysis, duplication control across source versions, and privacy governance.

## Training-risk notes

- Small models can memorize rare or duplicated text; deduplication and canary tests are required for real corpora.
- Instruction tuning does not remove unsafe base-model knowledge or behavior.
- DPO depends on high-quality preference labels and can amplify annotator bias.
- Distillation can import teacher errors and license restrictions.
- QLoRA reduces memory, not validation requirements.
- Checkpoint selection using the same benchmark used for release claims is leakage-prone; use separate validation and frozen test sets.
