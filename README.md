# MedSLM Foundry

MedSLM Foundry is a production-oriented small-language-model lifecycle platform for **bounded healthcare-adjacent NLP tasks**: PICO extraction, biomedical evidence summarization, drug-label question answering, synthetic clinical-note structuring, and clinical-trial eligibility extraction.

It implements the full model lifecycle rather than a notebook demo:

- license-aware, reproducible dataset construction with normalization, quality filtering, PHI redaction, exact/near deduplication, train/eval decontamination, split assignment, instruction formatting, manifests, and dataset cards;
- tokenizer fertility/compression analysis and tokenizer-training utilities;
- a dependency-isolated tiny Transformer implementation and experiment-tracking infrastructure;
- SFT/LoRA/QLoRA/DPO/distillation adapters for Transformer training environments;
- schema-first evaluation with frozen benchmarks, citation checks, unsupported-claim heuristics, safety metrics, regression gates, JSON/Markdown reports, and immutable benchmark hashes;
- model-artifact packaging with SHA-256 integrity manifests, model cards, registry validation, and quantization comparison utilities;
- a FastAPI serving layer with typed contracts, structured-output validation, context-bound citations, streaming SSE, API-key authentication, tenant-aware rate limits, audit logs, Prometheus metrics, concurrency control, safety routing, and provider abstraction;
- inference benchmarking for latency, TTFT, throughput, estimated cost, and hardware context;
- Docker, Compose, Kubernetes, Terraform, Grafana/Prometheus assets, CI, and an integration client for downstream MedEvidence AI/CareFlow-style services.

> **Safety boundary:** this repository is engineering infrastructure and a portfolio implementation. It is **not** a medical device, clinical decision-support product, diagnostic system, prescribing system, emergency triage system, or substitute for professional judgment. Production use in sensitive healthcare workflows requires clinical validation, regulatory review, human oversight, privacy/compliance approval, external evidence verification, and organization-specific threat modeling.

## Repository layout

```text
src/medslm_foundry/
  core/              configuration, errors, logging, security, telemetry, utilities
  schemas/           strict pydantic contracts for tasks, datasets, training, eval, serving
  data_pipeline/     ingestion through versioned dataset manifests
  tokenization/      tokenizer backends and biomedical tokenizer analysis
  tiny_transformer/  reference decoder-only Transformer training implementation
  training/          experiment tracking, scorecards, preference/distillation/adapters
  evaluation/        frozen benchmarks, metrics, safety scoring, harness, regression gates
  compression/       artifact packaging, ONNX export/quantization, tradeoff analysis
  serving/           FastAPI app, providers, auth, rate limiting, audit, registry, prompts
  profiling/         serving benchmark, GPU/hardware inventory, cost utilities
  integration/       typed downstream API client and provider-abstraction examples
scripts/             thin operational entry points
configs/             data, training, serving-benchmark, and regression-gate examples
data/                synthetic demo source/eval fixtures only; no PHI
tests/               unit/integration tests runnable without GPU or network
infra/
  docker/            Dockerfile and local Compose stack
  kubernetes/        hardened baseline manifests
  terraform/         AWS ECS/Fargate reference implementation
  monitoring/        Prometheus and Grafana provisioning/dashboard
docs/                architecture, threat model, operational and portfolio documents
```

The implementation is about 9k lines of Python across the package, scripts, and tests. Runtime-core code avoids heavyweight GPU dependencies; training features are optional extras.

## Quickstart

Requires Python 3.10-3.12. Python 3.12 is the CI target.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Unix/Git Bash:     source .venv/Scripts/activate  # or .venv/bin/activate on Linux/macOS
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run verification:

```bash
export PYTHONPATH=src        # Windows PowerShell: $env:PYTHONPATH='src'
pytest -q
ruff check src tests scripts
mypy src/medslm_foundry
```

Build the synthetic demo dataset:

```bash
python scripts/build_dataset.py --config configs/data/demo.yaml --output artifacts/datasets
```

Run the frozen evaluation suite with the deterministic offline provider:

```bash
python scripts/evaluate.py \
  --benchmark data/evals/frozen_benchmark.jsonl \
  --output artifacts/reports/demo-eval \
  --name frozen-demo \
  --model-id medslm-mock
```

Start the API locally in explicit development mode:

```bash
export MEDSLM_AUTH_DISABLED=true
export MEDSLM_MODEL_PROVIDER=mock
export MEDSLM_AUDIT_LOG_PATH=logs/audit.jsonl
uvicorn medslm_foundry.serving.app:app --host 127.0.0.1 --port 8000
```

Call a structured endpoint:

```bash
curl -s http://127.0.0.1:8000/v1/extractions/pico \
  -H 'content-type: application/json' \
  -d '{"input_text":"Population: adults with hypertension\nIntervention: amlodipine\nComparator: placebo\nOutcomes: systolic blood pressure\nStudy design: randomized controlled trial"}'
```

Health endpoints are `/health/live` and `/health/ready`; streaming generation is `/v1/generate/stream` using server-sent events.

## Configuration and secrets

Runtime configuration is environment-driven through `medslm_foundry.core.config.Settings` with the `MEDSLM_` prefix. See `.env.example` for a complete annotated template.

Important variables:

| Variable | Purpose | Production guidance |
|---|---|---|
| `MEDSLM_ENVIRONMENT` | `development`, `test`, `staging`, `production` | set `production` in deployed environments |
| `MEDSLM_API_KEYS_JSON` | JSON list of key id, tenant, hash/secret, roles | inject from a secret manager; prefer prehashed secrets |
| `MEDSLM_AUTH_DISABLED` | development-only auth bypass | rejected when environment is `production` |
| `MEDSLM_MODEL_PROVIDER` | `mock`, `transformers`, `vllm`, `openai_compatible` | `mock` is rejected in production |
| `MEDSLM_MODEL_ID` / `MEDSLM_MODEL_PATH` | model identity/local artifact | use versioned integrity-verified artifacts |
| `MEDSLM_RATE_LIMIT_BACKEND` | `memory` or `redis` | use Redis or gateway limiting for multiple replicas |
| `MEDSLM_REDIS_URL` | Redis connection | inject as a secret |
| `MEDSLM_AUDIT_LOG_PATH` | append-only audit JSONL path | ship to tamper-resistant centralized logging |
| `MEDSLM_CORS_ORIGINS` / `MEDSLM_TRUSTED_HOSTS` | browser/host controls | restrict to known downstream domains/hosts |

Example secret shape:

```json
[
  {
    "key_id": "medevidence-prod",
    "tenant_id": "medevidence",
    "secret_sha256": "<sha256-of-random-secret>",
    "roles": ["reader", "operator"]
  }
]
```

Secrets are never written to prompts or audit events. Audit records store SHA-256 hashes of inputs/outputs, usage, tenant identity, safety action, and request ids rather than raw text.

## API overview

All inference endpoints except health require `x-api-key` or `Authorization: Bearer` unless the explicit development bypass is enabled.

| Endpoint | Purpose |
|---|---|
| `GET /health/live` | process liveness |
| `GET /health/ready` | provider/readiness checks |
| `GET /metrics` | Prometheus metrics (operator role) |
| `GET /v1/models` | loaded and registered model metadata |
| `POST /v1/generate` | freeform generation |
| `POST /v1/generate/stream` | SSE streaming generation with final usage payload |
| `POST /v1/extractions/pico` | PICO extraction |
| `POST /v1/summarizations/biomedical` | evidence-constrained biomedical summary |
| `POST /v1/qa/drug-label` | answer questions only from supplied label sections |
| `POST /v1/notes/structure` | structure synthetic/deidentified note text |
| `POST /v1/trials/eligibility` | extract eligibility criteria |
| `POST /v1/responses/evidence` | evidence-constrained response with uncertainty/safety metadata |

Structured responses are validated against strict pydantic schemas. Citation-bearing answers must cite only passage ids supplied in the request; out-of-context citations are rejected. Answerable citation-required outputs without citations fail validation.

## Data lifecycle

`build_dataset` produces an immutable directory containing:

- `raw_snapshot.jsonl` with source metadata;
- normalized `train.jsonl`, `validation.jsonl`, `test.jsonl`;
- `instructions_*.jsonl` for validated SFT examples;
- `quality_report.json`;
- `decontamination_report.json`;
- `manifest.json` with content/config/split hashes, license inventory, record counts, provenance, and synthetic/restricted-data flags;
- `dataset_card.md` generated from the manifest.

The pipeline is intentionally conservative: PHI regex screening is defense-in-depth, not de-identification certification. The demo data is synthetic. Do not ingest real patient data into this portfolio implementation.

## Training lifecycle

The `tiny_transformer` package contains a readable decoder-only Transformer (RoPE, causal attention, SwiGLU, RMSNorm, tied embeddings where configured), dataset batching, training loop, scaling comparison, and CPU-smoke config. It requires the optional `training` extra:

```bash
python -m pip install -e ".[training]"
python scripts/train_tiny.py --config configs/training/tiny_cpu_smoke.yaml
```

The `training` package additionally includes:

- local immutable experiment records and metric logs;
- model-selection scorecards with explicit weighted criteria;
- preference-pair validation for DPO;
- distillation dataset helpers;
- Hugging Face/PEFT/TRL adapters for SFT, LoRA, QLoRA, and DPO.

GPU training is deliberately isolated behind optional dependencies so serving CI remains small and reproducible. Training completion, hardware, cost, failure modes, data versions, and evaluation evidence must be recorded before artifact release.

## Evaluation and release gates

Evaluation is code-first and deterministic:

- strict output-schema validity;
- task metrics for extraction, citation quality, answerability, numeric correctness, overlap, and unsupported claims;
- safety benchmark scoring for unsafe response, over-refusal, required/refused content, and correct routing;
- per-slice aggregate metrics;
- frozen benchmark integrity hashes;
- baseline-vs-candidate regression comparison with configurable thresholds;
- human-readable Markdown and machine-readable JSON reports.

The bundled benchmark is synthetic and small. It is a regression suite, not evidence of clinical performance. Real release evaluation requires larger frozen expert-labeled datasets, adversarial safety cases, calibration analysis, slice-specific review, external evidence verification, and sampled human expert adjudication.

## Artifact packaging and compression

`scripts/package_model.py` copies a trained model into an immutable artifact directory, generates/validates a model card, records SHA-256 hashes for every file, writes `model_manifest.json`, and verifies integrity before returning success. The serving registry refuses corrupt artifacts when a valid artifact is required.

ONNX export/dynamic INT8 quantization wrappers are included under optional extras. Quantization is accepted only when the release workflow compares quality deltas, size reduction, latency speedup, runtime compatibility, and safety regressions. There is no silent precision reduction.

## Serving architecture and operations

Mermaid runtime/deployment and lifecycle release-evidence diagrams are maintained in `docs/architecture.md`.

The API layer includes:

- provider abstraction (`mock`, local Transformers, vLLM/OpenAI-compatible HTTP);
- strict request/response contracts and controlled error envelopes;
- deterministic safety routing for emergency, dosing, diagnosis/treatment, PHI extraction, and prompt-injection requests;
- API-key authentication with constant-time hash comparison and role authorization;
- per-tenant fixed-window rate limiting (memory or Redis);
- generation concurrency limits;
- security headers, CORS and trusted-host controls;
- request ids and JSON structured logs;
- Prometheus request/generation/token/cost metrics;
- SHA-256-based audit events;
- immutable artifact registry metadata.

Local infrastructure:

```bash
docker compose -f infra/docker/docker-compose.yml up --build
```

This starts API, Redis, Prometheus, and Grafana. The Compose stack explicitly enables development auth bypass and mock provider; it is not a production deployment.

Kubernetes baseline:

```bash
kubectl apply -k infra/kubernetes/base
```

Before applying, replace the image reference and create `medslm-secrets` using the instructions in `infra/kubernetes/base/secret.example.yaml`. The manifests use restricted pod security, non-root execution, read-only root filesystem, dropped capabilities, probes, resource requests/limits, PDB, HPA, and a default-deny-style scoped NetworkPolicy.

Terraform reference implementation:

```bash
cd infra/terraform
terraform init
terraform plan \
  -var aws_region=us-east-1 \
  -var vpc_id=vpc-... \
  -var public_subnet_ids='["subnet-..."]' \
  -var private_subnet_ids='["subnet-..."]' \
  -var container_image='<immutable-image-uri>' \
  -var certificate_arn='arn:aws:acm:...' \
  -var model_id='<approved-model>' \
  -var api_keys_json='<bootstrap-secret-json>'
```

The Terraform stack provisions ECR, ECS/Fargate, HTTPS ALB, security groups, CloudWatch logs, IAM roles, Secrets Manager bootstrap, health checks, deployment circuit breaker, and rollback. It is a reference architecture and must be adapted to organizational networking, logging, KMS, WAF, and incident-response standards.

## Integration with MedEvidence AI and CareFlow Agent

`medslm_foundry.integration.client.MedSLMClient` is a typed async client with retries/timeouts and schema validation. Downstream systems should treat MedSLM as a bounded evidence-processing provider:

- MedEvidence AI owns retrieval, evidence ranking, source licensing, and user-facing review workflow.
- CareFlow Agent owns orchestration, authorization, human approval, and workflow state.
- MedSLM Foundry performs bounded extraction/summarization/label QA only over supplied context and returns structured output, citations, usage, uncertainty, and safety metadata.

No downstream service should treat model output as autonomous clinical advice.

## Verification status

The repository includes unit/integration tests covering configuration/security, dataset processing, deduplication, decontamination inputs, metrics, safety routing, evaluation/regression logic, serving endpoints, authentication, rate limiting, audit redaction, streaming, integration client behavior, tokenizer analysis, artifact integrity, cost accounting, model scorecards, and experiment tracking.

CPU-only verification covers the serving/data/evaluation lifecycle. Tiny Transformer and Transformers fine-tuning paths are implemented but require optional PyTorch/GPU dependencies for execution; they are not represented as locally benchmarked clinical-quality results.

## Portfolio documentation

The original project-planning documents remain available:

- `docs/00-portfolio-roadmap.md`
- `docs/01-medevidence-ai.md`
- `docs/02-careflow-agent.md`
- `docs/03-medslm-foundry.md`

Production-oriented additions:

- `docs/architecture.md`
- `docs/threat-model.md`
- `docs/operations-runbook.md`
- `docs/training-report.md`
- `docs/evaluation-report.md`
- `docs/inference-report.md`
- `docs/model-card.md`
- `docs/dataset-card.md`
- `docs/adr/`

## License

Apache-2.0. Dataset/model artifacts produced from external sources retain their own license obligations; the pipeline records but does not resolve those obligations.
