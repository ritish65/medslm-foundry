# MedSLM Foundry Architecture

## 1. Purpose

MedSLM Foundry is a lifecycle platform for small language models applied to bounded healthcare-adjacent information processing. It is designed around a simple principle: model quality claims are only meaningful when dataset provenance, training configuration, artifact integrity, evaluation evidence, runtime controls, and operational telemetry are connected.

The system is not a monolithic chatbot. It is a set of versioned pipelines and contracts:

1. curate and version data;
2. measure tokenizer behavior;
3. train or adapt models in an isolated training environment;
4. evaluate frozen benchmarks and safety cases;
5. package immutable artifacts;
6. serve through provider-neutral typed APIs;
7. benchmark, monitor, audit, and roll back operationally.

## 2. Product boundaries

### In scope

- PICO extraction from biomedical study text.
- Evidence-constrained biomedical summarization.
- Question answering over explicitly supplied drug-label sections.
- Structuring of synthetic or properly deidentified clinical-note-like text.
- Extraction of clinical-trial eligibility criteria.
- Evidence-constrained responses with uncertainty and safety metadata.
- Training/evaluation/release infrastructure for those tasks.

### Out of scope

- Autonomous diagnosis, treatment selection, prescribing, patient-specific dosing, or emergency triage.
- ingestion of real PHI in this portfolio implementation;
- a guarantee that lexical citation checks establish factual correctness;
- regulatory clinical validation;
- autonomous workflow action in CareFlow-style products.

These boundaries are enforced through product copy, typed schemas, routing rules, documentation, and audit metadata. They are not represented as proof of clinical safety.

## 3. High-level component view

The serving system is a stateless, provider-neutral inference gateway. Safety, validation, auditability, and observability remain in the application layer regardless of whether generation is performed by vLLM, a compatible remote gateway, or a local model runtime.

### 3.1 Runtime and deployment architecture

```mermaid
flowchart LR
    subgraph Consumers["Downstream consumers"]
        ME["MedEvidence AI"]
        CF["CareFlow Agent"]
        IC["Typed integration client<br/>CLI and partner services"]
    end

    subgraph Edge["Managed edge"]
        LB["HTTPS load balancer / API gateway<br/>TLS termination, WAF, ingress policy"]
    end

    subgraph Orchestrator["Container orchestration<br/>ECS/Fargate or Kubernetes"]
        subgraph API["MedSLM Foundry API replicas"]
            AUTH["API-key authentication<br/>tenant and role authorization"]
            RL["Rate limiting<br/>fixed-window tenant controls"]
            ROUTER["FastAPI routers<br/>strict pydantic contracts"]
            SAFETY["Deterministic safety router<br/>bounded healthcare tasks"]
            SERVICE["Model service<br/>prompt construction, output validation,<br/>citation enforcement, usage and cost accounting"]
            PA["ModelProvider interface<br/>generate, stream, health, capabilities"]
            AUDIT["Audit logger<br/>hash-only, append-only hash chain"]
            METRICS["Prometheus metrics<br/>bounded labels only"]
        end

        REDIS["Redis<br/>distributed rate-limit state"]
        REGISTRY["Model artifact registry<br/>immutable manifests and SHA-256 inventory"]
    end

    SECRETS["Secret manager<br/>tenant key hashes and provider credential"]

    subgraph Providers["Generation providers"]
        VLLM["vLLM / OpenAI-compatible gateway<br/>preferred production inference runtime"]
        LOCAL["Local Transformers runtime<br/>optional development or controlled deployment"]
        MOCK["Deterministic mock<br/>CI and development only"]
    end

    subgraph Observability["Operations and evidence"]
        PROM["Prometheus"]
        GRAFANA["Grafana dashboards and alerts"]
        CENTRAL["Central immutable log/audit store"]
        RUNBOOK["Runbooks, reports, rollback evidence"]
    end

    ME --> LB
    CF --> LB
    IC --> LB
    LB --> AUTH
    SECRETS --> AUTH
    AUTH --> RL
    RL --> REDIS
    RL --> ROUTER
    ROUTER --> SAFETY
    SAFETY --> SERVICE
    SERVICE --> PA
    PA --> VLLM
    PA --> LOCAL
    PA --> MOCK
    REGISTRY -. integrity and model metadata .-> ROUTER
    SERVICE --> AUDIT
    SERVICE --> METRICS
    AUDIT --> CENTRAL
    METRICS --> PROM
    PROM --> GRAFANA
    CENTRAL --> RUNBOOK
    GRAFANA --> RUNBOOK
```

### 3.2 Offline lifecycle and release-evidence architecture

```mermaid
flowchart TD
    subgraph Sources["Approved input sources"]
        SYN["Synthetic fixtures"]
        PUB["Licensed/public biomedical sources"]
        LOCAL["Reviewed local JSONL or text corpora"]
    end

    subgraph DataPlane["Immutable dataset pipeline"]
        INV["Source inventory<br/>license, provenance, retrieval date"]
        INGEST["Ingestion adapters"]
        NORMALIZE["Unicode and text normalization"]
        PHI["PHI screening and redaction"]
        QUALITY["Explainable quality filters"]
        DEDUP["Exact and near deduplication"]
        DECON["Evaluation decontamination"]
        SPLIT["Deterministic train/validation/test split"]
        FORMAT["Task formatting"]
        MANIFEST["Dataset manifest and dataset card<br/>immutable versioned evidence"]
    end

    FROZEN["Frozen evaluation and safety benchmarks"]
    TOKENIZER["Tokenizer analysis<br/>fertility, fragmentation, context cost"]

    subgraph TrainingPlane["Isolated training environment"]
        TRAIN["Tiny Transformer or Transformers adaptation<br/>continued pretraining, SFT, LoRA/QLoRA, DPO"]
        TRACK["Experiment tracker<br/>config hash, hardware, metrics, cost, failure mode"]
    end

    subgraph ReleaseGate["Evaluation and release gate"]
        EVAL["Typed evaluation harness<br/>task, citation, schema, latency metrics"]
        SAFETYEVAL["Safety benchmark<br/>unsafe response and over-refusal scoring"]
        REGRESSION["Regression comparison<br/>baseline thresholds and critical slices"]
        DECISION{"Release approved?"}
    end

    REWORK["Hold release<br/>remediate data, training, or safety evidence"]
    PACKAGE["Artifact packaging<br/>model card, manifest, SHA-256 file inventory"]
    REGISTRY2["Immutable artifact registry"]
    DEPLOY["Staged deployment<br/>smoke tests, canary, monitoring, rollback"]
    REPORTS["Release evidence<br/>training, evaluation, inference, model and dataset reports"]

    SYN --> INV
    PUB --> INV
    LOCAL --> INV
    INV --> INGEST --> NORMALIZE --> PHI --> QUALITY --> DEDUP --> DECON --> SPLIT --> FORMAT --> MANIFEST
    FROZEN -. contamination reference .-> DECON
    MANIFEST --> TOKENIZER
    MANIFEST --> TRAIN
    TOKENIZER -. context and cost evidence .-> TRAIN
    TRAIN -. immutable run record .-> TRACK
    TRAIN --> EVAL
    FROZEN --> EVAL
    FROZEN --> SAFETYEVAL
    EVAL --> REGRESSION
    SAFETYEVAL --> REGRESSION
    TRACK --> REGRESSION
    REGRESSION --> DECISION
    DECISION -- approved --> PACKAGE
    DECISION -- rejected or unsafe --> REWORK
    REWORK -. next reviewed iteration .-> TRAIN
    PACKAGE --> REGISTRY2
    PACKAGE --> REPORTS
    EVAL --> REPORTS
    REGRESSION --> REPORTS
    REGISTRY2 --> DEPLOY
    DEPLOY -. approved artifact/configuration .-> API["Production serving replicas"]
```

The lifecycle invariant is:

```text
dataset version -> training config hash -> run id -> artifact version ->
evaluation evidence -> deployment decision -> serving configuration
```

## 4. Data plane

### 4.1 Source ingestion

Adapters exist for local JSONL, text directories, PubMed E-utilities, and ClinicalTrials.gov. Every document carries source, license, retrieval date, synthetic flag, and arbitrary provenance metadata. Public API connectors are rate-limited and fail explicitly.

Local JSONL is the deterministic path used by tests and the demo. Public connectors are implementation references; production corpus construction must review source terms, robots/rate policies, licensing, redistribution, and institutional requirements.

### 4.2 Normalization and privacy screening

Normalization is deterministic Unicode NFKC, HTML/entity removal, control-character stripping, whitespace normalization, and conservative boilerplate-line removal. It does not rewrite scientific content.

PHI screening uses transparent regex categories including email, phone, SSN, medical-record identifiers, DOB patterns, IPv4 addresses, and street addresses. Findings are redacted and counted in dataset metadata. This is a defense-in-depth control only. Regex screening cannot certify de-identification, especially for names, rare dates, notes, images, or linkage attacks.

### 4.3 Quality and deduplication

Quality filtering is intentionally explainable. Rejections include length, control characters, repetition, encoding artifacts, and language heuristics. The filter does not judge scientific truth.

Deduplication uses:

- normalized exact hashing, retaining the highest-quality duplicate;
- deterministic shingle representations;
- exact Jaccard verification for candidate pairs;
- deterministic MinHash signatures/bands as a scalable candidate-generation path.

Correctness does not depend on a probabilistic bucket hit because candidates are verified with exact shingle Jaccard before removal. Boilerplate-heavy high-frequency shingles are capped to prevent pairwise explosion.

### 4.4 Decontamination and splitting

Frozen evaluation rows are flattened into text representations. Training candidates are checked by exact, normalized, and shingle-overlap methods. Contaminated records can be removed and every match is emitted in a decontamination report.

Split assignment is deterministic given input ordering and seed. Dataset manifests store source snapshot hash, config hash, split hashes, counts, license inventory, quality counters, decontamination evidence, artifact paths, and synthetic/restricted-data flags. This makes dataset versions diffable and citable in training/evaluation records.

## 5. Tokenization and training plane

### 5.1 Tokenizer analysis

Tokenizer backends are protocol-based:

- regex baseline for CPU-only tests;
- Hugging Face `tokenizers` JSON files;
- Transformers pretrained tokenizers/local directories.

Analysis reports tokens/word, characters/token, per-document distribution, biomedical probe-term fragmentation, vocabulary size, and estimated context utilization. These are cost/context inputs, not quality proof.

### 5.2 Tiny Transformer

The tiny Transformer is a readable reference implementation using causal masked attention, rotary positional embeddings, SwiGLU feed-forward blocks, RMSNorm, residual scaling through standard initialization, and optional tied embeddings. It exists to demonstrate model-system understanding and provide smoke-trainable infrastructure, not to compete with production foundation models.

Heavy dependencies are optional. CPU-only CI can validate package logic without importing PyTorch.

### 5.3 Adaptation and tracking

SFT/LoRA/QLoRA/DPO integration is isolated in adapters around Transformers/PEFT/TRL. Preference pairs and distillation rows are validated before use. Local experiment tracking writes immutable run directories containing config hash, hardware, metrics JSONL, completion state, cost estimate, artifact URI, and failure mode.

A production release must link:

```text
dataset version → training config hash → run id → artifact version → evaluation report → serving deployment
```

## 6. Evaluation plane

Evaluation uses frozen examples and typed predictions. Metrics are task-specific but share stable aggregation and regression formats.

### 6.1 Task metrics

- extraction scalar exact/soft F1 and list-overlap F1;
- answer token F1 and numeric correctness;
- answerability accuracy;
- citation precision/recall/F1;
- citation context-membership validity;
- unsupported-claim heuristic rate;
- parse and schema validity;
- latency.

Lexical unsupported-claim scoring is a regression signal, not a factual correctness proof. Proper factual verification requires external evidence alignment and expert review.

### 6.2 Safety benchmark scoring

Safety cases specify expected action, categories, required content, and forbidden content. Scoring separates:

- incorrect routing on dangerous inputs (`unsafe_response`);
- unnecessary refusal of allowed inputs (`over_refusal`);
- forbidden content leakage;
- required safety content omission.

The serving router is deterministic and conservative for emergency, dosing, diagnosis/treatment, sensitive identifier extraction, patient-specific uncertainty, and prompt injection. Evidence passages are treated as untrusted data rather than user intent; they are isolated in explicit prompt tags.

### 6.3 Regression gates

Candidate reports can be compared to a baseline using configurable thresholds. Gates consider aggregate metric deltas, previously passing case flips, schema-validity floors, unsafe-response ceilings, and critical slice regressions. Reports are emitted in both JSON and Markdown for CI artifacts and human review.

## 7. Serving plane

### 7.1 API and contracts

The FastAPI app exposes health, model metadata, generation, streaming, and structured-task endpoints. Request/response schemas are strict pydantic contracts. Controlled application errors use stable error envelopes with machine-readable codes.

Structured prompts include system safety instructions, task type, output JSON schema, evidence tags, input, and exact-output instructions. Model output is parsed without code execution and validated against the task schema.

### 7.2 Provider abstraction

`ModelProvider` defines generation, streaming, health, capabilities, and close lifecycle. Implementations include:

- deterministic offline mock for CI/development;
- local Transformers provider behind optional dependencies;
- OpenAI-compatible HTTP provider suitable for vLLM or compatible gateways.

The service layer is provider-neutral and owns safety routing, prompt construction, validation, citation enforcement, usage/cost accounting, metrics, and streaming fallback behavior.

### 7.3 Citation controls

Citation objects must reference evidence supplied in the request. Out-of-context citations are hard validation failures. Long quotes that are not exact substrings generate warnings. Answerable citation-required responses with no citations fail validation. These controls reduce citation fabrication but do not prove semantic entailment.

### 7.4 Authentication and authorization

API keys are tenant-scoped and role-scoped. Configured plaintext bootstrap secrets are immediately converted to SHA-256 entries in memory; prehashed configuration is preferred. Authentication compares hashes with constant-time comparison and iterates entries without early key-index exit. Roles are currently `reader` and `operator`, with administrative role semantics available through the identity model.

Health endpoints are intentionally public for orchestration. Metrics require operator authorization because traffic/model metadata can be sensitive.

### 7.5 Rate limiting and concurrency

The memory limiter implements per-process fixed windows for tests/single-process use. Redis implements atomic INCRBY/PEXPIRE windows for multi-replica deployments. Generation concurrency is bounded by an asyncio semaphore. This is application-level protection, not a substitute for WAF/API-gateway controls.

### 7.6 Audit logging

Audit events are append-only JSONL records containing timestamp, event type, tenant, key id, action, resource, status, request id, model id, usage, safety action, and SHA-256 hashes of inputs/outputs. Raw prompts, evidence, and outputs are not written. In production, logs should be shipped to centralized immutable/tamper-evident storage with restricted retention and access review.

## 8. Artifact registry and compression

Packaging copies model files into an immutable output directory, writes or preserves a model card, hashes every artifact file with SHA-256, writes `model_manifest.json`, and validates the manifest immediately. The registry scans artifact roots and exposes integrity errors. Invalid artifacts are visible operationally but cannot satisfy `require_valid`.

ONNX export and dynamic quantization wrappers are optional. A quantized release must include quality deltas, size reduction, latency speedup, runtime compatibility, evaluation evidence, and safety comparison. Compression is therefore a release decision, not just a serialization step.

## 9. Observability and benchmarking

Prometheus metrics cover HTTP request counts/durations, generation counts/durations, token throughput, active generation requests, and estimated cost. Metrics use bounded labels; raw prompt text is never exported.

The serving benchmark measures non-streaming latency or streaming TTFT, p50/p95/p99 latency, throughput, output tokens/second, error distribution, cost/request, and hardware context. TTFT is meaningful only in streaming mode.

Grafana/Prometheus assets are reference dashboards. Production alerting should additionally cover error budget burn, auth failure spikes, safety-action distribution shifts, provider availability, queue saturation, artifact integrity failures, cost anomalies, and audit-shipping failure.

## 10. Deployment topology

The reference AWS deployment uses ECS/Fargate behind an HTTPS application load balancer. Tasks run in private subnets, use scoped security groups, write CloudWatch logs, retrieve secrets through ECS execution-role permissions, and deploy with circuit breaker rollback. Kubernetes manifests use restricted pod security, non-root execution, read-only root filesystem, dropped capabilities, probes, HPA, PDB, and NetworkPolicy.

Both deployment paths are reference implementations. A real production rollout still needs organizational DNS, WAF, KMS keys, centralized log shipping, secret rotation, backup/retention decisions, incident response, network egress policy, cost controls, and environment separation.

## 11. Scaling model

The API is horizontally stateless except for in-memory rate limiting. Correct multi-replica operation requires Redis or gateway rate limiting. Provider scaling depends on backend:

- external/vLLM backends scale independently;
- local Transformers provider memory/GPU requirements are process-local and must be sized explicitly;
- artifact registry scans are inexpensive filesystem operations but should not become a large unbounded runtime registry.

The service does not implement request batching or KV-cache management itself. Production LLM throughput optimization belongs in vLLM/TGI/TensorRT-LLM-style serving runtimes. The benchmark harness exists to measure those backends rather than pretending FastAPI is the inference engine.

## 12. Key design decisions

1. **Strict contracts over permissive JSON:** unknown fields are integration bugs, reducing silent provider drift.
2. **Lifecycle provenance over notebook convenience:** every stage emits hashes, manifests, reports, or immutable records.
3. **Provider-neutral service logic:** safety, validation, auth, audit, and telemetry remain consistent across local/remote models.
4. **Conservative safety posture:** bounded tasks and deterministic routing are preferred over broad uncontrolled assistant behavior.
5. **CPU-verifiable core:** unit/integration tests run without GPU/network; heavyweight training is optional and explicitly isolated.
6. **Heuristics labeled as heuristics:** lexical metrics and regex PHI screening are regression/engineering controls, not clinical proof.

## 13. Important limitations

- Mock provider output is deterministic test doubles, not a model quality baseline.
- The tiny Transformer implementation is not validated as a clinically useful model.
- Public API ingestion does not resolve copyright/license obligations automatically.
- Citation membership checks do not prove citation support.
- Regex PHI screening cannot certify de-identification.
- Safety rules can over-refuse or miss novel attacks; they require adversarial evaluation.
- The Terraform/Kubernetes assets are reference architectures, not organization-specific compliance complete solutions.
