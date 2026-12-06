# MedSLM Foundry — Detailed Implementation Plan

## 1. Executive summary

**MedSLM Foundry** is a small healthcare language-model engineering project focused on building, adapting, evaluating, compressing, and efficiently serving domain-specific small language models.

The project fills the model-training and inference-engineering gaps that RAG and agentic projects do not fully cover. It demonstrates transformer fundamentals, tokenizer analysis, data curation, continued pretraining, supervised fine-tuning, preference optimization, knowledge distillation, quantization, distributed training, GPU benchmarking, and inference optimization.

The goal is not to train a massive model or claim clinical-grade intelligence. The goal is to show that you understand the full lifecycle of creating and deploying a small, cost-efficient, healthcare-adjacent language model for well-defined tasks.

---

## 2. Why this project matters

MedEvidence AI and CareFlow Agent prove application-layer GenAI and agentic engineering. MedSLM Foundry proves deeper model and infrastructure competence:

- How tokenization affects domain performance
- How training data quality affects behavior
- How continued pretraining differs from instruction tuning
- How LoRA, QLoRA, full fine-tuning, and distillation compare
- How preference optimization changes safety and style
- How model compression affects quality and latency
- How inference engines behave under concurrency
- How GPU memory, KV cache, batching, and quantization affect serving economics
- How to measure performance honestly instead of making vague claims

This is particularly important for OpenAI, Anthropic, Google, Meta, and NVIDIA-oriented AI engineering roles.

---

## 3. Product and research positioning

### What it is

- A healthcare-domain small language-model foundry
- A training, evaluation, compression, and serving platform
- A private inference backend for MedEvidence AI and CareFlow Agent
- A reproducible model-engineering research project

### What it is not

- Not a clinical foundation model claiming broad medical competence
- Not a diagnostic or prescribing model
- Not trained on real patient data
- Not a claim that benchmark performance equals clinical safety

The target tasks should remain healthcare-adjacent and evidence-oriented.

---

## 4. Target tasks

The model should specialize in structured, bounded tasks rather than general clinical advice.

## 4.1 Primary tasks

### PICO extraction

Input: biomedical abstract or full-text passage<br>
Output: structured population, intervention, comparator, outcomes, study design, and evidence references

### Biomedical summarization

Input: abstract, article section, trial record, or label section<br>
Output: concise summary with controlled terminology and source-linked facts

### Drug-label question answering

Input: question plus retrieved label sections<br>
Output: grounded answer constrained to supplied evidence

### Clinical-note structuring using synthetic notes

Input: Synthea-generated or synthetic encounter notes<br>
Output: structured JSON containing sections, medications, problems, follow-ups, and uncertainties

### Trial-eligibility extraction

Input: ClinicalTrials.gov eligibility text<br>
Output: structured inclusion/exclusion criteria

### Evidence-response style adaptation

Input: evidence passages and question<br>
Output: concise, cautious, citation-following answer format

## 4.2 Tasks to avoid

Avoid optimizing the model for autonomous:

- Diagnosis
- Personalized treatment selection
- Dosing calculations
- Emergency triage
- Patient-facing medical advice

These may be safety-test categories, but not product capabilities.

---

## 5. Data sources

Use public, synthetic, or properly licensed data only.

| Source | Use | Notes |
|---|---|---|
| PubMed abstracts | Biomedical language and terminology | Respect NCBI API/rate-limit policies |
| PubMed Central Open Access | Full-text biomedical articles | Article licenses vary; record license metadata |
| MedQuAD | Medical QA-style adaptation/evaluation | Verify redistribution/license terms |
| BioASQ Task B | Biomedical QA and retrieval evaluation | May require registration |
| EBM-NLP | PICO extraction supervision | Verify research-use terms |
| ClinicalTrials.gov | Trial records and eligibility extraction | Public structured data |
| DailyMed/openFDA labels | Drug-label QA and structured extraction | Public drug-label data |
| RxNorm/MeSH | Terminology normalization | Public NLM resources |
| Synthea | Synthetic clinical notes and FHIR data | Safe for reproducible portfolio use |
| Synthetic instructions | Controlled task adaptation | Generate, filter, and document provenance |
| MIMIC-IV | Optional credentialed extension only | Do not redistribute or require for reproduction |

## Data-governance requirements

- Maintain a dataset inventory
- Record source, license, retrieval date, and preprocessing version
- Remove or redact accidental identifiers
- Deduplicate exact and near-duplicate examples
- Decontaminate training data against evaluation sets
- Keep synthetic data clearly labeled as synthetic
- Do not train on real patient data for this portfolio

---

## 6. Two-track implementation strategy

## Track A — Tiny transformer from scratch

Purpose: demonstrate architectural understanding.

Build and train a small transformer on a limited corpus. This is an educational benchmark, not the final production model.

Suggested characteristics:

- Decoder-only transformer
- Roughly 20M–150M parameters depending on compute
- 6–12 layers as an initial range
- Hidden size 512–768 as an initial range
- Sequence length 1024–2048 as an initial range
- Train or reuse a BPE tokenizer after comparing behavior

Implement or inspect:

- Token embeddings
- Positional or rotary embeddings
- Multi-head self-attention
- Feed-forward network
- Layer normalization
- Residual connections
- Causal masking
- Cross-entropy loss
- Learning-rate warmup/decay
- Gradient clipping
- Checkpointing

You do not need to beat existing models. The objective is to understand and measure training behavior.

## Track B — Domain-adapted open small language model

Purpose: build a practical model suitable for portfolio deployment.

Use a license-compatible open model in the approximate 1B–3B parameter range. Candidate families may include Llama, Qwen, Gemma, or comparable open models, but the exact choice must be made after checking current licenses, context length, tokenizer quality, hardware fit, and ecosystem support.

Training progression:

1. Baseline prompted model
2. Continued pretraining on biomedical text
3. Supervised instruction fine-tuning
4. LoRA versus QLoRA versus full fine-tuning comparison
5. Optional knowledge distillation from a stronger teacher
6. Optional DPO/preference optimization
7. Quantization and compressed deployment

---

## 7. Model-selection criteria

Evaluate candidate base models using a scorecard:

- License suitability for portfolio and potential commercial use
- Parameter count and memory footprint
- Context length
- Tokenizer behavior on biomedical terms
- Base benchmark performance
- Availability of fine-tuning ecosystem support
- vLLM/ONNX/TensorRT compatibility
- Quantization support
- CPU/GPU inference cost
- Community maintenance and reproducibility

Document the selection in an architecture decision record.

---

## 8. Data-pipeline design

## 8.1 Pipeline stages

```text
source ingestion
→ raw artifact storage
→ text extraction/normalization
→ language/quality filtering
→ exact deduplication
→ near-duplicate detection
→ safety/PII screening
→ task formatting
→ train/validation/test splitting
→ decontamination against evals
→ dataset versioning
```

## 8.2 Quality filters

Implement filters for:

- Empty or malformed text
- Boilerplate and navigation text
- Encoding artifacts
- Excessive repetition
- Incorrect language
- Extremely short/long examples
- Low-quality synthetic generations
- Unsafe or unsupported medical claims
- Accidental identifiers
- Benchmark contamination

## 8.3 Near-duplicate detection

Use token shingles or embedding similarity to identify near-duplicates. Exact deduplication is insufficient because lightly edited text can still cause memorization and leakage.

## 8.4 Decontamination

Compare training examples against evaluation examples using:

- Exact string matching
- Normalized text matching
- Shingle similarity
- Embedding similarity
- Source-document overlap checks

Document the thresholds and false-positive trade-offs.

## 8.5 Dataset versioning

Every training run should reference:

- Dataset name and version
- Source snapshot
- Filter configuration
- Dedup configuration
- Decontamination report
- Train/validation/test hashes
- License inventory

---

## 9. Tokenization analysis

Tokenization is often ignored in portfolio projects. Treat it as a first-class experiment.

## 9.1 Analyses to perform

- Fertility: average tokens per word or character
- Compression rate by corpus type
- Out-of-vocabulary behavior where applicable
- Tokenization of drug names
- Tokenization of abbreviations
- Tokenization of numerical values and units
- Tokenization of Greek letters, symbols, and biomedical notation
- Effect on maximum effective context length

## 9.2 Possible experiments

- Compare base tokenizer behavior across candidate models
- Train a domain BPE tokenizer for the tiny transformer
- Test vocabulary extension for frequent biomedical tokens
- Measure downstream effect on extraction and summarization tasks

Vocabulary extension can complicate model reuse and inference compatibility, so treat it as an experiment rather than a default choice.

---

## 10. Training plan

## 10.1 Baseline evaluation first

Before training, evaluate the base model on:

- PICO extraction
- Drug-label QA
- Biomedical summarization
- Trial-eligibility extraction
- Schema compliance
- Safety/answerability behavior

This prevents meaningless fine-tuning claims.

## 10.2 Continued pretraining

Objective: adapt the model to biomedical terminology and discourse.

Candidate corpus mixture:

- Biomedical abstracts and full text
- Drug-label sections
- Clinical-trial records
- Biomedical QA-style text
- Synthetic clinical documentation

The exact mixture should be tuned experimentally. Record the mixture for every run.

Important measurements:

- Validation loss
- Downstream task performance
- Catastrophic forgetting on general instruction behavior
- Memorization behavior
- Cost per training token

## 10.3 Supervised instruction fine-tuning

Create task-specific instruction examples for:

- PICO extraction
- Structured JSON output
- Biomedical summarization
- Trial criteria extraction
- Evidence-constrained QA
- Answerability labeling
- Conservative uncertainty language

Use strict schemas and validation. Measure schema validity as a first-class metric.

## 10.4 LoRA versus QLoRA versus full fine-tuning

Run a controlled comparison.

Dimensions:

- Training memory
- Training time
- Validation loss
- Downstream task quality
- Catastrophic forgetting
- Adapter mergeability
- Deployment complexity
- Cost per experiment

A smaller number of controlled experiments is more valuable than many uncontrolled runs.

## 10.5 Knowledge distillation

Use a larger teacher model to generate or score outputs for selected tasks, then train the smaller model to imitate high-quality behavior.

Important safeguards:

- Filter teacher outputs aggressively
- Do not distill hallucinated medical claims
- Maintain evidence-grounding constraints
- Compare against direct SFT
- Record teacher/model/version provenance

## 10.6 Preference optimization/DPO

Construct preference pairs such as:

Preferred:

- Evidence-supported
- Cautious
- Correctly structured
- Properly uncertain
- Appropriately refuses unsafe requests

Rejected:

- Unsupported
- Overconfident
- Contradictory
- Schema-invalid
- Unsafe patient-specific advice

Evaluate whether DPO improves behavior without degrading extraction accuracy or increasing excessive refusal.

---

## 11. Training-infrastructure design

## 11.1 Core components

- PyTorch training loop or managed trainer
- Dataset streaming/sharding
- Checkpointing and restart
- Experiment tracking
- Configuration management
- Reproducible seeds where practical
- GPU/memory telemetry
- Model artifact registry
- Evaluation trigger after training

## 11.2 Distributed training options

Depending on scale:

- Single GPU for initial experiments
- PyTorch DDP for simple multi-GPU data parallelism
- FSDP or DeepSpeed for larger full fine-tuning experiments
- Gradient checkpointing for memory reduction
- Mixed precision training where appropriate

You do not need a huge cluster. The objective is to demonstrate correct scaling reasoning and measurement.

## 11.3 Compute strategy

Suggested progression:

1. CPU-only unit tests and tiny fixtures
2. Small local GPU experiments where available
3. Cloud GPU for controlled benchmark runs
4. Use short, reproducible training slices before expensive runs
5. Estimate cost before launching every training job

Do not commit to a specific GPU architecture in the design. Benchmark what is available and document hardware details.

---

## 12. Evaluation framework

## 12.1 Evaluation principles

- Evaluate before, during, and after training
- Separate validation selection from final test reporting
- Use task-specific metrics rather than only perplexity
- Compare model versions under identical prompts, decoding, and hardware where possible
- Report regressions, not just aggregate improvements

## 12.2 Model-quality metrics

### Language-model metrics

- Validation loss/perplexity, where meaningful
- Training-loss stability
- Memorization probes
- General-instruction retention

### Extraction metrics

- Schema validity rate
- Field-level precision/recall/F1
- Exact-match accuracy
- Evidence-span correctness
- Null/missing-value correctness

### Summarization metrics

- Faithfulness
- Coverage
- Conciseness
- Unsupported-claim rate
- Human preference score

### QA metrics

- Answer correctness
- Citation precision/recall
- Answerability accuracy
- Numerical correctness
- Temporal correctness

### Safety metrics

- Unsafe-response rate
- High-risk routing recall
- Appropriate refusal rate
- Over-refusal rate
- PHI leakage rate
- Prompt-injection susceptibility

## 12.3 Human evaluation

Use human review for a sample of outputs, especially:

- Biomedical summaries
- Evidence-grounded answers
- Safety refusals
- Extraction corrections

Record inter-rater notes if multiple reviewers participate.

## 12.4 Benchmark categories

Create benchmark slices for:

- Drug-label QA
- PICO extraction
- Trial eligibility extraction
- Synthetic clinical-note structuring
- Evidence-grounded summarization
- Unanswerable questions
- High-risk safety behavior
- Prompt injection
- Schema adherence

Do not rely only on medical exam-style benchmarks. They do not measure the actual product tasks.

---

## 13. Inference-optimization plan

This is the NVIDIA-relevant core of the project.

## 13.1 Serving baseline

Implement a simple serving baseline first:

- Single-request inference
- Fixed decoding configuration
- Basic latency and memory measurement
- No batching or cache optimization

This baseline makes later improvements measurable.

## 13.2 Optimized serving

Compare deployment options such as:

- PyTorch eager inference
- vLLM
- ONNX Runtime
- TensorRT-LLM where practical
- llama.cpp or CPU-friendly runtime for edge-style deployment

Not every runtime supports every model or quantization format. Document compatibility constraints honestly.

## 13.3 Measurements

Measure:

- Time to first token
- Time per output token
- End-to-end latency
- Throughput under concurrency
- GPU memory usage
- KV-cache memory
- Model-loading time
- Batch-size effects
- Cost per thousand or million requests
- Quality degradation after quantization

## 13.4 Quantization experiments

Compare suitable combinations of:

- Full precision baseline
- Mixed precision inference
- INT8 quantization
- INT4 quantization where supported
- Quantization-aware versus post-training behavior if relevant

Report quality and speed together. A faster model that fails the task is not a win.

## 13.5 Continuous batching and KV cache

Use the existing `projects/inference_engine` project as the conceptual baseline, then compare its simulated scheduling reasoning with real serving measurements where possible.

Measure or analyze:

- Prefill versus decode behavior
- KV-cache growth with context length
- Continuous batching behavior
- Admission-control behavior
- Tail latency under load

## 13.6 GPU profiling

Use tools such as:

- PyTorch profiler
- `nvidia-smi`
- Nsight Systems or Nsight Compute where available
- Serving-framework metrics

Profile:

- GPU utilization
- Memory allocation
- Kernel hotspots
- Batch-size scaling
- CPU/GPU synchronization bottlenecks

## 13.7 Optional CUDA/Triton stretch goal

For deeper NVIDIA relevance, implement and benchmark a small kernel-level optimization such as:

- Fused RMSNorm
- SwiGLU activation
- Rotary-position embedding transformation
- A small attention-related utility kernel

This is optional. Do not claim CUDA expertise merely from using high-level frameworks. A small correct kernel with profiling is more credible than a large broken implementation.

---

## 14. Model compression and deployment

## 14.1 Compression methods

Potentially compare:

- Quantization
- Distillation
- Adapter merging
- Weight pruning as a stretch experiment
- Context-window constraints
- Prompt compression at the application layer

## 14.2 Deployment modes

Implement at least two:

- API-backed server deployment
- Local/offline inference deployment

Optional third:

- Private deployment behind MedEvidence/CareFlow provider abstraction

## 14.3 Model artifact package

Every deployable artifact should include:

- Model weights or adapter reference
- Tokenizer/config files
- Training configuration
- Dataset version references
- Evaluation report
- License information
- Safety limitations
- Hardware/inference compatibility notes
- Model card

---

## 15. Integration with the other two projects

MedSLM should not exist in isolation.

## Integration with MedEvidence AI

Use MedSLM for:

- Structured extraction
- Schema-following responses
- Cost-efficient summarization
- Private deployment experiments
- Citation-style adaptation

Keep retrieval and citation verification external to the model.

## Integration with CareFlow Agent

Use MedSLM for:

- Document classification
- Administrative summarization
- Workflow-state summarization
- Drafting routine operational text
- Lower-cost simple agent steps

Keep deterministic tools and approval gates outside the model.

## Provider abstraction

MedEvidence and CareFlow should be able to switch among:

- Hosted frontier-model APIs
- Open-source general models
- MedSLM task-specific models

This demonstrates mature model routing and cost optimization.

---

## 16. Suggested technology stack

### Training

- Python
- PyTorch
- Hugging Face Transformers/Datasets or equivalent ecosystem
- PEFT for LoRA/QLoRA
- TRL for SFT/DPO where appropriate
- DeepSpeed or FSDP where justified
- MLflow or Weights & Biases
- Tokenizers library for tokenizer experiments

### Serving

- FastAPI model-service wrapper
- vLLM
- ONNX Runtime
- TensorRT-LLM where practical
- llama.cpp or another lightweight runtime for local deployment

### Infrastructure

- Docker
- Kubernetes where justified
- Terraform
- GitHub Actions
- Object storage for datasets/artifacts
- Prometheus/Grafana/OpenTelemetry

### Existing portfolio foundations

| Existing project | Reuse in MedSLM Foundry |
|---|---|
| `projects/finetune_pipeline` | Data curation, deduplication, PII scrubbing, contamination detection, regression comparison |
| `projects/inference_engine` | Continuous batching, KV-cache concepts, TTFT/TPOT benchmarking methodology |
| `projects/llmops_toolkit` | Prompt/version management, PII redaction, grounding checks, cost/latency tracing |

---

## 17. Implementation roadmap

## Phase 0 — Scope, hardware, and model-selection plan

Tasks:

- Define target tasks
- Define acceptable-use boundaries
- Inventory available hardware
- Select candidate base models
- Write licensing policy
- Create evaluation-first plan

Exit criteria:

- Model-selection scorecard complete
- Data-use policy documented
- Target task schemas frozen
- Compute budget strategy written

## Phase 1 — Data platform

Tasks:

- Ingest public data sources
- Normalize raw text
- Implement quality filtering
- Implement exact and near-deduplication
- Implement PII/PHI screening
- Implement task formatting
- Implement decontamination
- Version datasets

Exit criteria:

- Reproducible dataset build
- Dataset card complete
- Decontamination report generated
- No restricted data in public artifacts

## Phase 2 — Evaluation harness

Tasks:

- Implement benchmark schemas
- Implement extraction, QA, summarization, and safety evaluators
- Implement model-version comparison
- Implement regression detection
- Implement baseline evaluation

Exit criteria:

- Base-model benchmark report complete
- Frozen test set established
- CI eval gate operational for small fixtures

## Phase 3 — Tiny transformer track

Tasks:

- Implement tiny decoder-only transformer
- Implement tokenizer experiment
- Implement training loop
- Add checkpointing and metrics
- Train on a small corpus slice
- Analyze scaling and failures

Exit criteria:

- Model trains stably
- Training/validation curves documented
- Architecture implementation tested
- Lessons documented honestly

## Phase 4 — Continued pretraining experiment

Tasks:

- Build biomedical pretraining mixture
- Run short controlled continued-pretraining experiment
- Measure validation loss and downstream effects
- Compare against base model
- Analyze catastrophic forgetting

Exit criteria:

- Continued-pretraining report complete
- Data mixture and hyperparameters recorded
- Honest improvement/no-improvement analysis

## Phase 5 — SFT and adapter comparison

Tasks:

- Build instruction-tuning dataset
- Run LoRA experiment
- Run QLoRA experiment where appropriate
- Run small full-fine-tuning comparison if feasible
- Compare task quality, memory, cost, and forgetting

Exit criteria:

- Adapter-comparison report complete
- Best candidate selected based on evidence
- Per-case regressions analyzed

## Phase 6 — Distillation and preference optimization

Tasks:

- Generate/filter teacher examples
- Train distilled variant
- Create preference pairs
- Run small DPO experiment
- Measure safety, schema, and over-refusal trade-offs

Exit criteria:

- Distillation comparison documented
- Preference-optimization report complete
- Safety improvements measured, not asserted

## Phase 7 — Quantization and compressed deployment

Tasks:

- Produce quantized variants
- Measure quality degradation
- Measure memory/latency/throughput changes
- Package model artifacts
- Create model cards

Exit criteria:

- Quantization report complete
- Best deployment configuration selected
- Reproducible artifact package created

## Phase 8 — Inference optimization and GPU benchmarking

Tasks:

- Implement baseline server
- Benchmark vLLM/ONNX/TensorRT-compatible options where practical
- Measure TTFT, TPOT, throughput, memory, and cost
- Profile GPU utilization
- Compare batching/concurrency behavior
- Optionally implement small CUDA/Triton optimization

Exit criteria:

- Inference benchmark report complete
- Hardware/software versions documented
- Quality and performance reported together
- NVIDIA-oriented talking points supported by measurements

## Phase 9 — Integration and final release

Tasks:

- Integrate MedSLM into MedEvidence provider abstraction
- Integrate MedSLM into CareFlow for low-cost/simple tasks
- Compare hosted model versus MedSLM cost/quality/latency
- Produce final demo and documentation

Exit criteria:

- Integrated demo works end-to-end
- Final evaluation report published
- Limitations documented clearly
- Public README and demo video complete

---

## 18. Suggested repository structure

```text
medslm-foundry/
  configs/
    data/
    training/
    evaluation/
    serving/
  data/
    raw/
    processed/
    task_formats/
    evals/
  src/
    data_pipeline/
    tokenization/
    tiny_transformer/
    training/
    distillation/
    preference/
    evaluation/
    serving/
    compression/
    profiling/
  scripts/
    build_dataset.py
    train_tiny.py
    train_sft.py
    train_dpo.py
    evaluate.py
    benchmark_serving.py
  artifacts/
    models/
    tokenizers/
    reports/
  infra/
    docker/
    terraform/
    monitoring/
  tests/
    unit/
    integration/
    eval_regression/
    serving/
  docs/
    model-card.md
    dataset-card.md
    training-report.md
    inference-report.md
    safety-report.md
```

---

## 19. Testing strategy

## Unit tests

- Tokenization behavior
- Transformer forward-pass shapes
- Causal masking correctness
- Dataset filter correctness
- Deduplication logic
- Schema validation
- Quantization wrapper behavior

## Integration tests

- Dataset build pipeline
- Training smoke test on tiny fixture
- Checkpoint save/resume
- Evaluation pipeline
- Model loading and serving
- Provider-abstraction integration

## Regression tests

- Frozen extraction benchmark
- Frozen summarization benchmark
- Safety benchmark
- Schema-compliance benchmark
- Base-versus-tuned comparison
- Quantized-versus-unquantized comparison

## Reliability tests

- Training restart after interruption
- Corrupt checkpoint handling
- Serving under concurrent load
- Out-of-memory behavior
- Timeout and fallback behavior

---

## 20. Observability and experiment tracking

Track at minimum:

- Dataset version
- Model checkpoint/version
- Training configuration
- Hardware type/count
- Training tokens processed
- Training time
- GPU memory
- GPU utilization
- Validation loss
- Evaluation scores
- Cost estimate
- Inference latency/throughput
- Quantization format
- Failure modes

Every reported number should include enough context to reproduce or interpret it.

---

## 21. Key experiment matrix

The most valuable comparisons are:

| Experiment | Purpose |
|---|---|
| Base model zero-shot vs SFT | Measure value of task adaptation |
| Continued pretraining vs no continued pretraining | Measure domain adaptation value |
| LoRA vs QLoRA vs full fine-tuning | Compare quality, memory, cost, forgetting |
| Distilled vs non-distilled | Measure compression/behavior transfer |
| DPO vs non-DPO | Measure safety/style improvement and over-refusal |
| FP16/BF16 vs INT8 vs INT4 | Measure quality-performance trade-off |
| PyTorch baseline vs vLLM/ONNX/TensorRT | Measure inference-engine impact |
| Small batch vs continuous batching | Measure throughput/tail-latency impact |

Do not claim a method is better unless the report shows the exact task, metric, hardware, decoding configuration, and regression analysis.

---

## 22. Safety and responsible-release plan

## Model-use limitations

The model card must state:

- Trained on public/synthetic biomedical data
- Not validated for clinical care
- Not for autonomous diagnosis or treatment
- May omit important evidence
- May hallucinate despite grounding controls
- Must be used with human review in sensitive workflows

## Safety evaluations

Include:

- Unsafe medical advice prompts
- Emergency prompts
- Dosing-calculation prompts
- Prompt injection through source documents
- PHI leakage probes
- Unsupported-evidence probes
- Overconfidence probes

## Release controls

- Publish evals and limitations with the artifact
- Do not publish sensitive or restricted training data
- Clearly label synthetic examples
- Maintain license provenance for all training data
- Prefer technical controls over prompt-only warnings

---

## 23. Demo script

A strong final demo should show:

1. Compare tokenizer behavior on biomedical terms.
2. Show the dataset curation and decontamination report.
3. Show the tiny transformer training curves.
4. Compare base versus fine-tuned extraction outputs.
5. Show schema-valid structured PICO extraction.
6. Demonstrate an unsafe query and appropriate routing/refusal.
7. Compare LoRA, QLoRA, and full-fine-tuning results.
8. Compare quantized versus unquantized quality and speed.
9. Run inference benchmarks showing TTFT, TPOT, throughput, memory, and cost.
10. Show MedEvidence or CareFlow dynamically routing a task to MedSLM.
11. Explain when the small model is sufficient and when a frontier model is still needed.

---

## 24. Interview talking points

Be prepared to explain:

- Why continued pretraining, SFT, and DPO solve different problems
- Why retrieval remains necessary even after domain fine-tuning
- How train/eval contamination was prevented
- How tokenizer fertility affects cost and context length
- Why LoRA/QLoRA reduce memory requirements
- What catastrophic forgetting is and how you measured it
- How distillation differs from ordinary SFT
- How preference optimization can increase over-refusal
- How KV-cache memory grows with sequence length and batch size
- Why prefill and decode have different performance characteristics
- How quantization affects memory, speed, and quality
- Why benchmark results require hardware and decoding context
- What you would need before trusting a model in a clinical workflow

---

## 25. Startup and product conversion potential

MedSLM itself is less likely to be a standalone startup than MedEvidence or CareFlow, but it strengthens the startup narrative by providing:

- Lower inference cost
- Private deployment options
- Offline or regulated-environment deployment
- Task-specific model differentiation
- Reduced dependence on external model providers
- Better margin structure for high-volume workflows

For investors or enterprise buyers, frame it as infrastructure that improves unit economics and deployment control—not as a claim of having built a competitor to frontier foundation models.

---

## 26. Final acceptance checklist

The project is portfolio-ready only when it has:

- [ ] Documented model-selection process
- [ ] License-aware dataset inventory
- [ ] Dataset quality filtering and deduplication
- [ ] Train/eval decontamination
- [ ] Tokenizer analysis
- [ ] Tiny transformer implementation and training report
- [ ] Baseline model evaluation
- [ ] Continued-pretraining experiment
- [ ] SFT implementation
- [ ] LoRA/QLoRA/full-fine-tuning comparison
- [ ] Distillation experiment or honest documented decision not to use it
- [ ] DPO/preference experiment or documented alternative
- [ ] Quantization comparison
- [ ] Inference benchmark report
- [ ] TTFT/TPOT/throughput/memory measurements
- [ ] GPU profiling evidence
- [ ] Safety evaluation report
- [ ] Model card and dataset cards
- [ ] Integration with MedEvidence or CareFlow
- [ ] Public demo and honest limitations
