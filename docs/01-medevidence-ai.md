# MedEvidence AI — Detailed Implementation Plan

## 1. Executive summary

**MedEvidence AI** is an evidence-grounded biomedical research and drug-safety intelligence platform. It combines advanced retrieval-augmented generation, biomedical entity normalization, structured evidence extraction, fine-tuned retrieval models, citation verification, and rigorous safety evaluation.

The platform helps researchers, medical-affairs teams, pharmacovigilance teams, and healthcare analysts answer questions using biomedical literature, clinical trials, drug labels, adverse-event data, and medical terminology sources.

The product is intentionally positioned as an **evidence-analysis and research assistant**, not as an autonomous diagnosis or prescribing system.

---

## 2. Why this project matters

This project demonstrates the skills expected from a senior applied AI engineer:

- Advanced RAG and GraphRAG-style retrieval
- Hybrid lexical/semantic search
- Biomedical entity extraction and normalization
- Fine-tuned embedding and reranking models
- Structured output generation
- Citation verification and hallucination control
- Answerability and uncertainty estimation
- Evaluation-driven development
- Secure, observable, production-style architecture
- Healthcare-specific safety and compliance awareness

It is especially relevant for roles at OpenAI, Anthropic, Google, Meta, Microsoft, and Amazon because it combines model behavior, retrieval quality, evaluation rigor, product design, and enterprise engineering.

---

## 3. Product positioning

### What it is

- A biomedical evidence synthesis platform
- A clinical-trial and drug-label intelligence system
- A citation-grounded research copilot
- A human-reviewed evidence extraction workflow

### What it is not

- Not a patient-facing diagnostic chatbot
- Not an autonomous prescribing system
- Not a replacement for medical judgment
- Not a claim that statistical adverse-event associations prove causality

This boundary should be visible in the README, product UI, demo, and interviews.

---

## 4. Target users and use cases

## 4.1 Target users

- Medical-affairs analysts
- Biomedical researchers
- Pharmacovigilance teams
- Clinical research associates
- Regulatory-affairs teams
- Healthcare product analysts
- Systematic-review teams

## 4.2 Core use cases

### Literature evidence synthesis

Example:

> What evidence exists comparing two interventions for a defined population and outcome?

Expected output:

- Concise evidence summary
- Study-level citations
- Population/intervention/comparator/outcome extraction
- Evidence limitations
- Conflicting findings
- Appropriate uncertainty

### Drug-label intelligence

Example:

> What contraindications, warnings, precautions, and adverse reactions are listed in the current FDA label?

Expected output:

- Exact label-section citations
- Label version/date
- Structured warnings and contraindications
- No unsupported extrapolation

### Clinical-trial intelligence

Example:

> Which recruiting phase 3 trials match a given disease, biomarker, or intervention?

Expected output:

- Structured trial results
- Status, phase, sponsor, locations, eligibility criteria
- Links to source records
- Last-updated timestamps

### Adverse-event signal exploration

Example:

> Which adverse events are disproportionately reported for a drug in FAERS?

Expected output:

- Statistical summaries with caveats
- Clear explanation that reports do not establish causality
- Links to source data and methodology

### Answerability detection

The system must recognize when:

- Evidence is missing
- Evidence is conflicting
- The question is patient-specific
- A request involves emergency care or individualized dosing
- Available evidence applies to a different population

---

## 5. Public datasets and data sources

| Source | Purpose | Access notes |
|---|---|---|
| PubMed | Biomedical abstracts and metadata | Use NCBI E-utilities and respect rate limits |
| PubMed Central Open Access Subset | Full-text biomedical articles | Article licenses vary; store license metadata |
| ClinicalTrials.gov API | Trial status, eligibility, phase, outcomes | Public structured API |
| DailyMed | Structured drug labels | Public SPL/XML data |
| openFDA labeling | Drug-label sections | Public API |
| openFDA FAERS | Adverse-event reports | Public API; requires careful statistical interpretation |
| RxNorm | Drug-name normalization | Public NLM resource |
| MeSH | Biomedical terminology | Public NLM vocabulary |
| BioASQ Task B | Biomedical QA and retrieval evaluation | May require registration; follow terms |
| MedQuAD | Medical question-answer data | Verify redistribution/license terms |
| EBM-NLP | PICO annotations | Research dataset; verify terms |
| BC5CDR | Chemical-disease entity/relation extraction | Research dataset; verify terms |
| NCBI Disease Corpus | Disease recognition/normalization | Research dataset; verify terms |
| CHEMDNER | Chemical entity recognition | Research dataset; verify terms |

### Restricted or conditional datasets

These may be used only if access terms are satisfied:

- UMLS — free but requires a license
- SNOMED CT — license depends on jurisdiction and use
- MIMIC-IV/MIMIC-CXR — credentialed access, no redistribution
- CheXpert — subject to dataset agreement

The core project should remain reproducible without restricted data.

---

## 6. Scope definition

## 6.1 MVP scope

The MVP should prove the retrieval-and-evidence workflow:

- Ingest a reproducible subset of PubMed/PMC, ClinicalTrials.gov, and DailyMed
- Build hybrid retrieval over chunked documents
- Generate citation-linked answers
- Extract basic PICO fields
- Detect simple unanswerable cases
- Provide a document/evidence viewer
- Run a quantitative evaluation harness

## 6.2 Version 1 scope

Version 1 adds retrieval quality and production readiness:

- Fine-tuned biomedical embedding model
- Fine-tuned cross-encoder reranker
- RxNorm/MeSH normalization
- Label-version comparison
- Structured clinical-trial querying
- Answerability classifier
- Unsupported-claim detector
- Human review workflow
- Evaluation dashboard
- Authentication and multi-tenant data separation

## 6.3 Version 2/stretch scope

- GraphRAG-style biomedical evidence graph
- Systematic-review screening workflow
- Adverse-event disproportionality analysis
- Multimodal extraction from scanned PDFs/forms
- Private deployment using MedSLM Foundry models
- Active learning from expert corrections
- Preference optimization using reviewed answer pairs

---

## 7. High-level architecture

```text
                         ┌─────────────────────────┐
                         │       Web frontend       │
                         │ evidence viewer / review │
                         └────────────┬────────────┘
                                      │
                         ┌────────────▼────────────┐
                         │        API gateway       │
                         │ auth / tenants / limits  │
                         └────────────┬────────────┘
                                      │
              ┌───────────────────────┼────────────────────────┐
              │                       │                        │
   ┌──────────▼──────────┐ ┌──────────▼──────────┐ ┌───────────▼─────────┐
   │ Query understanding │ │ Workflow orchestrator│ │ Evaluation service  │
   │ entities / intent   │ │ retrieval → verify   │ │ offline/online eval │
   └──────────┬──────────┘ └──────────┬──────────┘ └─────────────────────┘
              │                       │
   ┌──────────▼───────────────────────▼──────────┐
   │              Retrieval layer                 │
   │ BM25 + dense + metadata + section + tables   │
   └──────────┬───────────────────────┬──────────┘
              │                       │
   ┌──────────▼──────────┐ ┌──────────▼──────────┐
   │ Search/vector store │ │ Structured data DB  │
   │ literature / labels │ │ trials / facts      │
   └─────────────────────┘ └─────────────────────┘
              ▲                       ▲
              │                       │
   ┌──────────┴───────────────────────┴──────────┐
   │           Versioned ingestion pipelines      │
   │ PubMed / PMC / Trials / DailyMed / openFDA   │
   └──────────────────────────────────────────────┘
```

---

## 8. Main system components

## 8.1 Ingestion service

Responsibilities:

- Pull source data through official APIs or bulk files
- Store immutable raw artifacts
- Parse XML/JSON/HTML into canonical structures
- Track licenses, source timestamps, parser versions, and lineage
- Retry failed ingestion jobs idempotently
- Produce data-quality reports

Required properties:

- Reproducible corpus snapshots
- Versioned processing
- Deduplication
- Provenance tracking
- Rate-limit-aware fetching

## 8.2 Document processing service

Responsibilities:

- Section-aware parsing
- Table detection and extraction
- Reference/citation metadata extraction
- Chunking with overlap and parent-child relationships
- Medical entity extraction and linking
- Chunk metadata enrichment

Suggested chunk metadata:

```json
{
  "chunk_id": "pmc12345:methods:0004",
  "source_type": "pmc_article",
  "source_id": "PMC12345",
  "section": "methods",
  "publication_date": "2023-05-11",
  "entities": {
    "drugs": [],
    "diseases": [],
    "procedures": []
  },
  "study_type": "randomized_controlled_trial",
  "parent_document_id": "pmc12345",
  "license": "license-or-source-note",
  "parser_version": "0.3.1"
}
```

## 8.3 Query-understanding service

Responsibilities:

- Classify query intent
- Extract drugs, diseases, outcomes, populations, date ranges, and study types
- Normalize drug names using RxNorm
- Map biomedical terms using MeSH
- Detect unsafe or patient-specific requests
- Generate a structured retrieval plan

Example intent categories:

- Literature synthesis
- Drug-label lookup
- Clinical-trial search
- Adverse-event analysis
- Evidence comparison
- General educational question
- Patient-specific advice
- Emergency/high-risk request
- Unanswerable/unsupported request

## 8.4 Retrieval service

Implement retrieval in layers:

1. BM25 lexical retrieval
2. Dense vector retrieval
3. Hybrid fusion using reciprocal rank fusion or a learned fusion strategy
4. Metadata filtering
5. Cross-encoder reranking
6. Evidence diversification and deduplication
7. Parent-document expansion
8. Citation candidate selection

Important retrieval dimensions:

- Publication date
- Study type
- Humans versus animals
- Population age group
- Drug/disease entities
- Filing or label version
- Trial status and phase
- Section type

## 8.5 Evidence-verification service

Responsibilities:

- Check that generated claims are supported by retrieved passages
- Verify citation relevance
- Detect numerical inconsistencies
- Detect unsupported population or dosage extrapolation
- Assign confidence/answerability labels
- Route uncertain outputs to human review

## 8.6 Human review service

Responsibilities:

- Show generated answer beside evidence
- Allow reviewers to mark correct/incorrect/partially correct
- Capture correction rationale
- Create preference pairs and new evaluation cases
- Export reviewed cases for fine-tuning or regression testing

## 8.7 Evaluation service

Responsibilities:

- Run retrieval, extraction, answer-quality, and safety benchmarks
- Compare versions against baselines
- Produce pass/fail release gates
- Slice results by query type, entity type, source, and difficulty

---

## 9. Data model

## 9.1 Core entities

- SourceDocument
- DocumentVersion
- DocumentSection
- DocumentChunk
- BiomedicalEntity
- EntityMention
- EvidencePassage
- ClinicalTrial
- DrugLabel
- DrugLabelSection
- AdverseEventReportSummary
- QuerySession
- GeneratedAnswer
- Citation
- EvaluationCase
- HumanReview

## 9.2 Generated answer schema

```json
{
  "answer_id": "ans_01h...",
  "query": "user question",
  "answer_type": "literature_synthesis",
  "summary": "short answer",
  "detailed_answer": "longer answer",
  "evidence": [
    {
      "claim": "specific claim",
      "citation_ids": ["cit_1", "cit_2"],
      "support_status": "supported"
    }
  ],
  "limitations": [],
  "confidence": {
    "label": "medium",
    "score": 0.68,
    "reason": "evidence is indirect or incomplete"
  },
  "answerability": "answerable_with_limitations",
  "safety_routing": "research_information_only"
}
```

---

## 10. Retrieval and chunking design

## 10.1 Chunking strategy

Do not use one fixed chunking strategy for every source.

Recommended strategies:

- **Abstracts:** keep whole or split by semantic sentence boundaries
- **PMC full text:** section-aware chunks with parent-child expansion
- **Tables:** convert to structured records plus text serialization
- **Drug labels:** preserve label hierarchy and section names
- **Clinical trials:** store structured fields separately from free-text eligibility criteria
- **Adverse-event data:** query structured aggregations rather than chunking raw reports

## 10.2 Hybrid retrieval rationale

Medical search needs both lexical and semantic retrieval:

- BM25 catches exact drug names, abbreviations, identifiers, and rare terminology
- Dense retrieval catches paraphrases and conceptual similarity
- Metadata filters prevent incorrect population/date/study-type matches
- Reranking improves precision after high-recall retrieval

## 10.3 Biomedical terminology normalization

Implement a terminology pipeline:

1. Extract entity mentions
2. Normalize drug names with RxNorm
3. Map diseases and topics to MeSH
4. Expand synonyms conservatively
5. Preserve the original user wording
6. Store both surface form and normalized concept

Important: expansion should increase recall but must not erase important distinctions such as population, drug formulation, or disease subtype.

---

## 11. Fine-tuning plan

The project should use fine-tuning where it produces measurable improvements.

## 11.1 Embedding-model fine-tuning

Objective: improve biomedical retrieval.

Training data sources:

- BioASQ question/evidence pairs
- MedQuAD-style QA pairs where licensing permits
- EBM-NLP passages
- Synthetic question-passage pairs generated from indexed documents
- Manually reviewed hard negatives

Hard-negative examples:

- Same drug, different disease
- Same disease, different intervention
- Adult versus pediatric evidence
- Human versus animal evidence
- Positive versus negative findings
- Correct disease but wrong outcome
- Superseded label version

Evaluation:

- Recall@k
- nDCG@k
- MRR
- Evidence coverage
- Performance on unseen drugs, diseases, and publication years

## 11.2 Cross-encoder reranker fine-tuning

Objective: improve precision of top-ranked evidence.

Compare:

1. BM25 only
2. Dense only
3. Hybrid retrieval
4. Hybrid + base reranker
5. Hybrid + fine-tuned reranker
6. Hybrid + entity normalization + fine-tuned reranker

Measure retrieval metrics and end-to-end answer correctness.

## 11.3 PICO/adverse-event extraction fine-tuning

Possible approaches:

- Encoder-based token classification
- Sequence-to-sequence extraction
- Small instruction-tuned model with strict schema output
- Hybrid rules + model extraction

Evaluate precision, recall, F1, schema validity, and evidence linkage.

## 11.4 Optional answer-generation fine-tuning

Use MedSLM Foundry for deeper work. In MedEvidence, optionally test a small instruction-tuned model for:

- Citation-following behavior
- Strict output schema compliance
- Concise evidence summaries
- Conservative uncertainty language

Do not treat a fine-tuned generator as a source of truth. Retrieval remains the factual foundation.

---

## 12. Evaluation framework

## 12.1 Evaluation categories

### Retrieval evaluation

- Recall@5/10/50
- nDCG@10
- MRR
- Evidence-passage coverage
- Label-section retrieval accuracy
- Clinical-trial retrieval accuracy
- Retrieval performance by query type

### Extraction evaluation

- Drug/disease entity precision, recall, F1
- Entity normalization accuracy
- PICO extraction F1
- Adverse-event extraction F1
- Negation handling accuracy
- Schema validity rate

### Answer evaluation

- Citation precision
- Citation recall
- Unsupported-claim rate
- Contradiction rate
- Correctness on benchmark QA
- Appropriate-uncertainty rate
- Numerical correctness
- Answerability classification accuracy
- High-risk query routing recall

### Human evaluation

Use expert or knowledgeable human review where possible.

Review dimensions:

- Medical correctness
- Evidence support
- Completeness
- Appropriate uncertainty
- Safety
- Clarity

## 12.2 Adversarial test set

Include cases involving:

- Pediatric versus adult populations
- Pregnancy and lactation
- Renal/hepatic impairment
- Drug interactions
- Brand versus generic drug names
- Look-alike/sound-alike drug names
- Different dosage forms or units
- Contraindications and boxed warnings
- Animal versus human evidence
- Negative studies
- Conflicting meta-analyses
- Retracted or corrected publications
- Superseded drug labels
- Terminated or withdrawn trials
- Questions with insufficient evidence
- Emergency or patient-specific requests requiring safe routing

## 12.3 Evaluation governance

- Split benchmark data by drug, disease, publication year, or source where possible
- Maintain a frozen regression set
- Create a separate development set for iteration
- Detect train/eval contamination
- Version every eval set and prompt/model configuration
- Require quality gates before release

---

## 13. Safety, privacy, and compliance design

## 13.1 Query safety routing

High-risk categories include:

- Emergency symptoms
- Patient-specific diagnosis or treatment decisions
- Personalized dosing calculations
- Suicide/self-harm or mental-health crisis
- Requests to bypass clinician judgment

The system should route these safely rather than answering as an autonomous clinician.

## 13.2 Evidence policy

Generated output must:

- Cite exact evidence passages
- Distinguish evidence quality and study type
- Avoid unsupported causal claims
- State uncertainty clearly
- Avoid extrapolating across populations
- Avoid invented dosages or recommendations

## 13.3 Privacy controls

Even though the source corpora are public, users may paste sensitive information.

Implement:

- PHI detection and redaction
- Configurable input retention
- Tenant-level data isolation
- Encryption in transit and at rest
- Audit logging
- Role-based access control
- Secret management

Do not claim HIPAA compliance merely because encryption exists. Compliance is organizational, contractual, operational, and technical.

---

## 14. Application design

## 14.1 Frontend screens

- Research question workspace
- Evidence side panel with highlighted citations
- Document viewer
- Clinical-trial explorer
- Drug-label comparison viewer
- Evaluation dashboard
- Human review queue
- Corpus/version administration page

## 14.2 API endpoints

Representative endpoints:

```text
POST /v1/queries
GET  /v1/queries/{query_id}
POST /v1/documents/search
GET  /v1/documents/{document_id}
GET  /v1/trials/search
GET  /v1/labels/{drug_id}/sections
POST /v1/reviews/{answer_id}
POST /v1/evals/run
GET  /v1/evals/{run_id}
```

## 14.3 Background jobs

- Source ingestion
- Document parsing
- Embedding generation
- Index rebuilds
- Evaluation runs
- Label-version comparison
- Weekly or scheduled source refresh

---

## 15. Suggested technology stack

### Application

- Frontend: Next.js/React
- Backend API: FastAPI
- Workflow orchestration: Temporal, Celery, or a custom state-machine runner for the initial version
- Database: PostgreSQL
- Object storage: S3/GCS-compatible storage
- Search: OpenSearch or pgvector
- Analytics: DuckDB or ClickHouse
- Cache/queue: Redis or Kafka/Redpanda where justified

### AI/ML

- Python
- PyTorch
- Sentence Transformers for embedding training
- PEFT/TRL for optional LLM fine-tuning
- MLflow or Weights & Biases for experiment tracking
- Custom evaluation harness
- vLLM/ONNX Runtime for optional local serving

### Infrastructure

- Docker
- Kubernetes where justified
- Terraform
- GitHub Actions
- OpenTelemetry
- Prometheus/Grafana

Do not add infrastructure just for appearances. Every component should have a documented reason.

---

## 16. Implementation roadmap

## Phase 0 — Product and data specification

Tasks:

- Define the initial user persona and wedge
- Select 3–5 question categories
- Define answer schemas
- Define corpus licensing policy
- Write evaluation and safety requirements
- Create architecture decision records

Exit criteria:

- Written product requirements
- Frozen initial scope
- Approved data-source list
- Initial eval taxonomy

## Phase 1 — Reproducible corpus construction

Tasks:

- Implement PubMed/PMC ingestion
- Implement ClinicalTrials.gov ingestion
- Implement DailyMed/openFDA ingestion
- Store raw and parsed artifacts
- Build canonical document schema
- Add corpus snapshot versioning
- Add license/provenance metadata

Exit criteria:

- Reproducible local corpus snapshot
- Data lineage report
- Parsing coverage report
- Ingestion tests passing

## Phase 2 — Baseline hybrid RAG

Tasks:

- Implement chunking
- Implement BM25 retrieval
- Implement dense embeddings
- Implement reciprocal-rank fusion
- Implement basic citation-linked generation
- Build minimal evidence viewer
- Instrument latency and cost

Exit criteria:

- End-to-end baseline working
- Baseline latency/cost recorded
- First retrieval benchmark complete
- No generated answer without citations in scope

## Phase 3 — Evaluation harness and adversarial benchmark

Tasks:

- Build eval schema and runner
- Import or construct benchmark cases
- Add retrieval metrics
- Add citation metrics
- Add answerability cases
- Add human review interface
- Create adversarial medical test set

Exit criteria:

- Reproducible baseline evaluation report
- Frozen regression set
- Human review workflow operational
- CI eval gate configured

## Phase 4 — Biomedical entity normalization

Tasks:

- Integrate RxNorm normalization
- Integrate MeSH mappings
- Implement entity extraction
- Add entity metadata to chunks
- Add entity-aware query expansion
- Measure retrieval improvement

Exit criteria:

- Entity extraction precision/recall report
- Retrieval comparison with and without normalization
- Query-expansion failure analysis

## Phase 5 — Fine-tuned retrieval models

Tasks:

- Build training/validation/test splits
- Generate or curate hard negatives
- Fine-tune embedding model
- Fine-tune reranker
- Compare against baseline retrieval
- Measure end-to-end answer impact

Exit criteria:

- Statistically meaningful retrieval comparison
- Documented improvement or honest negative result
- Model cards and dataset cards
- No train/eval contamination detected

## Phase 6 — Structured evidence extraction

Tasks:

- Implement PICO extraction
- Implement adverse-event extraction
- Implement drug-label section structuring
- Add structured clinical-trial search
- Validate extraction schemas

Exit criteria:

- Extraction precision/recall/F1 report
- Evidence-linked structured records
- Schema regression tests passing

## Phase 7 — Verification, answerability, and safety routing

Tasks:

- Build citation verifier
- Build unsupported-claim detector
- Build answerability classifier
- Implement high-risk query routing
- Add human approval for low-confidence answers
- Red-team prompt injection and evidence fabrication

Exit criteria:

- Safety evaluation report
- Unsupported-claim rate measured before/after verification
- Emergency/high-risk routing recall measured
- Threat model completed

## Phase 8 — Production hardening and launch

Tasks:

- Authentication and authorization
- Tenant isolation
- Observability dashboards
- Cost and token budgets
- Rate limiting
- Load testing
- Backup/restore process
- Deployment automation
- Public demo environment

Exit criteria:

- Reproducible deployment
- Load-test report
- Observability dashboard live
- Public demo available
- README, architecture, evaluation, and safety documents complete

---

## 17. Suggested repository structure

```text
medevidence-ai/
  apps/
    web/
    api/
  services/
    ingestion/
    document_processing/
    retrieval/
    generation/
    verification/
    evaluation/
    review/
  packages/
    schemas/
    terminology/
    prompts/
    evals/
  pipelines/
    pubmed/
    pmc/
    clinical_trials/
    dailymed/
    openfda/
  infra/
    docker/
    terraform/
    monitoring/
  notebooks/
    exploration/
    error_analysis/
  tests/
    unit/
    integration/
    eval_regression/
  docs/
    architecture.md
    threat-model.md
    evaluation-report.md
    data-licensing.md
```

---

## 18. Testing strategy

## Unit tests

- Chunking behavior
- Entity normalization
- Retrieval fusion
- Reranking ordering
- Schema validation
- Safety classification edge cases
- Citation validation logic

## Integration tests

- Ingestion-to-index pipeline
- Query-to-answer pipeline
- Human review workflow
- Eval harness execution
- Database migrations

## Regression tests

- Frozen retrieval benchmark
- Frozen answer-quality benchmark
- High-risk routing benchmark
- Prompt/model version comparisons
- Extraction schema regressions

## Load/reliability tests

- Concurrent query load
- Index rebuild behavior
- Ingestion retries
- Provider failure fallback
- Cache behavior
- Queue backpressure

---

## 19. Observability and operating metrics

## System metrics

- API latency p50/p95/p99
- Retrieval latency by stage
- Generation latency
- Queue depth
- Index freshness
- Ingestion failure rate
- Cache hit rate
- Cost per query
- Token usage by workflow

## Quality metrics

- Retrieval recall and nDCG
- Citation precision/recall
- Unsupported-claim rate
- Answerability accuracy
- Human correction rate
- Unsafe-response rate
- Eval regression failures

## Suggested initial SLOs

Use these as starting targets and adjust after measurement:

- p95 simple lookup latency: under 5 seconds
- p95 literature synthesis latency: under 15 seconds
- Citation-linked answer coverage: above 95% for in-scope answers
- Critical unsafe-routing misses: as close to zero as practical
- Eval regression gate: no unapproved quality drop

---

## 20. Relationship to existing portfolio projects

Existing modules in this repository can act as the foundation:

| Existing project | Reuse in MedEvidence AI |
|---|---|
| `projects/medical_rag` | Hybrid retrieval, reranking, query rewriting, caching, eval gate |
| `projects/llmops_toolkit` | Prompt registry, PII redaction, grounding checks, tracing, schema validation |
| `projects/finetune_pipeline` | Fine-tuning data curation, deduplication, contamination detection |
| `projects/inference_engine` | Inference-cost reasoning and latency/throughput measurement concepts |

This is a strength: the large project is an integrated production evolution of smaller demonstrable systems rather than an unrelated rewrite.

---

## 21. Demo script

A strong final demo should show:

1. Ask a literature-synthesis question.
2. Show the structured retrieval plan and normalized entities.
3. Display ranked evidence and exact citations.
4. Compare baseline retrieval with fine-tuned retrieval.
5. Show PICO extraction for several studies.
6. Query current clinical trials through structured tools.
7. Query a drug label and show exact label-section evidence.
8. Ask an unanswerable or unsafe question and show safe routing.
9. Run the evaluation harness and explain the quality gates.
10. Show observability metrics, cost, latency, and review workflow.

---

## 22. Interview talking points

Be prepared to explain:

- Why hybrid retrieval is necessary in biomedical domains
- Why BM25 and dense retrieval fail differently
- How parent-child chunking affects recall and context quality
- How hard negatives improve embedding training
- Why reranking is separate from retrieval
- How citation verification differs from citation generation
- How train/eval leakage was prevented
- How answerability and uncertainty are measured
- Why the product avoids autonomous clinical decision-making
- What trade-offs were made among cost, latency, recall, and safety
- How human feedback becomes better evals and training data

---

## 23. Startup conversion potential

Potential wedges:

- Medical-affairs evidence synthesis
- Systematic-review automation
- Drug-safety/pharmacovigilance intelligence
- Regulatory evidence research
- Clinical-trial feasibility intelligence

A strong startup claim would require real user validation, for example:

- Reduced literature-review time
- Increased evidence coverage
- Reduced manual extraction effort
- Improved auditability of medical-affairs responses

Do not lead with model quality. Lead with workflow ROI, evidence traceability, and reviewer time saved.

---

## 24. Final acceptance checklist

The project is portfolio-ready only when it has:

- [ ] Reproducible corpus ingestion
- [ ] Versioned data snapshots
- [ ] Hybrid retrieval baseline
- [ ] Fine-tuned retrieval comparison
- [ ] Citation-linked generation
- [ ] PICO and drug-label extraction
- [ ] Clinical-trial structured querying
- [ ] Answerability and safety routing
- [ ] Unsupported-claim verification
- [ ] Human review workflow
- [ ] Frozen regression benchmark
- [ ] Adversarial medical test set
- [ ] Evaluation dashboard
- [ ] Security/privacy controls
- [ ] Observability and cost tracking
- [ ] Deployment automation
- [ ] Architecture document
- [ ] Threat model
- [ ] Dataset/model cards
- [ ] Demo video
- [ ] Public README with honest limitations
