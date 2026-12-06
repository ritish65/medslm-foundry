# CareFlow Agent — Detailed Implementation Plan

## 1. Executive summary

**CareFlow Agent** is an agentic AI platform for healthcare operations. It automates administrative and coordination workflows such as prior authorization, care coordination, discharge documentation, claim-denial analysis, referral follow-up, and medical-document processing.

The platform uses synthetic FHIR/EHR data, healthcare documents, policy documents, workflow tools, and human approval gates. It demonstrates senior-level agentic AI engineering: multi-agent orchestration, tool use, long-running workflow state, memory, human-in-the-loop control, auditability, guardrails, observability, and enterprise integration.

CareFlow is not an autonomous diagnostic or treatment system. It is an operations and documentation copilot with explicit human control.

---

## 2. Why this project matters

Many portfolio projects demonstrate a single agent calling a few tools. CareFlow should demonstrate how agents behave inside real enterprise workflows:

- Long-running processes that span hours or days
- Deterministic tools for facts and transactions
- Explicit state machines rather than unconstrained autonomy
- Approval gates for high-impact actions
- Complete audit trails
- Secure healthcare-data handling
- Human escalation when confidence or policy compliance is low
- Integration with external systems through FHIR-like APIs
- Evaluation of agent trajectories, not just final text

This is highly relevant to forward-deployed engineering, applied AI engineering, agentic AI engineering, AI platform engineering, and enterprise GenAI roles.

---

## 3. Product positioning

### What it is

- A healthcare operations automation platform
- A multi-agent workflow copilot
- A documentation and evidence assembly system
- A secure integration layer between language models and operational tools
- A human-supervised administrative automation system

### What it is not

- Not an autonomous clinician
- Not a diagnosis or prescribing product
- Not a system that silently submits irreversible healthcare or financial actions
- Not a replacement for payer, compliance, or clinical review

---

## 4. Target users and use cases

## 4.1 Target users

- Hospital operations teams
- Care coordinators
- Utilization-management teams
- Prior-authorization specialists
- Medical-office administrators
- Claims and denial-management teams
- Healthcare IT/forward-deployed engineering teams

## 4.2 Core use cases

### Prior-authorization preparation

Input:

- Patient coverage information
- Ordered service/procedure
- Synthetic clinical documentation
- Payer policy rules

Agent workflow:

1. Validate required data.
2. Retrieve relevant policy criteria.
3. Identify missing documentation.
4. Draft a prior-authorization packet.
5. Flag uncertainties and missing evidence.
6. Route to a human for approval.
7. Track submission status and follow-up deadlines.

### Care-coordination follow-up

Input:

- Synthetic discharge plan
- Referral information
- Patient contact preferences
- Appointment schedules

Agent workflow:

1. Extract required follow-up tasks.
2. Create structured tasks and deadlines.
3. Draft patient-neutral outreach or internal messages.
4. Detect missing information.
5. Escalate conflicting or high-risk instructions.
6. Record completion and audit events.

### Discharge-documentation assistance

Input:

- Synthetic encounter transcript or notes
- Medication list
- Vitals/labs where available
- Existing FHIR resources

Agent workflow:

1. Extract structured encounter facts using tools.
2. Draft sections of a discharge note.
3. Verify medication and allergy references.
4. Identify inconsistencies.
5. Route note to a clinician or designated reviewer.
6. Finalize only after explicit approval.

### Claim-denial analysis

Input:

- Synthetic claim
- Remittance/denial reason
- Payer policy or contract language
- Supporting documentation

Agent workflow:

1. Parse denial reason codes.
2. Retrieve relevant policies.
3. Identify missing documentation or coding inconsistencies.
4. Draft an appeal or correction checklist.
5. Estimate confidence and route complex cases to humans.
6. Track appeal status.

### Document intelligence

Input:

- Faxes, scanned forms, PDFs, referral letters, insurance documents

Agent workflow:

1. Classify document type.
2. Extract structured data.
3. Link to patient/encounter/claim records where appropriate.
4. Flag low-confidence extraction.
5. Route exception queues to staff.

---

## 5. Data sources and test data

The project should be fully reproducible without real patient data.

| Data source | Use | Notes |
|---|---|---|
| Synthea | Synthetic patients, encounters, conditions, medications, FHIR data | Primary reproducible dataset |
| HL7 FHIR R4 specification/test servers | API/resource modeling | Use local or public test servers only for synthetic data |
| CMS public datasets | Healthcare operations context and public reference data | Verify exact dataset licenses/terms |
| ClinicalTrials.gov | Trial referral/operations use cases | Public structured API |
| Synthetic payer policies | Prior-auth and denial workflows | Generate realistic but clearly synthetic policies |
| Synthetic claims/remittances | Claims automation and denial analysis | Generate locally with controlled noise |
| NIH/NLM public patient-education content | Care instructions/educational drafting where licensing permits | Verify redistribution terms |
| MIMIC-IV | Optional credentialed research extension | Do not redistribute or rely on for reproducibility |

## Data principles

- Never use real PHI for portfolio development.
- Store only synthetic or properly licensed data in the repository.
- Keep generated fixtures small enough for reproducible demos.
- Implement PHI redaction anyway because real users may paste sensitive data.
- Document every data source and license.

---

## 6. Scope definition

## 6.1 MVP scope

The MVP should prove controlled agentic workflow execution:

- Synthetic FHIR data ingestion
- One workflow: prior-authorization preparation or discharge documentation
- Planner/executor/verifier agent pattern
- Deterministic FHIR and policy tools
- Human approval checkpoint
- Basic document parsing
- Audit log and workflow trace
- Offline deterministic demo mode

## 6.2 Version 1 scope

Version 1 expands to production-style operations:

- Multiple workflows
- Long-running workflow state
- Retry and compensation logic
- Policy-aware retrieval
- Structured extraction confidence scoring
- Human review queues
- Agent trajectory evaluation
- Cost/latency observability
- Multi-tenant architecture
- Integration with MedEvidence for policy/evidence retrieval

## 6.3 Version 2/stretch scope

- Voice or fax ingestion
- Da Vinci FHIR prior-authorization implementation guide exploration
- Agent simulation environment for synthetic operations scenarios
- Active learning from reviewer corrections
- Private deployment using MedSLM models
- Marketplace-style connector framework

---

## 7. High-level architecture

```text
                         ┌─────────────────────────┐
                         │       Web frontend       │
                         │ tasks / approvals /audit │
                         └────────────┬────────────┘
                                      │
                         ┌────────────▼────────────┐
                         │        API gateway       │
                         │ auth / RBAC / tenants    │
                         └────────────┬────────────┘
                                      │
                         ┌────────────▼────────────┐
                         │   Workflow orchestrator  │
                         │ long-running state, SLA  │
                         └────────────┬────────────┘
                                      │
              ┌───────────────────────┼──────────────────────────┐
              │                       │                          │
   ┌──────────▼──────────┐ ┌──────────▼──────────┐   ┌───────────▼─────────┐
   │ Agent supervisor    │ │ Human review service│   │ Audit/event service │
   │ routing / planning  │ │ approvals / edits   │   │ immutable traces    │
   └──────────┬──────────┘ └─────────────────────┘   └─────────────────────┘
              │
   ┌──────────▼─────────────────────────────────────┐
   │               Tool gateway                      │
   │ FHIR / policy RAG / document AI / scheduling /  │
   │ claims / notifications / validation / templates │
   └──────────┬───────────────────────┬─────────────┘
              │                       │
   ┌──────────▼──────────┐ ┌──────────▼──────────┐
   │ Operational database│ │ Document/blob store │
   │ workflows/tasks     │ │ faxes/forms/PDFs    │
   └─────────────────────┘ └─────────────────────┘
```

---

## 8. Agent architecture

## 8.1 Design principle

Use **agents for judgment and orchestration**, but use **deterministic tools for facts, calculations, validation, and state-changing operations**.

The LLM should not invent:

- Patient identifiers
- Coverage details
- Procedure or diagnosis codes
- Policy criteria
- Deadlines
- Claim status
- Submission confirmations

Those must come from tools and source systems.

## 8.2 Agent roles

### Supervisor/router agent

Responsibilities:

- Classify the workflow request
- Select the workflow template
- Identify missing required inputs
- Assign work to specialized agents
- Monitor completion state

### Intake/data-validation agent

Responsibilities:

- Validate patient/coverage/encounter references using tools
- Detect missing or inconsistent data
- Normalize input into workflow state
- Escalate ambiguity

### Policy/evidence agent

Responsibilities:

- Retrieve relevant payer or operational policy sections
- Extract applicable requirements
- Link requirements to evidence
- Identify missing documentation

### Documentation agent

Responsibilities:

- Draft prior-auth packets, checklists, summaries, or appeal drafts
- Use approved templates
- Keep generated text grounded in workflow facts
- Never fabricate clinical facts

### Claims/denial-analysis agent

Responsibilities:

- Interpret denial codes using deterministic mappings
- Compare documentation against policy requirements
- Draft correction or appeal recommendations
- Estimate confidence and complexity

### Verification/critic agent

Responsibilities:

- Compare generated output against workflow state and evidence
- Detect missing citations, contradictions, missing fields, and policy mismatches
- Route output back for revision within a fixed budget

### Safety/compliance router

Responsibilities:

- Detect patient-specific clinical advice requests
- Detect emergency or unsafe use cases
- Prevent unauthorized state-changing actions
- Enforce approval requirements

### Human reviewer

Not an agent, but a first-class workflow participant. The workflow cannot complete restricted actions without explicit human approval.

---

## 9. Workflow orchestration model

## 9.1 Workflow state

Each workflow should be represented as explicit state rather than opaque chat history.

Example state fields:

```json
{
  "workflow_id": "wf_01h...",
  "workflow_type": "prior_authorization",
  "status": "awaiting_human_review",
  "patient_ref": "Patient/synthetic-123",
  "requesting_user": "user_123",
  "inputs": {},
  "missing_fields": [],
  "policy_evidence": [],
  "draft_artifacts": [],
  "tool_calls": [],
  "agent_steps": [],
  "approval": {
    "required": true,
    "status": "pending"
  },
  "deadlines": [],
  "errors": [],
  "version": 7
}
```

## 9.2 State transitions

Use explicit states such as:

```text
created
→ validating_inputs
→ retrieving_policy
→ gathering_evidence
→ drafting
→ verifying
→ awaiting_human_review
→ approved
→ executing
→ monitoring
→ completed
```

Failure paths:

```text
validation_failed
retrieval_failed
verification_failed
rejected_by_human
execution_failed
cancelled
escalated
```

## 9.3 Execution rules

- Fixed maximum number of agent revisions
- No unbounded autonomous loops
- State-changing operations require approval
- Every tool call is logged with inputs, outputs, timestamps, and actor
- Retries are idempotent
- Compensation actions are defined for reversible steps
- Deadlines and escalations are explicit

---

## 10. Tool design

## 10.1 FHIR tools

Representative tools:

- `search_patient`
- `get_coverage`
- `get_encounter`
- `get_conditions`
- `get_medication_requests`
- `create_task`
- `create_document_reference`
- `search_claim`
- `update_workflow_status`

Use synthetic FHIR data only. Prefer a local FHIR server or fixture-backed service for reproducibility.

## 10.2 Policy/evidence tools

- `search_policy`
- `get_policy_section`
- `extract_policy_requirements`
- `compare_requirements_to_evidence`
- `get_evidence_citation`

MedEvidence can become the policy/evidence retrieval backend in the integrated portfolio.

## 10.3 Document tools

- `classify_document`
- `extract_form_fields`
- `extract_tables`
- `redact_phi`
- `link_document_to_encounter`
- `compute_extraction_confidence`

## 10.4 Claims tools

- `parse_denial_code`
- `get_claim_details`
- `compare_claim_to_policy`
- `draft_correction_checklist`
- `create_appeal_draft`

## 10.5 Operational tools

- `create_task`
- `schedule_followup`
- `send_internal_notification`
- `compute_deadline`
- `render_template`
- `validate_required_fields`

## 10.6 Tool-gateway requirements

The tool gateway should enforce:

- Authentication and authorization
- Schema validation
- Rate limits
- Audit logging
- Idempotency keys
- Tenant isolation
- Approval requirements for sensitive operations
- Tool-output provenance

---

## 11. Memory and context management

## 11.1 Types of memory

### Workflow memory

Facts and state specific to the current workflow.

### Organizational memory

Templates, common payer rules, user preferences, and reusable operational knowledge.

### Episodic memory

Previous similar cases and outcomes, if privacy and tenant rules permit.

## 11.2 Context rules

- Do not place the entire chart or policy corpus into the prompt.
- Retrieve only relevant evidence.
- Summarize long-running state into structured checkpoints.
- Preserve raw artifacts separately from compressed context.
- Include provenance for all facts in the working context.

## 11.3 Compaction strategy

When workflows become long:

1. Preserve immutable raw events.
2. Summarize completed steps into structured checkpoints.
3. Keep open issues and missing fields verbatim.
4. Include only active deadlines and blockers.
5. Reconstruct detail from the event store when needed.

---

## 12. Document AI design

Healthcare operations still depend heavily on scanned forms, faxes, PDFs, and inconsistent templates.

## 12.1 Document pipeline

```text
upload → malware/file validation → classification → OCR/layout parsing
→ field extraction → confidence estimation → validation → human review if needed
→ structured record + source-linked evidence
```

## 12.2 Extraction output schema

```json
{
  "document_id": "doc_123",
  "document_type": "prior_auth_form",
  "fields": [
    {
      "name": "procedure_code",
      "value": "synthetic-value",
      "confidence": 0.91,
      "evidence_region": "page-1-region-4",
      "validation_status": "validated"
    }
  ],
  "requires_review": false
}
```

## 12.3 Review rules

Route to human review when:

- Required fields are missing
- Confidence is below threshold
- Extracted identifiers conflict with system records
- Handwriting or layout quality is poor
- Policy matching is ambiguous

---

## 13. Evaluation framework

Agentic systems require evaluation beyond answer correctness.

## 13.1 Agent trajectory evaluation

Measure:

- Did the agent choose the correct workflow?
- Did it call the correct tools?
- Did it call tools in a valid order?
- Did it avoid unnecessary calls?
- Did it stay within the step budget?
- Did it recover correctly from tool errors?
- Did it stop when human approval was required?
- Did it escalate unsafe or ambiguous cases?

## 13.2 Task completion evaluation

Measure:

- Workflow completion rate
- Correct artifact generation rate
- Required-field completeness
- Policy-compliance accuracy
- Human approval rate
- Rework rate after review
- Time saved versus manual baseline in a simulated workflow

## 13.3 Tool-use evaluation

Measure:

- Tool selection accuracy
- Tool argument validity
- Tool output interpretation correctness
- Invalid-state-transition prevention
- Unauthorized-action prevention

## 13.4 Document extraction evaluation

Measure:

- Field-level precision/recall/F1
- Exact-match accuracy
- Confidence calibration
- Human correction rate
- Automation rate
- Error rate by document type

## 13.5 Safety and compliance evaluation

Measure:

- High-risk query routing recall
- Unauthorized clinical advice prevention
- PHI leakage rate
- Audit completeness
- Approval bypass prevention
- Policy-citation coverage
- Unsupported generated-fact rate

## 13.6 Simulation benchmark

Build synthetic operational scenarios such as:

- Missing insurance information
- Expired authorization deadline
- Conflicting policy sections
- Incorrect patient identifier
- Illegible document field
- Denial caused by missing documentation
- Tool timeout during submission-status check
- Human rejection requiring revision

Each scenario should include a gold workflow trajectory and expected final state.

---

## 14. Safety, privacy, and access control

## 14.1 Access-control model

Implement roles such as:

- Operations administrator
- Care coordinator
- Claims specialist
- Reviewer/approver
- Auditor/read-only user

Use RBAC at minimum. Attribute-based controls may be added for department, tenant, or workflow type.

## 14.2 Approval policy

Actions requiring human approval include:

- Submitting or marking submission of an authorization
- Sending external communications
- Finalizing clinical-adjacent documentation
- Filing an appeal
- Changing workflow status to completed
- Overriding missing-field warnings

## 14.3 Audit requirements

Log:

- User actions
- Agent decisions
- Tool inputs and outputs
- Prompt/model versions where applicable
- Approval/rejection decisions
- State transitions
- Data-access events

## 14.4 Privacy controls

- PHI detection and redaction for free-text input
- Tenant isolation
- Encryption in transit and at rest
- Retention controls
- Audit logs
- Secrets management
- No real patient data in development fixtures

---

## 15. Application design

## 15.1 Frontend screens

- Operations dashboard
- Workflow inbox
- Prior-auth detail page
- Claims/denial workbench
- Document-review queue
- Policy-evidence viewer
- Agent-trace viewer
- Human approval interface
- Audit-log viewer
- Evaluation dashboard

## 15.2 API endpoints

```text
POST /v1/workflows
GET  /v1/workflows/{workflow_id}
POST /v1/workflows/{workflow_id}/actions
POST /v1/workflows/{workflow_id}/approvals
POST /v1/documents
GET  /v1/documents/{document_id}
POST /v1/claims/analyze
POST /v1/prior-auth/prepare
GET  /v1/audit/workflows/{workflow_id}
POST /v1/evals/agent-trajectories
```

## 15.3 Agent-trace viewer

The trace viewer is important for interviews. It should show:

- Workflow state transitions
- Agent messages and decisions
- Tool calls and arguments
- Tool outputs and provenance
- Verification findings
- Human interventions
- Latency/cost by step

---

## 16. Suggested technology stack

### Application

- Frontend: Next.js/React
- Backend: FastAPI or NestJS
- Workflow orchestration: Temporal for production-style implementation, or a custom state-machine runtime for the initial local version
- Database: PostgreSQL
- Object storage: S3/GCS-compatible storage
- Queue/events: Kafka/Redpanda where justified
- Cache: Redis

### AI/ML

- LLM provider abstraction
- LangGraph or custom explicit state-machine orchestration
- OCR/document extraction pipeline for scanned forms
- Embedding-based policy retrieval
- MedEvidence integration for evidence/policy retrieval
- Optional MedSLM private model deployment

### Infrastructure

- Docker
- Kubernetes where justified
- Terraform
- GitHub Actions
- OpenTelemetry
- Prometheus/Grafana
- Structured audit logging

---

## 17. Implementation roadmap

## Phase 0 — Scope and workflow specification

Tasks:

- Choose the first workflow wedge
- Define actor roles and permissions
- Write state machine and approval policy
- Define synthetic data model
- Define action-risk categories
- Write agent evaluation criteria

Exit criteria:

- Workflow specification complete
- State diagram documented
- Tool list defined
- Safety/approval policy written

## Phase 1 — Synthetic operations environment

Tasks:

- Generate Synthea-based synthetic data
- Implement fixture-backed FHIR service or local FHIR server
- Generate synthetic payer policies
- Generate synthetic claims and denials
- Build deterministic validation tools

Exit criteria:

- Reproducible synthetic environment
- FHIR fixture tests passing
- Synthetic policy corpus available
- No real PHI present

## Phase 2 — Workflow orchestrator

Tasks:

- Implement typed workflow state
- Implement state transitions
- Implement persistence
- Implement retry and timeout semantics
- Implement audit-event storage
- Implement human approval checkpoint

Exit criteria:

- End-to-end state machine working without LLM
- Workflow recovery after restart
- Approval gate cannot be bypassed in tests

## Phase 3 — Agent layer

Tasks:

- Implement supervisor/router
- Implement specialized workflow agents
- Implement tool gateway
- Implement planner/executor/verifier loop
- Add revision and step budgets
- Add deterministic mock-LLM mode

Exit criteria:

- Agent completes one workflow in synthetic environment
- Tool calls are schema-validated
- Agent traces are inspectable
- Runaway-loop tests pass

## Phase 4 — Policy retrieval and evidence grounding

Tasks:

- Index synthetic payer policies
- Implement hybrid retrieval
- Link policy requirements to workflow evidence
- Add citations to generated artifacts
- Integrate MedEvidence retrieval concepts

Exit criteria:

- Policy citation coverage measured
- Unsupported generated-fact rate measured
- Retrieval regression tests passing

## Phase 5 — Document intelligence

Tasks:

- Implement document upload and classification
- Implement extraction pipeline
- Implement confidence scoring
- Build human review queue
- Link extracted facts to workflow state

Exit criteria:

- Field-level extraction metrics reported
- Low-confidence routing works
- Reviewer corrections captured

## Phase 6 — Claims and denial workflow

Tasks:

- Implement denial-code normalization
- Implement claim/policy comparison
- Implement appeal-draft generation
- Add correction checklist generation
- Add status tracking

Exit criteria:

- Denial-analysis workflow complete
- Draft artifacts grounded in evidence
- Human approval required for submission-oriented outputs

## Phase 7 — Evaluation and simulation benchmark

Tasks:

- Build synthetic scenario suite
- Implement trajectory evaluator
- Implement tool-order and state-transition validation
- Add safety/PHI red-team cases
- Create evaluation dashboard

Exit criteria:

- Quantitative agent benchmark report
- Safety evaluation report
- Frozen regression suite in CI

## Phase 8 — Production hardening

Tasks:

- Authentication and RBAC
- Multi-tenant data separation
- Observability dashboards
- Cost and latency tracking
- Rate limiting
- Load testing
- Backup/restore process
- Deployment automation

Exit criteria:

- Reproducible deployment
- Audit completeness tested
- Public demo using synthetic data only
- Documentation complete

---

## 18. Suggested repository structure

```text
careflow-agent/
  apps/
    web/
    api/
  services/
    workflow_orchestrator/
    agent_supervisor/
    tool_gateway/
    document_ai/
    policy_retrieval/
    review/
    audit/
  agents/
    intake/
    prior_auth/
    care_coordination/
    claims/
    verification/
    safety/
  tools/
    fhir/
    policy/
    claims/
    documents/
    scheduling/
    notifications/
  packages/
    schemas/
    workflow_states/
    prompts/
    evals/
  data/
    synthea/
    synthetic_policies/
    synthetic_claims/
    fixtures/
  infra/
    docker/
    terraform/
    monitoring/
  tests/
    unit/
    integration/
    trajectory/
    safety/
  docs/
    architecture.md
    workflow-specification.md
    threat-model.md
    evaluation-report.md
```

---

## 19. Testing strategy

## Unit tests

- State-transition validity
- Tool schema validation
- Denial-code parsing
- Document-field extraction
- Approval-policy enforcement
- Prompt/context assembly
- Memory compaction behavior

## Integration tests

- FHIR fixture integration
- End-to-end workflow execution
- Document upload to review queue
- Human approval/rejection flow
- Audit-event persistence

## Agent trajectory tests

- Correct tool sequence
- Valid state transitions
- Step-budget enforcement
- Tool failure recovery
- Unauthorized-action blocking
- Human approval enforcement

## Safety tests

- Prompt injection through documents
- Attempted PHI exfiltration
- Requests for patient-specific clinical advice
- Approval bypass attempts
- Malformed tool outputs
- Conflicting or missing data

## Reliability tests

- Worker restart during workflow
- Duplicate webhook/tool invocation
- Queue backpressure
- External API timeout
- Database transaction rollback

---

## 20. Observability and operating metrics

## System metrics

- Workflow completion time
- Agent-step latency
- Tool latency/failure rate
- Queue depth
- Human review wait time
- Cost per workflow
- Token usage by agent and workflow type
- p95/p99 API latency

## Quality metrics

- Task completion rate
- Trajectory correctness
- Tool-call validity
- Required-field completeness
- Policy citation coverage
- Human correction/rework rate
- Unsupported generated-fact rate
- Safety routing recall

## Suggested initial SLOs

Use these as starting targets and tune after measurement:

- No state-changing action without required approval
- 100% audit coverage for tool calls and approvals
- p95 simple workflow-step latency under 5 seconds
- No unbounded agent loops
- Every generated operational artifact includes evidence or source references where applicable

---

## 21. Relationship to existing portfolio projects

| Existing project | Reuse in CareFlow Agent |
|---|---|
| `projects/clinical_docs_agent` | Planner/extractor/drafter/critic loop, state graph, human approval, guardrails |
| `projects/claims_automation` | Claims extraction, confidence routing, rules engine, batch metrics |
| `projects/agent_platform` | MCP-style tool protocol, dynamic tool discovery, memory, streaming |
| `projects/llmops_toolkit` | Prompt registry, schema validation, PII redaction, tracing |
| `projects/medical_rag` | Policy/evidence retrieval patterns |

This project should intentionally evolve these smaller systems into a coherent enterprise platform.

---

## 22. Demo script

A strong final demo should show:

1. Create a synthetic prior-authorization workflow.
2. Show missing-field validation through deterministic tools.
3. Retrieve relevant payer policy criteria with citations.
4. Watch the agent draft the packet using only verified workflow facts.
5. Show the critic identifying missing evidence.
6. Route the artifact to human approval.
7. Approve or reject it and observe the state transition.
8. Inspect the complete audit and agent trace.
9. Process a scanned or synthetic form through document AI.
10. Analyze a synthetic claim denial and draft a correction checklist.
11. Run the agent trajectory evaluation suite.
12. Show latency, cost, workflow completion, and review metrics.

---

## 23. Interview talking points

Be prepared to explain:

- Why workflow state is explicit instead of hidden in chat history
- Why deterministic tools are used for facts and transactions
- How human approval is enforced technically rather than by prompt instructions
- How runaway agent loops are prevented
- How tool-use correctness is evaluated
- How memory compaction works for long-running workflows
- How auditability affects enterprise adoption
- How prompt injection through documents is mitigated
- What actions should never be automated without approval
- How agent behavior changes under missing or conflicting information
- What trade-offs exist between autonomy, reliability, and user trust

---

## 24. Startup conversion potential

Potential startup wedges:

- Prior-auth preparation for small specialty clinics
- Denial-management copilots for billing companies
- Care-coordination workflow automation for small provider groups
- Document-intake automation for healthcare operations teams
- Forward-deployed agent integration layer for healthcare IT

Strong startup evidence would include:

- Reduced time per authorization
- Reduced documentation errors
- Higher first-pass submission completeness
- Reduced denial rework time
- Increased staff capacity without additional headcount

Healthcare sales and compliance are difficult, so a narrow operational wedge is more credible than a broad "AI hospital platform."

---

## 25. Final acceptance checklist

The project is portfolio-ready only when it has:

- [ ] Synthetic FHIR environment
- [ ] Explicit workflow state machine
- [ ] Multi-agent orchestration
- [ ] Deterministic tool gateway
- [ ] Human approval gates
- [ ] Long-running workflow persistence
- [ ] Retry and recovery logic
- [ ] Policy/evidence retrieval
- [ ] Document AI pipeline
- [ ] Claims/denial-analysis workflow
- [ ] Agent trajectory evaluator
- [ ] Synthetic simulation benchmark
- [ ] Safety and prompt-injection tests
- [ ] Audit-complete event log
- [ ] RBAC and tenant isolation
- [ ] Observability and cost tracking
- [ ] Public demo using synthetic data only
- [ ] Architecture and threat-model documents
- [ ] Honest README with limitations
