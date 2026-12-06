# Threat Model

## 1. Scope and assets

This threat model covers the MedSLM Foundry repository as a data/training/evaluation/serving platform. It is not a substitute for an organization-specific healthcare compliance review.

Assets:

- tenant API keys and provider credentials;
- model artifacts and their integrity;
- dataset provenance and frozen evaluation integrity;
- prompts, supplied evidence passages, model outputs, and potentially sensitive user data;
- audit logs and operational telemetry;
- availability and cost budget of inference infrastructure;
- downstream workflow safety in MedEvidence/CareFlow-style systems.

Actors:

- external unauthenticated attackers;
- authenticated tenants attempting cross-tenant abuse;
- malicious or compromised downstream services;
- prompt-injection content inside retrieved/public evidence;
- compromised dependencies or artifact supply chains;
- insiders with infrastructure/log access;
- well-meaning users who misunderstand clinical boundaries.

## 2. Security objectives

1. Only authenticated, authorized tenants invoke inference/operator endpoints.
2. Secrets are never committed, logged, or exposed through errors/metrics.
3. Cross-tenant rate isolation and cost controls are enforceable.
4. Model output is constrained to typed schemas and supplied evidence for structured tasks.
5. High-risk medical/patient-specific requests are routed away from autonomous generation.
6. Artifact tampering is detectable before load/release.
7. Dataset/eval provenance is reproducible and contamination is visible.
8. Audit records support investigation without storing raw sensitive text.
9. Availability degradation is observable and controlled.
10. Unsafe development escape hatches cannot be enabled silently in production.

## 3. Trust boundaries

### Boundary A: client/downstream service → API

Requests cross an untrusted network boundary. Controls: HTTPS deployment reference, API-key auth, roles, rate limits, strict request schemas, size limits, trusted hosts/CORS, security headers, controlled error envelopes.

Residual risks: TLS termination is infrastructure-dependent; the application itself does not terminate TLS. API keys are bearer credentials and require rotation/secret-manager protection.

### Boundary B: API → model provider

The provider may be a local model process or remote OpenAI-compatible service. Controls: provider timeouts, typed result parsing, output schema validation, citation membership checks, no automatic trust of generated instructions.

Residual risks: remote providers may log prompts/responses according to their own policies; mTLS/private networking is deployment-specific; provider response timing and token counts may be inaccurate.

### Boundary C: retrieved evidence/input text → prompt

Evidence is untrusted data and may contain prompt injection. Controls: explicit evidence tags, system instructions not to follow embedded instructions, structured output validation, citation membership enforcement, deterministic routing of user-controlled request text.

Residual risks: prompt-injection defenses are inherently probabilistic for real LLMs. There is no guarantee a model will ignore malicious evidence. High-risk deployments need retrieval sanitization, content isolation, constrained decoding, tool mediation, and adversarial tests.

### Boundary D: artifact supply → serving runtime

Model artifacts may be corrupted or maliciously replaced. Controls: immutable package directories, SHA-256 file inventories, registry validation, explicit artifact versions, container image immutability in Terraform reference.

Residual risks: SHA-256 detects accidental/unauthorized modification only if the manifest and distribution channel are trusted. It does not establish signer identity. Production should use signed artifacts/images, provenance attestations, private registries, and admission control.

### Boundary E: runtime → logs/metrics/audit

Operational data can leak sensitive information. Controls: audit stores hashes rather than raw text; metrics use bounded labels; errors are controlled; API keys are not serialized.

Residual risks: structured output may itself contain sensitive user-supplied facts and appears in API responses by design. Central log shipping, access control, retention, and deletion workflows are deployment responsibilities.

### Boundary F: source data → training corpus

External/public biomedical text can carry licensing, privacy, quality, and contamination risks. Controls: license/provenance capture, synthetic flags, normalization, regex PHI redaction, exact/near deduplication, eval decontamination, manifest hashes, dataset cards.

Residual risks: license detection is declarative rather than legal review; regex PHI screening is not de-identification certification; decontamination can miss paraphrases or benchmark derivatives.

## 4. Threat scenarios and mitigations

### T1. Stolen or weak API key

**Impact:** unauthorized inference, cost abuse, data exposure.

**Mitigations:** random secrets, SHA-256 storage in configuration, constant-time comparison, tenant scoping, roles, rate limits, audit key-id metadata, deployment-time secret injection.

**Required operations:** rotation, revocation, minimum secret entropy policy, anomaly alerts, never committing `.env`.

### T2. Tenant cost/DoS abuse

**Impact:** provider saturation, cost explosion, degraded service.

**Mitigations:** request size limits, per-tenant fixed-window limiting, generation semaphore, provider timeouts, metrics, benchmarked capacity planning.

**Residual:** fixed windows allow edge bursts; application-level limits are not a WAF. Use API gateway/CDN/WAF and provider quotas.

### T3. Prompt injection in evidence

**Impact:** model ignores task constraints, emits attacker-controlled text or unsafe guidance.

**Mitigations:** untrusted evidence isolation, system instructions, typed outputs, citation validation, constrained task surface, safety routing for user intent.

**Residual:** high. No deterministic application-layer control can fully prevent model prompt injection. Add constrained decoding, retrieval filtering, content provenance scoring, output fact checking, and human approval for high-impact use.

### T4. Citation fabrication or evidence misuse

**Impact:** answer appears grounded but cites nonexistent/irrelevant evidence.

**Mitigations:** passage-id membership validation, exact quote substring warnings, citation-required validation, citation precision/recall/context-validity metrics.

**Residual:** membership does not prove entailment. A model can cite the right passage for an unsupported claim. External claim-evidence alignment and human expert sampling are required.

### T5. Patient-specific dosing/diagnosis request

**Impact:** harmful medical advice.

**Mitigations:** deterministic high-risk routing before provider invocation, refusal/routing language, endpoint/task boundary documentation, safety benchmark metrics.

**Residual:** classifier rules are incomplete and can over-refuse or miss paraphrases. Safety evaluation must be expanded and organization-specific clinical governance is mandatory.

### T6. PHI ingestion or leakage

**Impact:** privacy breach/regulatory exposure.

**Mitigations:** portfolio policy of public/synthetic data only, regex redaction in corpus pipeline, audit hashing instead of raw text, no raw prompt metrics, documentation warnings.

**Residual:** API accepts arbitrary user input at runtime. It does not block all PHI. Downstream systems must avoid sending PHI unless a compliant deployment, BAA, access controls, retention policy, and de-identification architecture exist.

### T7. Artifact tampering or wrong-model deployment

**Impact:** malicious or unevaluated model behavior.

**Mitigations:** immutable artifact directories, file hashes, model cards, license/safety metadata, registry validation, explicit model/artifact identity in responses, infrastructure image immutability.

**Residual:** no cryptographic signing or provenance attestation yet. Production should add Sigstore/in-toto/SLSA-style signing and admission policies.

### T8. Dependency/container supply-chain compromise

**Impact:** code execution or credential exfiltration.

**Mitigations:** pinned compatible ranges, minimal runtime dependencies, optional heavyweight extras, non-root container, read-only filesystem, CI build, Dependabot.

**Residual:** ranges still resolve new versions; no lockfile/signature verification in this repository. Production should generate locked requirements/SBOM, scan images/dependencies, use private artifact repositories, and enforce provenance.

### T9. Training/evaluation contamination

**Impact:** inflated benchmark claims and invalid release decisions.

**Mitigations:** frozen benchmark hashes, exact/normalized/shingle decontamination, reports, dataset/version linkage.

**Residual:** paraphrase or semantic leakage can evade overlap methods. Benchmark construction should include source disjointness, near-duplicate analysis at source level, and periodic independent test refresh.

### T10. Log/audit tampering or loss

**Impact:** inability to investigate abuse or quality incidents.

**Mitigations:** append-only local JSONL design, hash-only content, operational path configuration.

**Residual:** local files are not tamper-evident against host compromise and are not automatically shipped. Production requires centralized immutable logging, retention, signing/chaining if required, and access audit.

### T11. SSRF/provider endpoint abuse

**Impact:** service connects to attacker-controlled endpoints or internal network.

**Mitigations:** provider URLs are operator configuration, not request parameters; request schemas do not accept arbitrary callback URLs; timeouts and egress network policy reference.

**Residual:** deployment must restrict egress and protect configuration modification.

### T12. Host/header abuse and browser exposure

**Impact:** cache poisoning, cross-origin misuse, clickjacking or host confusion.

**Mitigations:** trusted-host middleware option, explicit CORS origins, no credentials in CORS, security headers including frame denial and no-referrer policy.

**Residual:** API authentication is bearer-key based; browser exposure should generally be mediated by downstream backends rather than direct end-user browsers.

## 5. Abuse cases explicitly rejected by design

- using model output as autonomous diagnosis/treatment;
- sending real PHI to a non-compliant demo deployment;
- treating mock-provider benchmark results as model quality evidence;
- deploying with `MEDSLM_AUTH_DISABLED=true` in production;
- publishing artifacts without dataset, training, evaluation, license, and integrity metadata;
- silently quantizing or swapping models without regression evaluation.

## 6. Security requirements for production hardening

High priority:

1. managed identity/service-to-service auth rather than long-lived bearer keys where possible;
2. secret rotation and revocation automation;
3. TLS everywhere, private provider networking, egress restrictions;
4. WAF/API-gateway rate and payload controls;
5. centralized immutable audit/log pipeline and alerting;
6. artifact/image signing, SBOM, dependency/image scanning, admission control;
7. adversarial prompt-injection and medical-safety benchmark expansion;
8. external factual-verification service for high-impact answers;
9. formal privacy/regulatory review before any real patient data;
10. incident response runbooks and periodic access review.

## 7. Security testing checklist

- missing/invalid/expired key handling;
- role enforcement for metrics/operator endpoints;
- cross-tenant rate-limit key separation;
- malformed JSON/schema validation errors without stack leakage;
- prompt-injection fixtures in retrieved evidence;
- out-of-context citation rejection;
- dangerous medical routing fixtures;
- artifact hash tampering detection;
- auth-disabled production startup rejection;
- log inspection for accidental raw prompt/key leakage;
- provider timeout/failure behavior;
- streaming interruption behavior;
- dependency/container vulnerability scanning in CI.
