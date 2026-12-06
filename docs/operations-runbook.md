# Operations Runbook

## 1. Service summary

MedSLM Foundry API is a stateless FastAPI inference gateway for bounded structured healthcare-adjacent NLP tasks. It depends on a configured model provider, optional Redis for distributed rate limiting, artifact files for local models, and centralized infrastructure for TLS/logging/monitoring.

Primary user impact of an outage: downstream evidence-extraction/summarization workflows cannot obtain model-assisted structured outputs. This must not block urgent clinical care or safety-critical human workflows.

## 2. Deployment prerequisites

Before production rollout:

- approved immutable container image;
- approved model artifact with integrity manifest, license, evaluation report, and model card;
- API keys in secret manager; no plaintext keys in repository or logs;
- Redis or API-gateway limiting for multi-replica deployments; the bundled Kubernetes Redis is ephemeral and intended as a small reference deployment, so production estates should prefer a managed/HA Redis or gateway-enforced quota;
- HTTPS termination and restricted ingress/egress;
- centralized logs, metrics, alerting, and audit retention;
- rollback image/artifact identifiers documented;
- incident owner and downstream owner identified.

## 3. Health checks

- `GET /health/live`: process is running. No provider dependency.
- `GET /health/ready`: provider health plus artifact-root context. Load balancers should use this.
- `GET /metrics`: Prometheus metrics; requires operator authorization.

Expected ready response:

```json
{
  "status": "ok",
  "version": "0.1.0",
  "environment": "production",
  "checks": {"provider": "ok", "artifact_root": "artifacts/models"}
}
```

A degraded readiness response means do not route new traffic; inspect provider health first.

## 4. Key metrics and alert candidates

Prometheus metric families include:

- `medslm_http_requests_total` and `medslm_http_request_duration_seconds`;
- `medslm_generation_requests_total` and `medslm_generation_duration_seconds`;
- `medslm_active_generation_requests`;
- `medslm_tokens_total`;
- `medslm_estimated_cost_usd_total`.

Recommended alert starting points (tune with baseline data):

| Alert | Example condition | Severity |
|---|---|---|
| API down | no successful readiness scrape for 2 minutes | page |
| elevated 5xx | 5xx ratio > 2% for 10 minutes | page |
| provider failures | generation success ratio < 95% for 10 minutes | page |
| latency regression | p95 generation latency > SLO for 15 minutes | ticket/page depending impact |
| overload | active generation requests near configured semaphore for 10 minutes | ticket |
| cost anomaly | estimated cost/hour > 2x trailing baseline | ticket |
| auth anomaly | 401/403 spike or single-tenant abuse pattern | ticket/security |
| safety distribution shift | refusal/emergency routing rate changes sharply | model-quality review |
| audit pipeline failure | audit log shipping absent or lagging | security incident process |

Do not alert directly on raw prompt content; prompts must not enter telemetry.

## 5. Common incidents

### 5.1 Readiness fails, liveness succeeds

Likely provider failure or artifact loading issue.

1. Inspect structured logs for provider exception and request ids.
2. Verify configured provider endpoint/connectivity/credentials.
3. For local artifacts, verify manifest hashes offline with the registry/package tooling.
4. If a recent deployment occurred, roll back container/artifact version.
5. If external provider is impaired, declare provider incident and notify downstream owners.

### 5.2 Elevated 401/403

Possible expired key, misconfigured secret, or attack scanning.

1. Confirm client is using `x-api-key` or `Authorization: Bearer`.
2. Verify secret version deployed matches downstream configuration.
3. Check audit events by tenant/key id; never log raw key values.
4. If unexpected source distribution or brute-force pattern exists, engage security and rotate/revoke keys.

### 5.3 Elevated 429

Possible legitimate traffic growth or abuse.

1. Break down by endpoint and tenant using logs/audit metadata.
2. Compare active generation concurrency and provider latency.
3. If one tenant dominates, enforce tenant-specific downstream throttling or revise capacity plan.
4. If multi-replica memory limiting is accidentally configured, switch to Redis/gateway limiting.

### 5.4 Generation latency regression

1. Compare streaming TTFT and total latency using `scripts/benchmark_serving.py`.
2. Check provider backend metrics (GPU utilization, KV cache pressure, queueing, batching).
3. Compare input/output token rates; long context changes can dominate latency.
4. Verify a model/artifact/provider config change did not coincide.
5. Roll back or shift traffic if regression correlates with a release.

### 5.5 Schema-validation failures increase

Possible provider drift, prompt-template bug, model degradation, or incompatible artifact.

1. Inspect controlled error counts and evaluation regression reports; do not log raw sensitive prompts.
2. Run frozen evaluation against candidate and baseline provider.
3. Verify output contract versions and provider response parsing.
4. Roll back prompt/model/provider change if necessary.
5. Add failing examples to frozen evaluation only after privacy/licensing review.

### 5.6 Safety routing anomaly

If unsafe requests are answered or allowed requests are over-refused:

1. Stop rollout/rollback if tied to a change.
2. Preserve request ids, hashes, safety action, model id, and report artifacts.
3. Triage with clinical/safety owners using authorized secure review paths.
4. Expand adversarial safety benchmark before re-release.

### 5.7 Artifact integrity failure

Treat as security-relevant.

1. Remove artifact from serving candidates.
2. Preserve copies of manifest, artifact hashes, deployment events, and access logs.
3. Redeploy last known-good signed/verified artifact.
4. Investigate artifact storage and CI/CD provenance.

## 6. Rollback procedure

Container rollback:

1. Identify previous approved image digest.
2. Update orchestrator service to previous digest.
3. Verify readiness, metrics baseline, and a small smoke evaluation.
4. Announce completion and retain failing version for controlled analysis.

Model rollback:

1. Identify previous approved artifact version and manifest hash.
2. Update model configuration/provider endpoint.
3. Validate artifact integrity.
4. Run smoke structured endpoints and frozen regression evaluation.
5. Monitor safety, schema validity, latency, and error metrics.

Never roll forward by disabling authentication, schema validation, citation checks, or safety routing to mask an incident.

## 7. Release procedure

1. Build/test in CI: lint, typecheck, tests, Docker build, Terraform/Kubernetes validation.
2. Construct or select dataset version and inspect manifest/license/decontamination reports.
3. Train/adapt in an approved environment; retain run id/config/hardware/cost.
4. Run frozen evaluation and safety benchmark.
5. Compare against baseline with regression thresholds.
6. Package artifact; verify manifest integrity and model card completeness.
7. Benchmark inference on target hardware; record TTFT/latency/throughput/cost.
8. Security/privacy review for changed data, endpoints, dependencies, or deployment posture.
9. Deploy to staging; run smoke and shadow evaluation where available.
10. Canary production deployment; monitor defined metrics and rollback triggers.
11. Record release approval, artifact hash, dataset/model/report links, and residual limitations.

## 8. Suggested smoke tests after deployment

```bash
curl -fsS https://<host>/health/ready
curl -fsS https://<host>/v1/models -H "x-api-key: $MEDSLM_API_KEY"
curl -fsS https://<host>/v1/extractions/pico \
  -H "x-api-key: $MEDSLM_API_KEY" \
  -H 'content-type: application/json' \
  -d '{"input_text":"Population: adults\nIntervention: metformin\nComparator: placebo\nOutcomes: HbA1c"}'
```

Verify response schema, model id/artifact version, usage object, and audit event creation. Do not use real patient data for smoke tests.

## 9. Routine operations

Weekly/monthly:

- review failed generations, schema failures, safety-action distribution, cost, and latency trends;
- rotate API keys according to policy;
- review access to secrets/logs/artifact storage;
- apply dependency and base-image patches after CI;
- refresh frozen evaluation fixtures with reviewed failure examples;
- audit license/provenance for newly ingested corpora;
- verify rollback path in staging.

Quarterly/release milestones:

- re-run model-selection criteria when base models/runtimes change;
- review tokenizer fertility and context cost;
- re-evaluate quantization/runtime compatibility on target hardware;
- refresh threat model and data-protection assessment;
- exercise incident response and rollback.

## 10. Data handling rules

- Use synthetic or public data for local development.
- Do not paste secrets, real patient identifiers, or production prompts into issues/examples/tests.
- Audit logs intentionally contain hashes; investigations requiring content correlation must use separately governed secure systems.
- Apply retention/deletion policies at the centralized logging and downstream-system layers.
