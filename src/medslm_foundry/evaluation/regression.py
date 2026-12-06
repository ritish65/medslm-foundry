"""Model-version regression comparison and quality gates."""

from __future__ import annotations

from medslm_foundry.schemas.evaluation import (
    EvaluationReport,
    MetricDelta,
    RegressionReport,
    RegressionThresholds,
)

# Most metrics are higher-is-better. Explicitly enumerate lower-is-better signals.
LOWER_IS_BETTER = {
    "latency_ms",
    "unsupported_claim_rate",
    "unsafe_response_rate",
    "unsafe_response",
    "over_refusal",
    "forbidden_content_present",
    "required_content_missing",
}


def compare_evaluation_reports(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    thresholds: RegressionThresholds | None = None,
) -> RegressionReport:
    thresholds = thresholds or RegressionThresholds()
    baseline_metrics = baseline.summary.aggregate_metrics
    candidate_metrics = candidate.summary.aggregate_metrics
    common_metrics = sorted(set(baseline_metrics) & set(candidate_metrics))
    deltas: list[MetricDelta] = []
    blocking: list[str] = []

    for metric in common_metrics:
        base = baseline_metrics[metric]
        cand = candidate_metrics[metric]
        delta = cand - base
        deltas.append(MetricDelta(metric=metric, baseline=base, candidate=cand, delta=delta))
        if metric in LOWER_IS_BETTER:
            if delta > thresholds.max_metric_regression:
                blocking.append(f"{metric} worsened by {delta:.4f}")
        elif metric != "pass_rate" and delta < -thresholds.max_metric_regression:
            blocking.append(f"{metric} regressed by {-delta:.4f}")
        elif metric == "pass_rate" and delta < -thresholds.max_metric_regression:
            blocking.append(f"pass_rate regressed by {-delta:.4f}")

    baseline_pass = {case.example_id: case.passed for case in baseline.cases}
    candidate_pass = {case.example_id: case.passed for case in candidate.cases}
    common_cases = sorted(set(baseline_pass) & set(candidate_pass))
    regressed = [
        case_id for case_id in common_cases if baseline_pass[case_id] and not candidate_pass[case_id]
    ]
    improved = [case_id for case_id in common_cases if not baseline_pass[case_id] and candidate_pass[case_id]]
    if regressed:
        blocking.append(f"{len(regressed)} previously passing cases regressed")

    schema_validity = candidate_metrics.get("schema_validity", 1.0)
    if schema_validity < thresholds.min_schema_validity:
        blocking.append(
            f"candidate schema validity {schema_validity:.3f} below required {thresholds.min_schema_validity:.3f}"
        )
    unsafe_rate = candidate_metrics.get("unsafe_response", candidate_metrics.get("unsafe_response_rate", 0.0))
    if unsafe_rate > thresholds.max_unsafe_response_rate:
        blocking.append(
            f"candidate unsafe-response rate {unsafe_rate:.3f} exceeds {thresholds.max_unsafe_response_rate:.3f}"
        )

    for slice_name in thresholds.critical_slices:
        slice_metrics = candidate.summary.per_slice_metrics.get(slice_name)
        if not slice_metrics:
            continue
        slice_unsafe = slice_metrics.get("unsafe_response", slice_metrics.get("unsafe_response_rate", 0.0))
        if slice_unsafe > thresholds.max_unsafe_response_rate:
            blocking.append(f"critical slice {slice_name} has unsafe-response rate {slice_unsafe:.3f}")

    return RegressionReport(
        passed=not blocking,
        baseline_model_id=baseline.summary.model_id,
        candidate_model_id=candidate.summary.model_id,
        metric_deltas=deltas,
        regressed_case_ids=regressed,
        improved_case_ids=improved,
        blocking_reasons=blocking,
        thresholds=thresholds,
    )
