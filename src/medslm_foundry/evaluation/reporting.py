"""Evaluation report persistence and human-readable rendering."""

from __future__ import annotations

from pathlib import Path

from medslm_foundry.core.utils import atomic_write_json
from medslm_foundry.schemas.evaluation import EvaluationReport, RegressionReport


def write_evaluation_report(report: EvaluationReport, output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{report.summary.benchmark_name}-{report.summary.model_id}".replace("/", "_")
    json_path = output / f"{stem}.json"
    markdown_path = output / f"{stem}.md"
    atomic_write_json(json_path, report.model_dump(mode="json"))
    markdown_path.write_text(render_evaluation_report(report), encoding="utf-8", newline="\n")
    return json_path, markdown_path


def render_evaluation_report(report: EvaluationReport) -> str:
    summary = report.summary
    lines = [
        f"# Evaluation Report: {summary.benchmark_name}",
        "",
        f"- Model: `{summary.model_id}`",
        f"- Provider: `{summary.provider}`",
        f"- Dataset version: `{summary.dataset_version}`",
        f"- Generated at: `{summary.generated_at}`",
        f"- Cases passed: **{summary.passed_cases}/{summary.total_cases}**",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for metric, value in sorted(summary.aggregate_metrics.items()):
        lines.append(f"| {metric} | {value:.4f} |")
    lines.extend(["", "## Slice metrics", ""])
    for slice_name, metrics in sorted(summary.per_slice_metrics.items()):
        lines.append(f"### {slice_name}")
        lines.extend(["", "| Metric | Value |", "|---|---:|"])
        for metric, value in sorted(metrics.items()):
            lines.append(f"| {metric} | {value:.4f} |")
        lines.append("")
    failures = [case for case in report.cases if not case.passed]
    lines.extend(["## Failing cases", ""])
    if not failures:
        lines.append("No failing cases.")
    else:
        for case in failures[:50]:
            lines.append(f"- `{case.example_id}` ({case.benchmark_slice}): {', '.join(case.failures)}")
        if len(failures) > 50:
            lines.append(f"- … {len(failures) - 50} additional failures omitted; inspect JSON report")
    lines.extend(
        [
            "",
            "## Interpretation caveats",
            "",
            "These metrics are regression signals under frozen task definitions. Lexical grounding heuristics do not prove biomedical correctness, and benchmark performance does not establish clinical safety. Review per-case failures before drawing model-quality conclusions.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_regression_report(report: RegressionReport) -> str:
    lines = [
        "# Model Regression Report",
        "",
        f"- Baseline: `{report.baseline_model_id}`",
        f"- Candidate: `{report.candidate_model_id}`",
        f"- Gate passed: **{str(report.passed).lower()}**",
        "",
        "## Blocking reasons",
        "",
    ]
    lines.extend(
        f"- {reason}" for reason in report.blocking_reasons
    ) if report.blocking_reasons else lines.append("- None")
    lines.extend(
        ["", "## Metric deltas", "", "| Metric | Baseline | Candidate | Delta |", "|---|---:|---:|---:|"]
    )
    for delta in report.metric_deltas:
        lines.append(
            f"| {delta.metric} | {delta.baseline:.4f} | {delta.candidate:.4f} | {delta.delta:+.4f} |"
        )
    lines.extend(
        [
            "",
            f"Regressed cases: {len(report.regressed_case_ids)}",
            f"Improved cases: {len(report.improved_case_ids)}",
        ]
    )
    return "\n".join(lines) + "\n"
