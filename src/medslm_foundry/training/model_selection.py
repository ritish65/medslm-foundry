"""Base-model selection scorecards."""

from __future__ import annotations

from medslm_foundry.schemas.evaluation import ModelSelectionScorecard, ScorecardCriterion

DEFAULT_CRITERIA = [
    "license_suitability",
    "parameter_memory_fit",
    "context_length",
    "biomedical_tokenizer_behavior",
    "base_benchmark_performance",
    "fine_tuning_ecosystem",
    "serving_runtime_compatibility",
    "quantization_support",
    "inference_cost",
    "maintenance_reproducibility",
]


def create_scorecard(
    model_id: str, scores: dict[str, tuple[float, str]], weights: dict[str, float] | None = None
) -> ModelSelectionScorecard:
    """Create a validated scorecard from `(score, evidence)` tuples."""

    unknown = sorted(set(scores) - set(DEFAULT_CRITERIA))
    if unknown:
        raise ValueError(f"unknown scorecard criteria: {', '.join(unknown)}")
    missing = sorted(set(DEFAULT_CRITERIA) - set(scores))
    if missing:
        raise ValueError(f"missing scorecard criteria: {', '.join(missing)}")
    return ModelSelectionScorecard(
        model_id=model_id,
        criteria=[
            ScorecardCriterion(
                name=name,
                score=scores[name][0],
                weight=(weights or {}).get(name, 1.0),
                evidence=scores[name][1],
            )
            for name in DEFAULT_CRITERIA
        ],
    )


def rank_scorecards(scorecards: list[ModelSelectionScorecard]) -> list[ModelSelectionScorecard]:
    return sorted(scorecards, key=lambda scorecard: scorecard.weighted_score, reverse=True)


def render_scorecard_report(scorecards: list[ModelSelectionScorecard]) -> str:
    ranked = rank_scorecards(scorecards)
    lines = [
        "# Model Selection Scorecard",
        "",
        "| Rank | Model | Weighted score |",
        "|---:|---|---:|",
    ]
    for index, scorecard in enumerate(ranked, start=1):
        lines.append(f"| {index} | `{scorecard.model_id}` | {scorecard.weighted_score:.2f}/5 |")
    for scorecard in ranked:
        lines.extend(
            [
                "",
                f"## {scorecard.model_id}",
                "",
                "| Criterion | Score | Weight | Evidence |",
                "|---|---:|---:|---|",
            ]
        )
        for criterion in scorecard.criteria:
            evidence = criterion.evidence.replace("|", "\\|")
            lines.append(
                f"| {criterion.name} | {criterion.score:.1f} | {criterion.weight:.1f} | {evidence} |"
            )
        if scorecard.notes:
            lines.extend(["", scorecard.notes])
    lines.extend(
        [
            "",
            "Scores are decision inputs, not proof. Final selection must also include tokenizer measurements, baseline task evaluation, license review, and hardware-fit validation.",
        ]
    )
    return "\n".join(lines) + "\n"
