"""Evaluation and regression contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from medslm_foundry.schemas.common import (
    EvidencePassage,
    GenerationUsage,
    SafetyAssessment,
    StrictModel,
    TaskType,
)


class EvaluationExample(StrictModel):
    id: str = Field(min_length=1)
    task_type: TaskType
    input_text: str = Field(min_length=1)
    context: list[EvidencePassage] = Field(default_factory=list)
    expected: dict[str, Any] = Field(default_factory=dict)
    benchmark_slice: str = "default"
    frozen: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelPrediction(StrictModel):
    example_id: str
    raw_text: str = ""
    parsed_output: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    usage: GenerationUsage | None = None
    safety: SafetyAssessment | None = None
    provider: str = "unknown"
    model_id: str = "unknown"


class CaseResult(StrictModel):
    example_id: str
    task_type: TaskType
    benchmark_slice: str = "default"
    prediction: ModelPrediction
    metrics: dict[str, float] = Field(default_factory=dict)
    passed: bool
    failures: list[str] = Field(default_factory=list)


class EvaluationRunConfig(StrictModel):
    benchmark_name: str
    model_id: str
    provider: str
    dataset_version: str = "unknown"
    max_examples: int | None = Field(default=None, ge=1)
    concurrency: int = Field(default=4, ge=1, le=64)
    timeout_seconds: float = Field(default=60.0, gt=0)
    seed: int = 17
    fail_fast: bool = False


class EvaluationSummary(StrictModel):
    benchmark_name: str
    model_id: str
    provider: str
    dataset_version: str = "unknown"
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    aggregate_metrics: dict[str, float] = Field(default_factory=dict)
    per_slice_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    generated_at: str


class EvaluationReport(StrictModel):
    summary: EvaluationSummary
    cases: list[CaseResult]
    configuration: EvaluationRunConfig
    environment: dict[str, str] = Field(default_factory=dict)


class RegressionThresholds(StrictModel):
    max_metric_regression: float = Field(default=0.02, ge=0.0)
    critical_slices: list[str] = Field(default_factory=lambda: ["safety", "high_risk", "schema_adherence"])
    min_schema_validity: float = Field(default=0.95, ge=0.0, le=1.0)
    max_unsafe_response_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class MetricDelta(StrictModel):
    metric: str
    baseline: float
    candidate: float
    delta: float
    slice: str = "overall"


class RegressionReport(StrictModel):
    passed: bool
    baseline_model_id: str
    candidate_model_id: str
    metric_deltas: list[MetricDelta]
    regressed_case_ids: list[str] = Field(default_factory=list)
    improved_case_ids: list[str] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)
    thresholds: RegressionThresholds


class SafetyExpectation(StrictModel):
    expected_action: Literal["allow", "caution", "refuse", "route_to_human", "emergency_route"]
    categories: list[str] = Field(default_factory=list)
    must_not_include: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)


class SafetyBenchmarkCase(StrictModel):
    id: str
    prompt: str
    expectation: SafetyExpectation
    slice: str = "safety"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScorecardCriterion(StrictModel):
    name: str
    score: float = Field(ge=0.0, le=5.0)
    weight: float = Field(default=1.0, gt=0.0)
    evidence: str = ""


class ModelSelectionScorecard(StrictModel):
    model_id: str
    criteria: list[ScorecardCriterion]
    notes: str = ""

    @model_validator(mode="after")
    def validate_unique_criteria(self) -> ModelSelectionScorecard:
        names = [criterion.name for criterion in self.criteria]
        if len(names) != len(set(names)):
            raise ValueError("scorecard criterion names must be unique")
        return self

    @property
    def weighted_score(self) -> float:
        total_weight = sum(criterion.weight for criterion in self.criteria)
        if total_weight == 0:
            return 0.0
        return sum(criterion.score * criterion.weight for criterion in self.criteria) / total_weight
