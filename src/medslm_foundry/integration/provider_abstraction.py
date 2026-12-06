"""Cost/quality/privacy-aware model routing primitives for downstream applications."""

from __future__ import annotations

from dataclasses import dataclass, field

from medslm_foundry.schemas.common import RiskLevel, TaskType


@dataclass(frozen=True)
class ProviderCandidate:
    name: str
    provider_type: str
    supported_tasks: frozenset[TaskType]
    cost_per_million_input: float = 0.0
    cost_per_million_output: float = 0.0
    mean_latency_ms: float | None = None
    quality_rank: int = 1
    private_deployment: bool = False
    max_context_chars: int = 128_000
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderRoutingPolicy:
    """Explicit routing policy; not a learned or hidden decision-maker."""

    prefer_private_for_sensitive_data: bool = True
    max_small_model_context_chars: int = 64_000
    small_model_tasks: frozenset[TaskType] = frozenset(
        {
            TaskType.PICO_EXTRACTION,
            TaskType.CLINICAL_NOTE_STRUCTURING,
            TaskType.TRIAL_ELIGIBILITY_EXTRACTION,
            TaskType.BIOMEDICAL_SUMMARIZATION,
        }
    )
    minimum_quality_rank_for_high_risk: int = 3

    def route(
        self,
        *,
        task_type: TaskType,
        candidates: list[ProviderCandidate],
        context_chars: int = 0,
        sensitive_data: bool = False,
        risk_level: RiskLevel = RiskLevel.LOW,
    ) -> ProviderCandidate:
        eligible = [
            candidate
            for candidate in candidates
            if task_type in candidate.supported_tasks and context_chars <= candidate.max_context_chars
        ]
        if sensitive_data and self.prefer_private_for_sensitive_data:
            private = [candidate for candidate in eligible if candidate.private_deployment]
            if private:
                eligible = private
        if risk_level in {RiskLevel.HIGH, RiskLevel.CRITICAL}:
            high_quality = [
                candidate
                for candidate in eligible
                if candidate.quality_rank >= self.minimum_quality_rank_for_high_risk
            ]
            if high_quality:
                eligible = high_quality
        if task_type in self.small_model_tasks and risk_level in {RiskLevel.LOW, RiskLevel.MODERATE}:
            small = [
                candidate for candidate in eligible if candidate.provider_type in {"medslm", "local", "vllm"}
            ]
            if small and context_chars <= self.max_small_model_context_chars:
                eligible = small
        if not eligible:
            raise ValueError("no provider satisfies routing constraints")
        return min(
            eligible,
            key=lambda candidate: (
                candidate.cost_per_million_input + candidate.cost_per_million_output,
                candidate.mean_latency_ms or 0,
                -candidate.quality_rank,
                candidate.name,
            ),
        )
