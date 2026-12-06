"""Inference cost accounting."""

from __future__ import annotations

from medslm_foundry.schemas.common import GenerationUsage


def estimate_cost_usd(
    input_tokens: int, output_tokens: int, *, input_cost_per_million: float, output_cost_per_million: float
) -> float:
    return (
        input_tokens / 1_000_000 * input_cost_per_million
        + output_tokens / 1_000_000 * output_cost_per_million
    )


def build_usage(
    input_tokens: int,
    output_tokens: int,
    *,
    input_cost_per_million: float = 0.0,
    output_cost_per_million: float = 0.0,
) -> GenerationUsage:
    return GenerationUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        estimated_cost_usd=estimate_cost_usd(
            input_tokens,
            output_tokens,
            input_cost_per_million=input_cost_per_million,
            output_cost_per_million=output_cost_per_million,
        ),
    )
