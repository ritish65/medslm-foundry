"""Inference cost economics."""

from __future__ import annotations


def token_cost(
    input_tokens: int, output_tokens: int, input_cost_per_million: float, output_cost_per_million: float
) -> float:
    return (
        input_tokens / 1_000_000 * input_cost_per_million
        + output_tokens / 1_000_000 * output_cost_per_million
    )


def cost_per_million_requests(mean_cost_per_request: float) -> float:
    if mean_cost_per_request < 0:
        raise ValueError("mean cost cannot be negative")
    return mean_cost_per_request * 1_000_000


def gpu_hourly_cost_per_request(
    gpu_hour_cost: float, requests_per_hour: float, gpu_count: float = 1.0
) -> float:
    if requests_per_hour <= 0:
        raise ValueError("requests_per_hour must be positive")
    if gpu_hour_cost < 0 or gpu_count <= 0:
        raise ValueError("gpu cost must be non-negative and count positive")
    return gpu_hour_cost * gpu_count / requests_per_hour


def utilization_adjusted_cost(
    gpu_hour_cost: float, throughput_requests_per_hour: float, utilization_fraction: float
) -> float:
    """Simple capacity-model cost adjusted for measured average utilization.

    This is a planning estimate, not billing truth; quotas, idle capacity, replicas,
    networking, storage, and reliability overhead must be modeled separately.
    """

    if not 0 < utilization_fraction <= 1:
        raise ValueError("utilization_fraction must be in (0, 1]")
    return gpu_hourly_cost_per_request(gpu_hour_cost, throughput_requests_per_hour) / utilization_fraction
