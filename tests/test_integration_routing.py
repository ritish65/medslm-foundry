import asyncio

import httpx
import pytest

from medslm_foundry.core.errors import ProviderError
from medslm_foundry.integration.client import MedSLMClient
from medslm_foundry.integration.provider_abstraction import (
    ProviderCandidate,
    ProviderRoutingPolicy,
)
from medslm_foundry.schemas.common import RiskLevel, TaskType


def run(coro):
    return asyncio.run(coro)


def candidate(name, provider_type="medslm", cost=1.0, quality=3, private=False, context=64_000):
    return ProviderCandidate(
        name=name,
        provider_type=provider_type,
        supported_tasks=frozenset({TaskType.PICO_EXTRACTION}),
        cost_per_million_input=cost,
        cost_per_million_output=cost,
        mean_latency_ms=100,
        quality_rank=quality,
        private_deployment=private,
        max_context_chars=context,
    )


def test_provider_policy_prefers_small_low_cost_model_for_bounded_low_risk_task():
    policy = ProviderRoutingPolicy()
    small = candidate("small", provider_type="vllm", cost=1.0)
    large = candidate("large", provider_type="frontier", cost=8.0, quality=5)
    selected = policy.route(
        task_type=TaskType.PICO_EXTRACTION,
        candidates=[large, small],
        context_chars=1000,
        risk_level=RiskLevel.LOW,
    )
    assert selected.name == "small"


def test_provider_policy_prefers_private_deployment_for_sensitive_data():
    policy = ProviderRoutingPolicy()
    public = candidate("public", cost=0.1, private=False)
    private = candidate("private", cost=3.0, private=True)
    selected = policy.route(
        task_type=TaskType.PICO_EXTRACTION,
        candidates=[public, private],
        context_chars=1000,
        sensitive_data=True,
    )
    assert selected.name == "private"


def test_provider_policy_enforces_quality_floor_for_high_risk_and_context_limit():
    policy = ProviderRoutingPolicy(minimum_quality_rank_for_high_risk=4)
    low_quality = candidate("low-quality", quality=2)
    high_quality = candidate("high-quality", quality=5, cost=4)
    selected = policy.route(
        task_type=TaskType.PICO_EXTRACTION,
        candidates=[low_quality, high_quality],
        risk_level=RiskLevel.HIGH,
    )
    assert selected.name == "high-quality"
    with pytest.raises(ValueError, match="no provider"):
        policy.route(
            task_type=TaskType.PICO_EXTRACTION,
            candidates=[candidate("short-context", context=10)],
            context_chars=100,
        )


def test_integration_client_disables_redirects_and_retries_rate_limit():
    responses = [
        httpx.Response(429, headers={"retry-after": "0"}, json={"error": "busy"}),
        httpx.Response(200, json={"status": "ok"}),
    ]
    calls = []

    def handler(request):
        calls.append(request)
        return responses.pop(0)

    client = MedSLMClient("http://api.test", api_key="secret", retries=1)
    assert client._client.follow_redirects is False
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://api.test")

    async def scenario():
        async with client:
            return await client.health_ready()

    assert run(scenario()) == {"status": "ok"}
    assert len(calls) == 2


def test_integration_client_does_not_retry_nonretryable_http_error():
    def handler(request):
        return httpx.Response(400, json={"error": "bad request"})

    client = MedSLMClient("http://api.test", api_key="secret", retries=2)
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://api.test")

    async def scenario():
        async with client:
            await client.health_ready()

    with pytest.raises(ProviderError, match="HTTP 400"):
        run(scenario())
