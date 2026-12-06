import asyncio

import httpx
import pytest

from medslm_foundry.core.config import Settings
from medslm_foundry.core.errors import ProviderError
from medslm_foundry.integration.client import MedSLMClient
from medslm_foundry.schemas.common import EvidencePassage, TaskType
from medslm_foundry.serving.app import create_app
from medslm_foundry.serving.providers.mock import MockProvider


def run(coro):
    return asyncio.run(coro)


def asgi_client(base_url="http://testserver"):
    app = create_app(
        settings=Settings(environment="test", auth_disabled=True), provider=MockProvider(latency_ms=0)
    )
    client = MedSLMClient(base_url, api_key="test-key", retries=0)
    client._client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=base_url,
        headers={"x-api-key": "test-key", "content-type": "application/json"},
    )
    return client


def test_typed_client_roundtrips_health_and_structured_response():
    client = asgi_client()

    async def scenario():
        async with client:
            health = await client.health_ready()
            response = await client.structured_task(
                TaskType.PICO_EXTRACTION,
                "Population: adults\nIntervention: metformin\nComparator: placebo\nOutcomes: HbA1c",
            )
            return health, response

    health, response = run(scenario())
    assert health["status"] == "ok"
    assert response.task_type == TaskType.PICO_EXTRACTION
    assert response.output["intervention"] == "metformin"


def test_typed_client_drug_label_uses_label_sections():
    client = asgi_client()

    async def scenario():
        async with client:
            return await client.structured_task(
                TaskType.DRUG_LABEL_QA,
                "What is the dose?",
                context=[
                    EvidencePassage(passage_id="p1", source="unit", text="The dose is 500 mg twice daily.")
                ],
            )

    response = run(scenario())
    assert response.output["citations"][0]["passage_id"] == "p1"


def test_typed_client_raises_controlled_provider_error_for_4xx():
    app = create_app(
        settings=Settings(environment="test", auth_disabled=False), provider=MockProvider(latency_ms=0)
    )
    client = MedSLMClient("http://testserver", api_key="wrong", retries=0)
    client._client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
        headers={"x-api-key": "wrong"},
    )

    async def scenario():
        async with client:
            await client.structured_task(TaskType.PICO_EXTRACTION, "Population: adults")

    with pytest.raises(ProviderError, match="HTTP 401"):
        run(scenario())
