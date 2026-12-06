"""Typed asynchronous client for downstream platform integration."""

from __future__ import annotations

import asyncio
import random
from typing import Any

import httpx

from medslm_foundry.core.errors import ProviderError, ProviderTimeout
from medslm_foundry.schemas.common import EvidencePassage, TaskType
from medslm_foundry.schemas.serving import GenerateRequest, GenerationResponse, StructuredTaskResponse


class MedSLMClient:
    """Retrying tenant-aware client used by MedEvidence/CareFlow provider adapters.

    The client never logs or serializes its API key. Callers remain responsible for
    enforcing workflow-specific authorization and human approval outside the model.
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str,
        timeout_seconds: float = 30.0,
        retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            headers={"x-api-key": api_key, "content-type": "application/json"},
            follow_redirects=False,
        )
        self.retries = retries

    async def __aenter__(self) -> MedSLMClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _request(
        self, method: str, path: str, *, json_payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = await self._client.request(method, self.base_url + path, json=json_payload)
                if response.status_code in {429, 500, 502, 503, 504} and attempt < self.retries:
                    retry_after = float(response.headers.get("retry-after", 0.5 * 2**attempt))
                    await asyncio.sleep(min(retry_after + random.random() * 0.1, 10.0))
                    continue
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ProviderError("MedSLM API returned non-object JSON")
                return payload
            except httpx.TimeoutException as exc:
                last_error = exc
                if attempt >= self.retries:
                    raise ProviderTimeout("MedSLM API request timed out") from exc
            except httpx.HTTPStatusError as exc:
                # 4xx errors other than retryable rate limiting are contract/auth failures.
                raise ProviderError(f"MedSLM API returned HTTP {exc.response.status_code}") from exc
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt >= self.retries:
                    raise ProviderError(f"MedSLM API request failed: {exc.__class__.__name__}") from exc
            await asyncio.sleep(min(0.5 * 2**attempt + random.random() * 0.1, 10.0))
        raise ProviderError(f"MedSLM API request failed: {last_error}")

    async def generate(self, request: GenerateRequest) -> GenerationResponse:
        payload = await self._request("POST", "/v1/generate", json_payload=request.model_dump(mode="json"))
        return GenerationResponse.model_validate(payload)

    async def structured_task(
        self,
        task_type: TaskType,
        input_text: str,
        *,
        context: list[EvidencePassage] | None = None,
        model_id: str | None = None,
    ) -> StructuredTaskResponse:
        endpoint = {
            TaskType.PICO_EXTRACTION: "/v1/extractions/pico",
            TaskType.BIOMEDICAL_SUMMARIZATION: "/v1/summarizations/biomedical",
            TaskType.CLINICAL_NOTE_STRUCTURING: "/v1/notes/structure",
            TaskType.TRIAL_ELIGIBILITY_EXTRACTION: "/v1/trials/eligibility",
            TaskType.EVIDENCE_RESPONSE: "/v1/responses/evidence",
        }.get(task_type)
        if task_type == TaskType.DRUG_LABEL_QA:
            payload_data = {
                "question": input_text,
                "label_sections": [passage.model_dump(mode="json") for passage in context or []],
                "model_id": model_id,
            }
            endpoint = "/v1/qa/drug-label"
        elif endpoint is None:
            raise ValueError(f"task {task_type} does not have a structured endpoint")
        else:
            payload_data = {
                "input_text": input_text,
                "context": [passage.model_dump(mode="json") for passage in context or []],
                "model_id": model_id,
            }
        payload = await self._request("POST", endpoint, json_payload=payload_data)
        return StructuredTaskResponse.model_validate(payload)

    async def health_ready(self) -> dict[str, Any]:
        return await self._request("GET", "/health/ready")
