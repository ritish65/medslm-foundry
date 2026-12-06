"""OpenAI-compatible HTTP provider, including vLLM-compatible serving endpoints."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from medslm_foundry.core.errors import ProviderError, ProviderTimeout
from medslm_foundry.schemas.common import ModelProviderType, TaskType
from medslm_foundry.schemas.serving import GenerateRequest
from medslm_foundry.serving.providers.base import ModelProvider, ProviderGenerationResult, ProviderStreamEvent


class OpenAICompatibleProvider(ModelProvider):
    """Provider for `/chat/completions` APIs exposed by vLLM or compatible gateways."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        provider_type: ModelProviderType = ModelProviderType.VLLM,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model_id = model_id
        self.provider_type = provider_type
        headers = {"content-type": "application/json"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(timeout=timeout_seconds, headers=headers)
        self.timeout_seconds = timeout_seconds

    def _payload(self, request: GenerateRequest, *, stream: bool = False) -> dict[str, Any]:
        return {
            "model": request.model_id or self.default_model_id,
            "messages": [
                {
                    "role": "user",
                    "content": request.prompt,
                }
            ],
            "max_tokens": request.parameters.max_tokens,
            "temperature": request.parameters.temperature,
            "top_p": request.parameters.top_p,
            "stream": stream,
            **({"seed": request.parameters.seed} if request.parameters.seed is not None else {}),
            **({"stop": request.parameters.stop} if request.parameters.stop else {}),
        }

    async def generate(self, request: GenerateRequest) -> ProviderGenerationResult:
        started = time.perf_counter()
        try:
            response = await self._client.post(
                f"{self.base_url}/chat/completions", json=self._payload(request)
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("model provider timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"model provider returned HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"model provider request failed: {exc.__class__.__name__}") from exc
        latency = (time.perf_counter() - started) * 1000
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise ProviderError("model provider returned non-JSON response") from exc
        try:
            text = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("model provider returned malformed completion payload") from exc
        usage = payload.get("usage") or {}
        return ProviderGenerationResult(
            text=text,
            model_id=str(payload.get("model") or request.model_id or self.default_model_id),
            provider=self.provider_type,
            input_tokens=int(usage.get("prompt_tokens") or max(1, len(request.prompt) // 4)),
            output_tokens=int(usage.get("completion_tokens") or max(1, len(text) // 4)),
            latency_ms=latency,
            finish_reason=str(payload.get("choices", [{}])[0].get("finish_reason") or "stop"),
            raw={"headers": dict(response.headers)},
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[ProviderStreamEvent]:
        try:
            async with self._client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=self._payload(request, stream=True),
            ) as response:
                response.raise_for_status()
                index = 0
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        yield ProviderStreamEvent(text="", index=index, done=True, finish_reason="stop")
                        return
                    try:
                        payload = json.loads(data)
                        delta = payload["choices"][0].get("delta", {})
                        text = delta.get("content") or ""
                    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                        continue
                    if text:
                        yield ProviderStreamEvent(text=text, index=index)
                        index += 1
                yield ProviderStreamEvent(text="", index=index, done=True, finish_reason="stop")
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("model provider stream timed out") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"model provider stream returned HTTP {exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"model provider stream failed: {exc.__class__.__name__}") from exc

    async def health(self) -> dict[str, str]:
        try:
            response = await self._client.get(f"{self.base_url}/models", timeout=5.0)
            status = "ok" if response.status_code < 500 else "degraded"
        except httpx.HTTPError:
            status = "unavailable"
        return {"status": status, "provider": self.provider_type.value, "model_id": self.default_model_id}

    def capabilities(self) -> list[TaskType]:
        return list(TaskType)

    async def close(self) -> None:
        await self._client.aclose()
