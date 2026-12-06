"""Provider abstraction used by serving, evaluation, and downstream applications."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from medslm_foundry.schemas.common import ModelProviderType, TaskType
from medslm_foundry.schemas.serving import GenerateRequest


@dataclass
class ProviderGenerationResult:
    text: str
    model_id: str
    provider: ModelProviderType
    input_tokens: int
    output_tokens: int
    latency_ms: float
    structured_output: dict[str, Any] | None = None
    finish_reason: str = "stop"
    raw: dict[str, Any] = field(default_factory=dict)
    artifact_version: str | None = None


@dataclass
class ProviderStreamEvent:
    text: str
    index: int
    done: bool = False
    finish_reason: str | None = None


class ModelProvider(ABC):
    """Asynchronous provider contract.

    Implementations must enforce their own network/model timeouts and must not leak
    provider credentials in errors or telemetry labels.
    """

    provider_type: ModelProviderType
    default_model_id: str

    @abstractmethod
    async def generate(self, request: GenerateRequest) -> ProviderGenerationResult: ...

    @abstractmethod
    def stream(self, request: GenerateRequest) -> AsyncIterator[ProviderStreamEvent]: ...

    @abstractmethod
    async def health(self) -> dict[str, str]: ...

    @abstractmethod
    def capabilities(self) -> list[TaskType]: ...

    @abstractmethod
    async def close(self) -> None: ...
