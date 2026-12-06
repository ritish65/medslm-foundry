"""Public serving API contracts."""

from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from medslm_foundry.schemas.common import (
    EvidencePassage,
    GenerationUsage,
    ModelIdentity,
    SafetyAssessment,
    StrictModel,
    TaskType,
)


class GenerationParameters(StrictModel):
    max_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = None
    stop: list[str] = Field(default_factory=list, max_length=8)


class GenerateRequest(StrictModel):
    prompt: str = Field(min_length=1, max_length=64_000)
    context: list[EvidencePassage] = Field(default_factory=list, max_length=64)
    task_type: TaskType = TaskType.FREE_GENERATION
    model_id: str | None = None
    parameters: GenerationParameters = Field(default_factory=GenerationParameters)
    require_citations: bool = False

    @model_validator(mode="after")
    def validate_context_size(self) -> GenerateRequest:
        total_chars = sum(len(passage.text) for passage in self.context)
        if total_chars > 256_000:
            raise ValueError("combined context exceeds 256000 characters")
        return self


class StructuredTaskRequest(StrictModel):
    input_text: str = Field(min_length=1, max_length=64_000)
    context: list[EvidencePassage] = Field(default_factory=list, max_length=64)
    model_id: str | None = None
    parameters: GenerationParameters = Field(default_factory=GenerationParameters)


class DrugLabelQARequest(StrictModel):
    question: str = Field(min_length=1, max_length=8_000)
    label_sections: list[EvidencePassage] = Field(min_length=1, max_length=32)
    model_id: str | None = None
    parameters: GenerationParameters = Field(default_factory=GenerationParameters)


class GenerationResponse(StrictModel):
    text: str
    task_type: TaskType = TaskType.FREE_GENERATION
    structured_output: dict[str, Any] | None = None
    model: ModelIdentity
    usage: GenerationUsage
    latency_ms: float = Field(ge=0.0)
    safety: SafetyAssessment
    request_id: str | None = None
    warnings: list[str] = Field(default_factory=list)


class StructuredTaskResponse(StrictModel):
    task_type: TaskType
    output: dict[str, Any]
    model: ModelIdentity
    usage: GenerationUsage
    latency_ms: float = Field(ge=0.0)
    safety: SafetyAssessment
    request_id: str | None = None
    warnings: list[str] = Field(default_factory=list)


class ModelInfo(StrictModel):
    model: ModelIdentity
    loaded: bool
    artifact_version: str | None = None
    quantization: str | None = None
    context_length: int | None = None
    capabilities: list[TaskType] = Field(default_factory=list)
    license: str | None = None
    safety_limitations: list[str] = Field(default_factory=list)


class HealthResponse(StrictModel):
    status: str
    version: str
    environment: str
    checks: dict[str, str] = Field(default_factory=dict)


class StreamTokenEvent(StrictModel):
    type: str = "token"
    text: str
    index: int = Field(ge=0)


class StreamCompleteEvent(StrictModel):
    type: str = "complete"
    response: GenerationResponse


class ErrorPayload(StrictModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(StrictModel):
    error: ErrorPayload
    request_id: str | None = None
