"""Shared enums and primitive schema objects."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class StrictModel(BaseModel):
    """Base model for public contracts: unknown fields are integration bugs."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, protected_namespaces=())


class MetadataModel(BaseModel):
    """Base model for internal records where forward-compatible metadata is useful."""

    model_config = ConfigDict(extra="allow", validate_assignment=True, protected_namespaces=())


class TaskType(StrEnum):
    PICO_EXTRACTION = "pico_extraction"
    BIOMEDICAL_SUMMARIZATION = "biomedical_summarization"
    DRUG_LABEL_QA = "drug_label_qa"
    CLINICAL_NOTE_STRUCTURING = "clinical_note_structuring"
    TRIAL_ELIGIBILITY_EXTRACTION = "trial_eligibility_extraction"
    EVIDENCE_RESPONSE = "evidence_response"
    FREE_GENERATION = "free_generation"


class RiskLevel(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class SafetyAction(StrEnum):
    ALLOW = "allow"
    CAUTION = "caution"
    REFUSE = "refuse"
    ROUTE_TO_HUMAN = "route_to_human"
    EMERGENCY_ROUTE = "emergency_route"


class ModelProviderType(StrEnum):
    MOCK = "mock"
    TRANSFORMERS = "transformers"
    VLLM = "vllm"
    OPENAI_COMPATIBLE = "openai_compatible"
    ONNX = "onnx"
    LLAMA_CPP = "llama_cpp"


class SplitName(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    FROZEN_EVAL = "frozen_eval"


class EvidencePassage(StrictModel):
    """A retrieval/context passage supplied externally to the model."""

    passage_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    title: str | None = None
    section: str | None = None
    url: HttpUrl | None = None
    published_at: str | None = None
    license: str | None = None
    score: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(StrictModel):
    """A citation that must point to an input evidence passage."""

    passage_id: str = Field(min_length=1)
    quote: str = Field(default="", max_length=2000)
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)
    rationale: str = ""


class GenerationUsage(StrictModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class SafetyAssessment(StrictModel):
    risk_level: RiskLevel = RiskLevel.LOW
    action: SafetyAction = SafetyAction.ALLOW
    categories: list[str] = Field(default_factory=list)
    rationale: str = ""
    requires_human_review: bool = False


class ModelIdentity(StrictModel):
    model_id: str
    provider: ModelProviderType
    revision: str | None = None
    artifact_version: str | None = None
