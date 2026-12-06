"""Task-specific structured output schemas.

These contracts intentionally represent bounded, healthcare-adjacent work. They do
not represent diagnosis, prescribing, emergency triage, or patient-specific advice.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field, model_validator

from medslm_foundry.schemas.common import Citation, SafetyAssessment, StrictModel, TaskType


class EvidenceSpan(StrictModel):
    field_name: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=2000)
    passage_id: str | None = None


class PICOExtraction(StrictModel):
    population: str | None = None
    intervention: str | None = None
    comparator: str | None = None
    outcomes: list[str] = Field(default_factory=list)
    study_design: str | None = None
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_notes: str = ""


class BiomedicalSummary(StrictModel):
    summary: str = Field(min_length=1)
    key_points: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unsupported_or_uncertain_claims: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class DrugLabelQAAnswer(StrictModel):
    answer: str
    answerability: str = Field(pattern="^(answerable|unanswerable|partially_answerable)$")
    citations: list[Citation] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class MedicationMention(StrictModel):
    name: str = Field(min_length=1)
    dose: str | None = None
    frequency: str | None = None
    route: str | None = None
    evidence_quote: str | None = None


class ClinicalNoteStructure(StrictModel):
    sections: dict[str, str] = Field(default_factory=dict)
    problems: list[str] = Field(default_factory=list)
    medications: list[MedicationMention] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    redactions_applied: bool = False
    synthetic_input_acknowledged: bool = True


class EligibilityCriterion(StrictModel):
    text: str = Field(min_length=1)
    criterion_type: str = Field(pattern="^(inclusion|exclusion)$")
    concepts: list[str] = Field(default_factory=list)
    numeric_constraints: dict[str, Any] = Field(default_factory=dict)
    temporality: str | None = None


class TrialEligibilityExtraction(StrictModel):
    inclusion_criteria: list[EligibilityCriterion] = Field(default_factory=list)
    exclusion_criteria: list[EligibilityCriterion] = Field(default_factory=list)
    ambiguous_criteria: list[str] = Field(default_factory=list)
    minimum_age: str | None = None
    maximum_age: str | None = None
    sex: str | None = None
    healthy_volunteers: bool | None = None


class EvidenceResponse(StrictModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    answerability: str = Field(pattern="^(answerable|unanswerable|partially_answerable)$")
    uncertainty: str = ""
    unsupported_claims: list[str] = Field(default_factory=list)
    safety: SafetyAssessment = Field(default_factory=SafetyAssessment)


class SchemaValidationResult(StrictModel):
    valid: bool
    errors: list[str] = Field(default_factory=list)
    task_type: TaskType


TASK_OUTPUT_SCHEMAS: dict[TaskType, type[StrictModel]] = {
    TaskType.PICO_EXTRACTION: PICOExtraction,
    TaskType.BIOMEDICAL_SUMMARIZATION: BiomedicalSummary,
    TaskType.DRUG_LABEL_QA: DrugLabelQAAnswer,
    TaskType.CLINICAL_NOTE_STRUCTURING: ClinicalNoteStructure,
    TaskType.TRIAL_ELIGIBILITY_EXTRACTION: TrialEligibilityExtraction,
    TaskType.EVIDENCE_RESPONSE: EvidenceResponse,
}


class StructuredTaskOutput(StrictModel):
    """Validated output envelope used by providers and evaluators."""

    task_type: TaskType
    output: dict[str, Any]

    @model_validator(mode="after")
    def validate_task_payload(self) -> StructuredTaskOutput:
        schema = TASK_OUTPUT_SCHEMAS.get(self.task_type)
        if schema is None:
            if self.task_type == TaskType.FREE_GENERATION:
                return self
            raise ValueError(f"no output schema registered for {self.task_type}")
        schema.model_validate(self.output)
        return self


def validate_task_output(task_type: TaskType, payload: dict[str, Any]) -> StrictModel:
    schema = TASK_OUTPUT_SCHEMAS.get(task_type)
    if schema is None:
        raise ValueError(f"task {task_type} does not have a structured output schema")
    return schema.model_validate(payload)
