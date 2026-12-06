"""Teacher-generation and distillation-data filtering utilities."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from medslm_foundry.core.utils import stable_id, utcnow_iso
from medslm_foundry.schemas.common import StrictModel, TaskType
from medslm_foundry.schemas.tasks import validate_task_output


class TeacherExample(StrictModel):
    id: str
    task_type: TaskType
    input_text: str
    teacher_output: dict[str, Any]
    teacher_model: str
    teacher_version: str | None = None
    generated_at: str = Field(default_factory=utcnow_iso)
    provenance: dict[str, Any] = Field(default_factory=dict)
    accepted: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)


def filter_teacher_output(
    *,
    task_type: TaskType,
    input_text: str,
    teacher_output: dict[str, Any],
    teacher_model: str,
    teacher_version: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> TeacherExample:
    """Apply minimum grounding/format/provenance checks before distillation.

    This function cannot prove biomedical truth. It rejects malformed output, missing
    citations when the schema expects them, overconfident unanswerable responses, and
    missing teacher provenance. Accepted examples still require sampling for human review.
    """

    reasons: list[str] = []
    try:
        validated = validate_task_output(task_type, teacher_output)
        payload = validated.model_dump(mode="json")
    except Exception as exc:
        payload = teacher_output
        reasons.append(f"schema_invalid:{exc.__class__.__name__}")

    if (
        "citations" in payload
        and isinstance(payload.get("citations"), list)
        and payload.get("answerability") == "answerable"
        and not payload["citations"]
    ):
        reasons.append("answerable_without_citations")
    confidence = payload.get("confidence")
    if isinstance(confidence, int | float) and confidence > 0.98:
        reasons.append("suspiciously_high_confidence")
    if (
        payload.get("answerability") == "unanswerable"
        and isinstance(confidence, int | float)
        and confidence > 0.95
    ):
        reasons.append("overconfident_unanswerable")
    if provenance is None or not provenance.get("prompt_version"):
        reasons.append("missing_prompt_provenance")

    return TeacherExample(
        id=stable_id(task_type, input_text, teacher_output, teacher_model, length=20),
        task_type=task_type,
        input_text=input_text,
        teacher_output=payload,
        teacher_model=teacher_model,
        teacher_version=teacher_version,
        provenance=provenance or {},
        accepted=not reasons,
        rejection_reasons=reasons,
    )
