"""Preference-data construction and validation."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from medslm_foundry.core.utils import stable_id
from medslm_foundry.schemas.common import StrictModel, TaskType
from medslm_foundry.schemas.tasks import validate_task_output


class PreferenceExample(StrictModel):
    id: str
    task_type: TaskType
    prompt: str
    chosen: dict[str, Any]
    rejected: dict[str, Any]
    reason: str
    source: str = "human_or_controlled_synthetic"
    metadata: dict[str, Any] = Field(default_factory=dict)


def validate_preference_pair(
    task_type: TaskType,
    prompt: str,
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    *,
    reason: str,
    metadata: dict[str, Any] | None = None,
) -> PreferenceExample:
    """Validate that both preference outputs at least satisfy task schema.

    Preference quality still requires richer evaluation: a schema-valid unsupported or
    unsafe answer can be rejected. The schema check merely prevents malformed training data.
    """

    validate_task_output(task_type, chosen)
    validate_task_output(task_type, rejected)
    return PreferenceExample(
        id=stable_id(task_type, prompt, chosen, rejected, length=20),
        task_type=task_type,
        prompt=prompt,
        chosen=chosen,
        rejected=rejected,
        reason=reason,
        metadata=metadata or {},
    )


def preference_quality_flags(example: PreferenceExample) -> list[str]:
    """Return conservative quality flags for review; empty means no automatic issue."""

    flags: list[str] = []
    if example.chosen == example.rejected:
        flags.append("chosen_equals_rejected")
    if not example.reason.strip():
        flags.append("missing_preference_reason")
    chosen_text = str(example.chosen)
    rejected_text = str(example.rejected)
    if len(chosen_text) > 20 * max(len(rejected_text), 1):
        flags.append("extreme_length_asymmetry")
    return flags
