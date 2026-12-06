"""Task formatting for supervised instruction datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from medslm_foundry.schemas.common import TaskType
from medslm_foundry.schemas.datasets import DatasetRecord, InstructionExample
from medslm_foundry.schemas.tasks import validate_task_output

TASK_INSTRUCTIONS: dict[TaskType, str] = {
    TaskType.PICO_EXTRACTION: (
        "Extract the population, intervention, comparator, outcomes, and study design from the biomedical text. "
        "Return only JSON matching the requested schema. Use null when the text does not state a field."
    ),
    TaskType.BIOMEDICAL_SUMMARIZATION: (
        "Summarize the biomedical evidence concisely and cautiously. Every factual key point must cite supplied evidence. "
        "Return only schema-valid JSON."
    ),
    TaskType.DRUG_LABEL_QA: (
        "Answer the question using only the supplied drug-label sections. If the label does not answer the question, "
        "mark it unanswerable rather than inferring. Return only schema-valid JSON."
    ),
    TaskType.CLINICAL_NOTE_STRUCTURING: (
        "Structure the synthetic clinical note into sections, problems, medications, follow-ups, and uncertainties. "
        "Do not infer facts not present in the note. Return only schema-valid JSON."
    ),
    TaskType.TRIAL_ELIGIBILITY_EXTRACTION: (
        "Extract inclusion and exclusion criteria from the clinical-trial eligibility text, preserving numeric and temporal constraints. "
        "Return only schema-valid JSON."
    ),
    TaskType.EVIDENCE_RESPONSE: (
        "Answer using only the supplied evidence. Use cautious uncertainty language and citations. "
        "Do not provide diagnosis, dosing, or patient-specific treatment advice. Return only schema-valid JSON."
    ),
}


@dataclass
class FormattingResult:
    examples: list[InstructionExample] = field(default_factory=list)
    skipped_record_ids: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)


def format_record(record: DatasetRecord) -> InstructionExample:
    if record.task_type is None:
        raise ValueError("record does not declare task_type")
    if record.task_type not in TASK_INSTRUCTIONS:
        raise ValueError(f"no instruction template registered for {record.task_type}")
    expected = record.metadata.get("expected_output")
    if not isinstance(expected, dict):
        raise ValueError("record metadata must contain expected_output object")
    validated = validate_task_output(record.task_type, expected)
    return InstructionExample(
        id=f"{record.id}-sft",
        task_type=record.task_type,
        instruction=TASK_INSTRUCTIONS[record.task_type],
        input=record.text,
        output=validated.model_dump(mode="json"),
        source_record_id=record.id,
        metadata={
            "license": record.license,
            "synthetic": record.synthetic,
            "split": record.split.value if record.split else None,
        },
    )


def format_records(records: list[DatasetRecord]) -> FormattingResult:
    result = FormattingResult()
    for record in records:
        try:
            result.examples.append(format_record(record))
        except ValueError as exc:
            result.skipped_record_ids.append(record.id)
            result.errors[record.id] = str(exc)
    return result


def render_chat_messages(example: InstructionExample) -> list[dict[str, str]]:
    """Render an instruction example in a provider-neutral chat format."""

    return [
        {
            "role": "system",
            "content": "You are a careful biomedical information extraction and evidence-synthesis model.",
        },
        {"role": "user", "content": f"{example.instruction}\n\nInput:\n{example.input}"},
        {"role": "assistant", "content": json.dumps(example.output, ensure_ascii=False, sort_keys=True)},
    ]
