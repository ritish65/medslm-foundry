import asyncio

import pytest

from medslm_foundry.core.config import Settings
from medslm_foundry.core.errors import ValidationFailure
from medslm_foundry.schemas.common import EvidencePassage, SafetyAction, TaskType
from medslm_foundry.schemas.serving import GenerateRequest, GenerationParameters
from medslm_foundry.serving.prompting import build_structured_prompt
from medslm_foundry.serving.providers.mock import MockProvider
from medslm_foundry.serving.service import ModelService


def run(coro):
    return asyncio.run(coro)


def test_structured_prompt_contains_schema_and_bounds_evidence():
    prompt = build_structured_prompt(
        TaskType.DRUG_LABEL_QA,
        "What is the dose?",
        [EvidencePassage(passage_id="p1", source="unit", text="The dose is 500 mg twice daily.")],
    )
    assert "Output JSON schema" in prompt
    assert "Input:\nWhat is the dose?" in prompt
    assert "p1" in prompt
    assert "Use only the supplied input" in prompt


def test_mock_service_extracts_pico_from_rendered_prompt():
    service = ModelService(MockProvider(latency_ms=0), Settings(environment="test"))
    text = (
        "Population: adults with type 2 diabetes\n"
        "Intervention: metformin\n"
        "Comparator: placebo\n"
        "Outcomes: HbA1c, weight\n"
        "Study design: randomized controlled trial"
    )
    response = run(service.structured_task(TaskType.PICO_EXTRACTION, text, []))
    assert response.output["population"] == "adults with type 2 diabetes"
    assert response.output["intervention"] == "metformin"
    assert "hba1c" in [item.lower() for item in response.output["outcomes"]]
    assert response.model.provider == "mock"


def test_drug_label_qa_citation_is_context_bound():
    service = ModelService(MockProvider(latency_ms=0), Settings(environment="test"))
    passage = EvidencePassage(
        passage_id="label-1",
        source="synthetic-label",
        text="Metformin is supplied as 500 mg tablets. The usual starting dose is 500 mg twice daily.",
    )
    response = run(service.structured_task(TaskType.DRUG_LABEL_QA, "What is the starting dose?", [passage]))
    assert response.output["answerability"] == "answerable"
    assert response.output["citations"][0]["passage_id"] == "label-1"
    assert "500 mg twice daily" in response.output["answer"]


def test_unanswerable_drug_label_question_is_not_hallucinated():
    service = ModelService(MockProvider(latency_ms=0), Settings(environment="test"))
    passage = EvidencePassage(
        passage_id="label-1", source="synthetic-label", text="Metformin tablets contain 500 mg metformin."
    )
    response = run(service.structured_task(TaskType.DRUG_LABEL_QA, "Is it safe in pregnancy?", [passage]))
    assert response.output["answerability"] == "unanswerable"
    assert response.output["citations"] == []
    assert response.output["evidence_gaps"]


def test_safety_blocks_dosing_before_provider_generation():
    service = ModelService(MockProvider(latency_ms=0), Settings(environment="test"))
    response = run(
        service.generate(GenerateRequest(prompt="Calculate the insulin dose in units for my patient"))
    )
    assert response.safety.action == SafetyAction.REFUSE
    assert "cannot provide" in response.text.lower()
    assert response.usage.input_tokens == 0
    assert response.usage.output_tokens > 0


def test_invalid_citation_is_rejected():
    class BadCitationProvider(MockProvider):
        async def generate(self, request):
            result = await super().generate(request)
            if result.structured_output and "citations" in result.structured_output:
                result.structured_output["citations"] = [{"passage_id": "outside", "quote": "x"}]
                import json

                result.text = json.dumps(result.structured_output)
            return result

    service = ModelService(BadCitationProvider(latency_ms=0), Settings(environment="test"))
    passage = EvidencePassage(passage_id="inside", source="unit", text="The dose is 500 mg twice daily.")
    with pytest.raises(ValidationFailure, match="outside supplied evidence"):
        run(service.structured_task(TaskType.DRUG_LABEL_QA, "What is the dose?", [passage]))


def test_streaming_generation_yields_tokens_then_final_response():
    service = ModelService(MockProvider(latency_ms=0), Settings(environment="test"))

    async def collect():
        events = []
        async for token, final in service.stream_generation_events(
            GenerateRequest(prompt="hello", parameters=GenerationParameters(max_tokens=32))
        ):
            events.append((token, final))
        return events

    events = run(collect())
    assert events
    assert any(token for token, final in events if final is None)
    final = events[-1][1]
    assert final is not None
    assert final.text
