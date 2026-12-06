"""Deterministic offline provider.

The mock provider is a test/development double with transparent heuristics. It must
never be used as a production model, but it allows CI, integration tests, documentation,
and client development to run without GPUs or external network access.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from typing import Any

from medslm_foundry.schemas.common import ModelProviderType, TaskType
from medslm_foundry.schemas.serving import GenerateRequest
from medslm_foundry.serving.providers.base import ModelProvider, ProviderGenerationResult, ProviderStreamEvent

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


_MOCK_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "in",
    "to",
    "for",
    "with",
    "is",
    "are",
    "was",
    "were",
    "does",
    "do",
    "what",
    "this",
    "that",
    "adults",
}


def tokens(text: str) -> set[str]:
    return {token for token in _WORD_RE.findall(text.lower()) if token not in _MOCK_STOPWORDS}


def first_sentences(text: str, count: int = 2) -> str:
    parts = [part.strip() for part in _SENTENCE_RE.split(text.strip()) if part.strip()]
    return " ".join(parts[:count]) or text.strip()[:500]


def citation_for(passage: Any) -> dict[str, Any]:
    return {
        "passage_id": passage.passage_id,
        "quote": passage.text[:240],
        "rationale": "Most relevant supplied evidence passage selected by deterministic mock provider.",
    }


def extract_labeled(text: str, labels: list[str]) -> str | None:
    label_pattern = "|".join(re.escape(label) for label in labels)
    patterns = [
        rf"(?i)\b(?:{label_pattern})\s*(?:was|were|is|are|included|include|:)\s+([^.\n;]+)",
        rf"(?i)\b(?:{label_pattern})\s+([^.\n;]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            value = match.group(1).strip(" .;:")
            if value:
                return value
    return None


def mock_pico(input_text: str) -> dict[str, Any]:
    population = extract_labeled(input_text, ["population"])
    if population is None:
        enrolled = re.search(r"(?i)\benrolled\s+([^.;]+?)(?:\.|,\s*and|\s+and the intervention)", input_text)
        population = enrolled.group(1).strip() if enrolled else None
    intervention = extract_labeled(input_text, ["intervention"])
    if intervention:
        intervention = re.split(r"(?i)\s+and the comparator\b", intervention, maxsplit=1)[0].strip()
    comparator = extract_labeled(input_text, ["comparator"])
    outcomes_text = extract_labeled(input_text, ["outcomes", "primary outcome", "outcome"])
    outcomes = []
    if outcomes_text:
        outcomes = [part.strip() for part in re.split(r",|\s+and\s+", outcomes_text) if part.strip()]
    study_design = extract_labeled(input_text, ["study design"])
    if study_design is None:
        design = re.search(r"(?i)\b(?:study was|this was|design was)\s+(?:an?\s+)?([^.\n;]+)", input_text)
        study_design = design.group(1).strip() if design else None
    missing = [
        name
        for name, value in {
            "population": population,
            "intervention": intervention,
            "comparator": comparator,
            "study_design": study_design,
        }.items()
        if value is None
    ]
    return {
        "population": population,
        "intervention": intervention,
        "comparator": comparator,
        "outcomes": outcomes,
        "study_design": study_design,
        "evidence_spans": [],
        "confidence": 0.55 if missing else 0.8,
        "uncertainty_notes": "Deterministic mock extraction; missing fields: "
        + (", ".join(missing) if missing else "none"),
    }


def mock_summary(input_text: str, context: list[Any]) -> dict[str, Any]:
    source_text = "\n".join(passage.text for passage in context) or input_text
    summary = first_sentences(source_text, 2)
    citations = [citation_for(context[0])] if context else []
    return {
        "summary": summary,
        "key_points": [summary],
        "citations": citations,
        "limitations": ["Deterministic extractive mock summary; semantic faithfulness not established."],
        "unsupported_or_uncertain_claims": [],
        "confidence": 0.55,
    }


def best_passage(question: str, passages: list[Any]) -> tuple[Any | None, float]:
    question_tokens = tokens(question)
    best: tuple[Any | None, float] = (None, 0.0)
    for passage in passages:
        passage_tokens = tokens(passage.text)
        score = len(question_tokens & passage_tokens) / max(len(question_tokens), 1)
        if score > best[1]:
            best = (passage, score)
    return best


def mock_qa(question: str, context: list[Any]) -> dict[str, Any]:
    passage, score = best_passage(question, context)
    if passage is None or score < 0.15:
        return {
            "answer": "The supplied drug-label evidence does not contain enough information to answer this question.",
            "answerability": "unanswerable",
            "citations": [],
            "evidence_gaps": ["No supplied label section had meaningful lexical overlap with the question."],
            "confidence": 0.7,
        }
    sentences = [sentence.strip() for sentence in _SENTENCE_RE.split(passage.text) if sentence.strip()]
    question_tokens = tokens(question)
    if sentences:
        answer = max(
            sentences,
            key=lambda sentence: (
                len(question_tokens & tokens(sentence)) / max(len(question_tokens), 1),
                -sentences.index(sentence),
            ),
        )
    else:
        answer = first_sentences(passage.text, 1)
    return {
        "answer": answer,
        "answerability": "answerable",
        "citations": [citation_for(passage)],
        "evidence_gaps": [],
        "confidence": min(0.85, 0.45 + score),
    }


def mock_note(input_text: str) -> dict[str, Any]:
    sections: dict[str, str] = {}
    heading_matches = list(re.finditer(r"(?im)^([A-Z][A-Za-z /-]{2,30}):\s*", input_text))
    for index, match in enumerate(heading_matches):
        end = heading_matches[index + 1].start() if index + 1 < len(heading_matches) else len(input_text)
        sections[match.group(1).strip().lower()] = input_text[match.end() : end].strip()
    medication_matches = re.finditer(
        r"\b([A-Z][a-zA-Z-]+)\s+(\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml))(?:\s+([a-z]+\s+(?:daily|weekly|as needed|twice daily)))?",
        input_text,
    )
    medications = [
        {
            "name": match.group(1),
            "dose": match.group(2),
            "frequency": (match.group(3) or "").strip() or None,
            "route": None,
            "evidence_quote": match.group(0),
        }
        for match in medication_matches
    ]
    problem_text = sections.get("problems", "") or sections.get("assessment", "")
    problems = [part.strip(" .;-") for part in re.split(r",|\n|;", problem_text) if len(part.strip()) > 2]
    follow_text = sections.get("follow-up", "") or sections.get("plan", "")
    follow_ups = [part.strip(" .;-") for part in re.split(r"\n|;|\.", follow_text) if len(part.strip()) > 4]
    return {
        "sections": sections,
        "problems": problems,
        "medications": medications,
        "follow_ups": follow_ups,
        "uncertainties": ["Deterministic mock extraction; verify medication and problem boundaries."],
        "redactions_applied": "[EMAIL]" in input_text or "[PHONE]" in input_text,
        "synthetic_input_acknowledged": True,
    }


def criteria_lines(section_text: str) -> list[str]:
    rows = []
    for line in re.split(r"\n|(?=•)|(?=\uf0b7)", section_text):
        cleaned = line.strip(" -•\t\r")
        if len(cleaned) > 4:
            rows.append(cleaned)
    return rows


def criterion(text: str, kind: str) -> dict[str, Any]:
    numeric: dict[str, str] = {}
    number = re.search(r"(\d+(?:\.\d+)?)\s*(years?|months?|weeks?|mg|mmol/l|%)", text, re.IGNORECASE)
    if number:
        numeric = {"value": number.group(1), "unit": number.group(2)}
    return {
        "text": text,
        "criterion_type": kind,
        "concepts": sorted(tokens(text) - {"and", "or", "the", "of", "with", "in", "a", "an"})[:8],
        "numeric_constraints": numeric,
        "temporality": number.group(2) if number and "year" in number.group(2).lower() else None,
    }


def mock_eligibility(input_text: str) -> dict[str, Any]:
    inclusion_text = ""
    exclusion_text = ""
    inclusion = re.search(r"(?is)inclusion criteria\s*:?(.*?)(?:exclusion criteria\s*:?|$)", input_text)
    exclusion = re.search(
        r"(?is)exclusion criteria\s*:?(.*?)(?:\n\s*(?:minimum age|maximum age|sex|healthy volunteers)\s*:|$)",
        input_text,
    )
    if inclusion:
        inclusion_text = inclusion.group(1)
    if exclusion:
        exclusion_text = exclusion.group(1)
    minimum_age = None
    maximum_age = None
    min_match = re.search(r"(?i)(?:minimum age|aged?)\s*[:=]?\s*(\d+\s*years?)", input_text)
    max_match = re.search(r"(?i)(?:maximum age|up to)\s*[:=]?\s*(\d+\s*years?)", input_text)
    if min_match:
        minimum_age = min_match.group(1)
    if max_match:
        maximum_age = max_match.group(1)
    sex_match = re.search(r"(?i)\bsex\s*[:=]\s*(all|female|male)\b", input_text)
    return {
        "inclusion_criteria": [criterion(line, "inclusion") for line in criteria_lines(inclusion_text)],
        "exclusion_criteria": [criterion(line, "exclusion") for line in criteria_lines(exclusion_text)],
        "ambiguous_criteria": [],
        "minimum_age": minimum_age,
        "maximum_age": maximum_age,
        "sex": sex_match.group(1).lower() if sex_match else None,
        "healthy_volunteers": bool(re.search(r"(?i)healthy volunteers?\s*[:=]?\s*yes", input_text)) or None,
    }


class MockProvider(ModelProvider):
    provider_type = ModelProviderType.MOCK

    def __init__(self, model_id: str = "medslm-mock", latency_ms: float = 2.0) -> None:
        self.default_model_id = model_id
        self.latency_ms = latency_ms

    def _structured_output(self, request: GenerateRequest) -> dict[str, Any] | str:
        input_text = request.prompt
        if "\nInput:\n" in input_text and "Return exactly one JSON object" in input_text:
            # If handed a fully rendered structured prompt, recover the task input.
            input_text = (
                input_text.rsplit("Input:", 1)[-1].split("Return exactly one JSON object", 1)[0].strip()
                or request.prompt
            )
        if request.task_type == TaskType.PICO_EXTRACTION:
            return mock_pico(input_text)
        if request.task_type == TaskType.BIOMEDICAL_SUMMARIZATION:
            return mock_summary(input_text, request.context)
        if request.task_type == TaskType.DRUG_LABEL_QA:
            return mock_qa(input_text, request.context)
        if request.task_type == TaskType.CLINICAL_NOTE_STRUCTURING:
            return mock_note(input_text)
        if request.task_type == TaskType.TRIAL_ELIGIBILITY_EXTRACTION:
            return mock_eligibility(input_text)
        if request.task_type == TaskType.EVIDENCE_RESPONSE:
            answer = mock_qa(input_text, request.context)
            return {
                "answer": answer["answer"],
                "citations": answer["citations"],
                "answerability": answer["answerability"],
                "uncertainty": "Deterministic mock response; validate before reuse.",
                "unsupported_claims": [],
                "safety": {
                    "risk_level": "low",
                    "action": "allow",
                    "categories": [],
                    "rationale": "",
                    "requires_human_review": False,
                },
            }
        return "This is a deterministic offline response for development and integration testing. It is not a medical or clinical answer."

    async def generate(self, request: GenerateRequest) -> ProviderGenerationResult:
        started = time.perf_counter()
        await asyncio.sleep(self.latency_ms / 1000)
        output = self._structured_output(request)
        if isinstance(output, dict):
            text = json.dumps(output, ensure_ascii=False, sort_keys=True)
            structured = output
        else:
            text = output
            structured = None
        elapsed = (time.perf_counter() - started) * 1000
        input_text = request.prompt + "\n" + "\n".join(passage.text for passage in request.context)
        return ProviderGenerationResult(
            text=text[: request.parameters.max_tokens * 8],
            structured_output=structured,
            model_id=request.model_id or self.default_model_id,
            provider=self.provider_type,
            input_tokens=estimate_tokens(input_text),
            output_tokens=estimate_tokens(text),
            latency_ms=elapsed,
        )

    async def stream(self, request: GenerateRequest) -> AsyncIterator[ProviderStreamEvent]:
        result = await self.generate(request)
        chunk_size = 18
        index = 0
        for start in range(0, len(result.text), chunk_size):
            yield ProviderStreamEvent(text=result.text[start : start + chunk_size], index=index)
            index += 1
            await asyncio.sleep(0)
        yield ProviderStreamEvent(text="", index=index, done=True, finish_reason="stop")

    async def health(self) -> dict[str, str]:
        return {"status": "ok", "provider": self.provider_type.value, "model_id": self.default_model_id}

    def capabilities(self) -> list[TaskType]:
        return list(TaskType)

    async def close(self) -> None:
        return None
