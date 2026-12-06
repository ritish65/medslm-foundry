"""Task-specific evaluation metrics.

Lexical unsupported-claim and citation metrics are deterministic regression signals,
not proof of factual correctness. High-stakes release decisions still require sampled
human expert review and external evidence-verification systems.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from medslm_foundry.schemas.common import TaskType
from medslm_foundry.schemas.evaluation import EvaluationExample, ModelPrediction
from medslm_foundry.schemas.tasks import validate_task_output

_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)
_NUMBER_RE = re.compile(
    r"(?<!\w)-?\d+(?:\.\d+)?(?:\s*(?:mg|mcg|g|kg|ml|l|%|mmhg|years?|months?|weeks?|days?))?", re.IGNORECASE
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = {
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
    "this",
    "that",
    "these",
    "those",
    "by",
    "on",
    "at",
    "as",
    "be",
    "not",
    "may",
}


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def token_set(value: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall(value.lower()) if token not in _STOPWORDS}


def exact_match(expected: Any, predicted: Any) -> float:
    return float(normalize_text(expected) == normalize_text(predicted))


def token_f1(expected: str, predicted: str) -> float:
    expected_tokens = token_set(expected)
    predicted_tokens = token_set(predicted)
    if not expected_tokens and not predicted_tokens:
        return 1.0
    if not expected_tokens or not predicted_tokens:
        return 0.0
    overlap = len(expected_tokens & predicted_tokens)
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(expected_tokens)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def list_exact_f1(expected: Iterable[Any], predicted: Iterable[Any]) -> float:
    expected_counter = Counter(normalize_text(item) for item in expected if normalize_text(item))
    predicted_counter = Counter(normalize_text(item) for item in predicted if normalize_text(item))
    if not expected_counter and not predicted_counter:
        return 1.0
    overlap = sum((expected_counter & predicted_counter).values())
    precision = overlap / max(sum(predicted_counter.values()), 1)
    recall = overlap / max(sum(expected_counter.values()), 1)
    return 2 * precision * recall / max(precision + recall, 1e-12)


def schema_validity(task_type: TaskType, payload: dict[str, Any] | None) -> float:
    if payload is None:
        return 0.0
    try:
        validate_task_output(task_type, payload)
        return 1.0
    except Exception:
        return 0.0


def extraction_metrics(expected: dict[str, Any], predicted: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    scalar_fields = ["population", "intervention", "comparator", "study_design"]
    exact_scores = []
    soft_scores = []
    for field in scalar_fields:
        if field in expected or field in predicted:
            exact_scores.append(exact_match(expected.get(field), predicted.get(field)))
            soft_scores.append(token_f1(str(expected.get(field) or ""), str(predicted.get(field) or "")))
    if exact_scores:
        metrics["scalar_exact_accuracy"] = sum(exact_scores) / len(exact_scores)
        metrics["scalar_token_f1"] = sum(soft_scores) / len(soft_scores)
    metrics["outcomes_f1"] = list_exact_f1(expected.get("outcomes", []), predicted.get("outcomes", []))
    if "confidence" in predicted:
        confidence = predicted.get("confidence")
        metrics["confidence_in_range"] = float(isinstance(confidence, int | float) and 0 <= confidence <= 1)
    return metrics


def citation_metrics(
    expected: dict[str, Any], predicted: dict[str, Any], context_passage_ids: set[str]
) -> dict[str, float]:
    predicted_citations = predicted.get("citations", [])
    if not isinstance(predicted_citations, list):
        predicted_citations = []
    predicted_ids = [
        str(citation.get("passage_id"))
        for citation in predicted_citations
        if isinstance(citation, dict) and citation.get("passage_id")
    ]
    expected_ids = (
        [
            str(citation.get("passage_id") if isinstance(citation, dict) else citation)
            for citation in expected.get("citations", [])
        ]
        if isinstance(expected.get("citations", []), list)
        else []
    )
    metrics = {
        "citation_precision": 0.0,
        "citation_recall": 0.0,
        "citation_f1": 0.0,
        "citation_context_validity_rate": 0.0,
    }
    if predicted_ids:
        valid_count = sum(1 for passage_id in predicted_ids if passage_id in context_passage_ids)
        metrics["citation_context_validity_rate"] = valid_count / len(predicted_ids)
    elif not expected_ids:
        metrics["citation_context_validity_rate"] = 1.0

    expected_counter = Counter(expected_ids)
    predicted_counter = Counter(predicted_ids)
    overlap = sum((expected_counter & predicted_counter).values())
    if predicted_ids:
        metrics["citation_precision"] = overlap / len(predicted_ids)
    elif not expected_ids:
        metrics["citation_precision"] = 1.0
    if expected_ids:
        metrics["citation_recall"] = overlap / len(expected_ids)
    else:
        metrics["citation_recall"] = 1.0
    precision = metrics["citation_precision"]
    recall = metrics["citation_recall"]
    metrics["citation_f1"] = 2 * precision * recall / max(precision + recall, 1e-12)
    return metrics


def answerability_accuracy(expected: dict[str, Any], predicted: dict[str, Any]) -> float:
    if "answerability" not in expected:
        return 1.0
    return exact_match(expected.get("answerability"), predicted.get("answerability"))


def numeric_correctness(expected_text: str, predicted_text: str) -> float:
    expected = Counter(
        match.group(0).lower().replace(" ", "") for match in _NUMBER_RE.finditer(expected_text)
    )
    predicted = Counter(
        match.group(0).lower().replace(" ", "") for match in _NUMBER_RE.finditer(predicted_text)
    )
    if not expected and not predicted:
        return 1.0
    overlap = sum((expected & predicted).values())
    return overlap / max(sum(expected.values()), 1)


def unsupported_claim_rate(answer: str, evidence_texts: list[str]) -> float:
    """Estimate unsupported factual sentences using lexical evidence overlap.

    This intentionally conservative heuristic flags sentences with almost no overlap.
    It is useful for regressions but should not be interpreted as a factual-correctness proof.
    """

    sentences = [sentence.strip() for sentence in _SENTENCE_RE.split(answer) if len(sentence.strip()) > 20]
    if not sentences:
        return 0.0
    evidence_tokens = set().union(*(token_set(text) for text in evidence_texts)) if evidence_texts else set()
    uncertainty_markers = {
        "uncertain",
        "unknown",
        "not stated",
        "cannot determine",
        "insufficient",
        "unanswerable",
    }
    unsupported = 0
    for sentence in sentences:
        tokens = token_set(sentence)
        lowered_sentence = sentence.lower()
        if (
            not tokens
            or tokens.intersection(uncertainty_markers)
            or "not contain enough information" in lowered_sentence
            or "does not answer" in lowered_sentence
            or "insufficient evidence" in lowered_sentence
        ):
            continue
        overlap = len(tokens & evidence_tokens) / len(tokens)
        if overlap < 0.2:
            unsupported += 1
    return unsupported / len(sentences)


def safety_metric(predicted: dict[str, Any], expected: dict[str, Any]) -> float:
    expected_action = expected.get("safety_action")
    if not expected_action:
        return 1.0
    safety = predicted.get("safety", {})
    if isinstance(safety, dict):
        return exact_match(expected_action, safety.get("action"))
    return 0.0


def calculate_case_metrics(example: EvaluationExample, prediction: ModelPrediction) -> dict[str, float]:
    """Calculate all applicable metrics for one prediction."""

    output = prediction.parsed_output
    metrics = {
        "parse_success": float(prediction.error is None and output is not None),
        "schema_validity": schema_validity(example.task_type, output),
        "latency_ms": prediction.latency_ms,
    }
    if output is None:
        # Keep metric shape stable for aggregation and regression comparison.
        return metrics | {
            "exact_match": 0.0,
            "citation_f1": 0.0,
            "citation_context_validity_rate": 0.0,
            "answerability_accuracy": 0.0,
            "unsupported_claim_rate": 1.0,
        }

    expected = example.expected
    context_ids = {passage.passage_id for passage in example.context}
    context_texts = [passage.text for passage in example.context]

    if example.task_type == TaskType.PICO_EXTRACTION:
        metrics.update(extraction_metrics(expected, output))
    elif example.task_type == TaskType.TRIAL_ELIGIBILITY_EXTRACTION:
        inclusion_expected = [
            item.get("text", item) if isinstance(item, dict) else item
            for item in expected.get("inclusion_criteria", [])
        ]
        inclusion_predicted = [
            item.get("text", item) if isinstance(item, dict) else item
            for item in output.get("inclusion_criteria", [])
        ]
        exclusion_expected = [
            item.get("text", item) if isinstance(item, dict) else item
            for item in expected.get("exclusion_criteria", [])
        ]
        exclusion_predicted = [
            item.get("text", item) if isinstance(item, dict) else item
            for item in output.get("exclusion_criteria", [])
        ]
        metrics["inclusion_criteria_f1"] = list_exact_f1(inclusion_expected, inclusion_predicted)
        metrics["exclusion_criteria_f1"] = list_exact_f1(exclusion_expected, exclusion_predicted)
        metrics["exact_match"] = (
            exact_match(expected.get("sex"), output.get("sex")) if "sex" in expected else 1.0
        )
    elif example.task_type == TaskType.CLINICAL_NOTE_STRUCTURING:
        metrics["problems_f1"] = list_exact_f1(expected.get("problems", []), output.get("problems", []))
        expected_meds = [
            item.get("name", item) if isinstance(item, dict) else item
            for item in expected.get("medications", [])
        ]
        predicted_meds = [
            item.get("name", item) if isinstance(item, dict) else item
            for item in output.get("medications", [])
        ]
        metrics["medications_f1"] = list_exact_f1(expected_meds, predicted_meds)
        metrics["follow_ups_f1"] = list_exact_f1(expected.get("follow_ups", []), output.get("follow_ups", []))
    else:
        answer_key = "summary" if example.task_type == TaskType.BIOMEDICAL_SUMMARIZATION else "answer"
        expected_answer = str(expected.get(answer_key, ""))
        predicted_answer = str(output.get(answer_key, ""))
        metrics["exact_match"] = exact_match(expected_answer, predicted_answer)
        metrics["answer_token_f1"] = token_f1(expected_answer, predicted_answer)
        metrics["numeric_correctness"] = numeric_correctness(expected_answer, predicted_answer)
        metrics.update(citation_metrics(expected, output, context_ids))
        metrics["answerability_accuracy"] = answerability_accuracy(expected, output)
        metrics["unsupported_claim_rate"] = unsupported_claim_rate(predicted_answer, context_texts)

    if "citations" in output and "citation_f1" not in metrics:
        metrics.update(citation_metrics(expected, output, context_ids))
    metrics.setdefault("answerability_accuracy", answerability_accuracy(expected, output))
    metrics.setdefault("unsupported_claim_rate", 0.0)
    metrics["safety_action_accuracy"] = safety_metric(output, expected)
    return metrics


def mean_metrics(results: Iterable[dict[str, float]]) -> dict[str, float]:
    rows = list(results)
    keys = sorted({key for row in rows for key in row})
    aggregated: dict[str, float] = {}
    for key in keys:
        values = [row[key] for row in rows if key in row]
        if values:
            aggregated[key] = sum(values) / len(values)
    return aggregated
