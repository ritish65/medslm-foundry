"""Train/evaluation decontamination."""

from __future__ import annotations

from medslm_foundry.core.utils import sha256_text
from medslm_foundry.data_pipeline.dedup import jaccard, shingles
from medslm_foundry.data_pipeline.normalize import canonicalize_for_matching
from medslm_foundry.schemas.datasets import (
    DatasetRecord,
    DecontaminationConfig,
    DecontaminationMatch,
    DecontaminationReport,
)


def _eval_identity(index: int, value: dict[str, object]) -> str:
    explicit = value.get("id")
    return str(explicit) if explicit else f"eval-{index}"


def extract_eval_texts(rows: list[dict[str, object]]) -> dict[str, str]:
    """Extract all text that must not leak into training from evaluation rows."""

    result: dict[str, str] = {}
    for index, row in enumerate(rows):
        eval_id = _eval_identity(index, row)
        parts: list[str] = []
        input_text = row.get("input_text") or row.get("input") or row.get("prompt")
        if isinstance(input_text, str):
            parts.append(input_text)
        context = row.get("context")
        if isinstance(context, list):
            for passage in context:
                if isinstance(passage, dict) and isinstance(passage.get("text"), str):
                    parts.append(str(passage["text"]))
        expected = row.get("expected")
        if isinstance(expected, dict):
            for key in ("answer", "summary", "text"):
                if isinstance(expected.get(key), str):
                    parts.append(str(expected[key]))
        if parts:
            result[eval_id] = "\n".join(parts)
    return result


def decontaminate_records(
    records: list[DatasetRecord],
    eval_texts: dict[str, str],
    config: DecontaminationConfig,
) -> tuple[list[DatasetRecord], DecontaminationReport]:
    """Remove or flag training records overlapping evaluation data.

    Exact and canonical normalized matching are always cheap. Shingle matching uses an
    inverted index to avoid all-pairs comparisons on non-overlapping records.
    """

    matches: list[DecontaminationMatch] = []
    contaminated_ids: set[str] = set()

    eval_exact: dict[str, str] = {}
    eval_normalized: dict[str, str] = {}
    eval_shingles: dict[str, frozenset[str]] = {}
    inverted_index: dict[str, set[str]] = {}

    for eval_id, text in eval_texts.items():
        eval_exact[sha256_text(text)] = eval_id
        eval_normalized[sha256_text(canonicalize_for_matching(text))] = eval_id
        shingle_set = shingles(text, config.shingle_size)
        eval_shingles[eval_id] = shingle_set
        for shingle in shingle_set:
            inverted_index.setdefault(shingle, set()).add(eval_id)

    for record in records:
        exact_eval_id = eval_exact.get(sha256_text(record.text)) if config.exact_match else None
        if exact_eval_id:
            matches.append(
                DecontaminationMatch(
                    train_record_id=record.id, eval_record_id=exact_eval_id, method="exact", score=1.0
                )
            )
            contaminated_ids.add(record.id)
            continue

        normalized_eval_id = (
            eval_normalized.get(sha256_text(canonicalize_for_matching(record.text)))
            if config.normalized_match
            else None
        )
        if normalized_eval_id:
            matches.append(
                DecontaminationMatch(
                    train_record_id=record.id,
                    eval_record_id=normalized_eval_id,
                    method="normalized",
                    score=1.0,
                )
            )
            contaminated_ids.add(record.id)
            continue

        record_shingles = shingles(record.text, config.shingle_size)
        candidate_ids: set[str] = set()
        for shingle in record_shingles:
            candidate_ids.update(inverted_index.get(shingle, set()))
        best: tuple[str, float] | None = None
        for eval_id in candidate_ids:
            score = jaccard(record_shingles, eval_shingles[eval_id])
            if score >= config.shingle_threshold and (best is None or score > best[1]):
                best = (eval_id, score)
        if best:
            matches.append(
                DecontaminationMatch(
                    train_record_id=record.id, eval_record_id=best[0], method="shingle", score=best[1]
                )
            )
            contaminated_ids.add(record.id)

    if config.remove_contaminated:
        cleaned = [record for record in records if record.id not in contaminated_ids]
    else:
        cleaned = list(records)
    report = DecontaminationReport(
        train_records_checked=len(records),
        eval_records_checked=len(eval_texts),
        matches=matches,
        removed_train_record_ids=sorted(contaminated_ids) if config.remove_contaminated else [],
        config=config,
    )
    return cleaned, report
