"""End-to-end reproducible dataset build pipeline."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from medslm_foundry.core.errors import DatasetError
from medslm_foundry.core.utils import (
    atomic_write_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    stable_id,
    write_jsonl,
)
from medslm_foundry.data_pipeline.decontaminate import decontaminate_records, extract_eval_texts
from medslm_foundry.data_pipeline.dedup import deduplicate_records
from medslm_foundry.data_pipeline.formatters import format_records
from medslm_foundry.data_pipeline.ingest import ingest_source
from medslm_foundry.data_pipeline.inventory import collect_licenses, render_dataset_card
from medslm_foundry.data_pipeline.normalize import normalize_text
from medslm_foundry.data_pipeline.phi import phi_category_counts, redact_phi
from medslm_foundry.data_pipeline.quality import QualityFilter
from medslm_foundry.data_pipeline.split import assign_splits
from medslm_foundry.schemas.common import SplitName, TaskType
from medslm_foundry.schemas.datasets import (
    DatasetBuildConfig,
    DatasetManifest,
    DatasetQualityReport,
    DatasetRecord,
    DatasetSourceConfig,
)


def _task_type_from_metadata(metadata: dict[str, Any]) -> TaskType | None:
    raw = metadata.get("task_type")
    if raw is None:
        return None
    try:
        return TaskType(str(raw))
    except ValueError as exc:
        raise DatasetError(f"invalid task_type in source metadata: {raw!r}") from exc


def _record_from_document(
    document: Any,
    source: DatasetSourceConfig,
    normalized_text: str,
    quality_score: float,
    normalization_stats: dict[str, int],
    phi_counts: dict[str, int],
) -> DatasetRecord:
    metadata = dict(getattr(document, "metadata", {}) or {})
    metadata["normalization"] = normalization_stats
    metadata["phi_redaction_categories"] = phi_counts
    task_type = _task_type_from_metadata(metadata)
    return DatasetRecord(
        id=stable_id(source.name, document.id, length=20),
        source=source.source_name or source.name,
        source_document_id=document.id,
        text=normalized_text,
        license=document.license or source.license_name,
        task_type=task_type,
        synthetic=document.synthetic or source.synthetic,
        quality_score=quality_score,
        metadata=metadata,
    )


def _load_eval_rows(paths: list[Path]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in paths:
        rows.extend(read_jsonl(path))
    return rows


def build_dataset(config: DatasetBuildConfig) -> DatasetManifest:
    """Build a reproducible, license-aware dataset and write immutable artifacts.

    The output directory contains raw source snapshots, normalized split JSONL files,
    optional instruction-formatted examples, quality/decontamination reports, a machine
    manifest, and a human-readable dataset card.
    """

    quality_filter = QualityFilter(config.quality)
    output_dir = config.output_dir / config.dataset_name / config.dataset_version
    if output_dir.exists() and any(output_dir.iterdir()):
        raise DatasetError(
            "dataset artifact directory already exists and is immutable",
            details={
                "path": str(output_dir),
                "remediation": "increment dataset_version for corrections or rebuilds",
            },
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_documents: list[Any] = []
    license_pairs: list[tuple[str, str]] = []
    ingestion_errors: dict[str, str] = {}
    for source in config.sources:
        try:
            documents = ingest_source(source)
        except Exception as exc:
            ingestion_errors[source.name] = str(exc)
            continue
        raw_documents.extend((source, document) for document in documents)
        license_pairs.extend(
            [
                (source.source_name or source.name, document.license or source.license_name)
                for document in documents
            ]
        )

    if ingestion_errors and not raw_documents:
        raise DatasetError("all dataset sources failed", details=ingestion_errors)

    raw_snapshot_path = output_dir / "raw_snapshot.jsonl"
    write_jsonl(
        raw_snapshot_path,
        (
            {
                "source_config": source.name,
                **document.model_dump(mode="json"),
            }
            for source, document in raw_documents
        ),
    )
    source_snapshot_hash = sha256_file(raw_snapshot_path)

    records: list[DatasetRecord] = []
    rejection_reasons: Counter[str] = Counter()
    per_source_counts: Counter[str] = Counter()
    phi_counts_total: Counter[str] = Counter()
    rejected = 0

    for source, document in raw_documents:
        normalized, normalization_stats = normalize_text(
            document.text, remove_boilerplate=config.quality.remove_boilerplate
        )
        phi_scan = redact_phi(normalized)
        normalized = phi_scan.redacted_text
        categories = phi_category_counts(phi_scan.findings)
        phi_counts_total.update(categories)
        decision = quality_filter.evaluate(normalized)
        if not decision.passed:
            rejected += 1
            for reason in decision.reasons:
                rejection_reasons[reason.split(":", 1)[0]] += 1
            continue
        try:
            record = _record_from_document(
                document,
                source,
                normalized,
                decision.score or 1.0,
                normalization_stats,
                categories,
            )
        except DatasetError as exc:
            rejected += 1
            rejection_reasons[exc.message.split(":", 1)[0]] += 1
            continue
        records.append(record)
        per_source_counts[record.source] += 1

    exact_result, near_result = deduplicate_records(records, config.near_duplicate)
    deduplicated = near_result.kept

    eval_rows = _load_eval_rows(config.eval_paths)
    eval_texts = extract_eval_texts(eval_rows)
    decontaminated, decontamination_report = decontaminate_records(
        deduplicated, eval_texts, config.decontamination
    )

    splits = assign_splits(decontaminated, config.split)
    split_paths: dict[SplitName, Path] = {}
    split_hashes: dict[SplitName, str] = {}
    for split in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST):
        path = output_dir / f"{split.value}.jsonl"
        write_jsonl(path, (record.model_dump(mode="json") for record in splits[split]))
        split_paths[split] = path
        split_hashes[split] = sha256_file(path)

    instruction_counts: dict[str, int] = {}
    formatting_errors: dict[str, str] = {}
    for split in (SplitName.TRAIN, SplitName.VALIDATION, SplitName.TEST):
        formatted = format_records(splits[split])
        formatting_errors.update(formatted.errors)
        instruction_path = output_dir / f"instructions_{split.value}.jsonl"
        count = write_jsonl(
            instruction_path, (example.model_dump(mode="json") for example in formatted.examples)
        )
        instruction_counts[split.value] = count

    quality_report = DatasetQualityReport(
        input_records=len(raw_documents),
        output_records=len(decontaminated),
        rejected_records=rejected,
        exact_duplicates_removed=exact_result.removed_count,
        near_duplicates_removed=near_result.removed_count,
        phi_detections=sum(phi_counts_total.values()),
        rejection_reasons=dict(rejection_reasons),
        per_source_counts=dict(per_source_counts),
    )

    artifact_paths = {
        "raw_snapshot": str(raw_snapshot_path),
        "train": str(split_paths[SplitName.TRAIN]),
        "validation": str(split_paths[SplitName.VALIDATION]),
        "test": str(split_paths[SplitName.TEST]),
        "instructions_train": str(output_dir / "instructions_train.jsonl"),
        "instructions_validation": str(output_dir / "instructions_validation.jsonl"),
        "instructions_test": str(output_dir / "instructions_test.jsonl"),
    }
    config_hash = sha256_json(config.model_dump(mode="json"))
    manifest = DatasetManifest(
        dataset_name=config.dataset_name,
        dataset_version=config.dataset_version,
        source_snapshot=source_snapshot_hash,
        preprocessing_version=config.preprocessing_version,
        config_hash=config_hash,
        train_hash=split_hashes[SplitName.TRAIN],
        validation_hash=split_hashes[SplitName.VALIDATION],
        test_hash=split_hashes[SplitName.TEST],
        record_counts={split.value: len(splits[split]) for split in splits}
        | {f"instructions_{key}": value for key, value in instruction_counts.items()},
        licenses=collect_licenses(license_pairs),
        quality_report=quality_report,
        decontamination_report=decontamination_report,
        artifact_paths=artifact_paths,
        synthetic_data_included=any(
            document.synthetic or source.synthetic for source, document in raw_documents
        ),
        restricted_data_included=False,
        notes=(
            "Formatting skipped records without validated expected_output metadata. "
            f"Skipped/invalid labels: {len(formatting_errors)}. Ingestion errors: {ingestion_errors or 'none'}."
        ),
    )

    atomic_write_json(output_dir / "quality_report.json", quality_report.model_dump(mode="json"))
    atomic_write_json(
        output_dir / "decontamination_report.json", decontamination_report.model_dump(mode="json")
    )
    atomic_write_json(output_dir / "manifest.json", manifest.model_dump(mode="json"))
    (output_dir / "dataset_card.md").write_text(render_dataset_card(manifest), encoding="utf-8", newline="\n")
    return manifest
