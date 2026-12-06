import json

from medslm_foundry.core.utils import read_jsonl, write_jsonl
from medslm_foundry.data_pipeline.dedup import deduplicate_records, exact_deduplicate, near_duplicate_groups
from medslm_foundry.data_pipeline.normalize import canonicalize_for_matching, normalize_text
from medslm_foundry.data_pipeline.phi import phi_category_counts, redact_phi, scan_phi
from medslm_foundry.data_pipeline.pipeline import build_dataset
from medslm_foundry.data_pipeline.quality import QualityFilter
from medslm_foundry.schemas.datasets import (
    DatasetBuildConfig,
    DatasetRecord,
    DatasetSourceConfig,
    NearDuplicateConfig,
    QualityFilterConfig,
    SplitConfig,
)


def test_normalize_text_strips_html_controls_and_boilerplate():
    text = "Copyright 2024\n<p>Randomized&nbsp;trial</p>\x00\n\n\nResults were positive."
    normalized, stats = normalize_text(text)
    assert "Copyright" not in normalized
    assert "<p>" not in normalized
    assert "\x00" not in normalized
    assert "Randomized trial" in normalized.replace(" ", " ")
    assert stats["control_characters_removed"] == 1
    assert canonicalize_for_matching("HbA1c: 7.0%!") == "hba1c 7 0"


def test_phi_scan_redacts_common_identifiers_and_overlaps_once():
    text = "Patient MRN: ABC12345, email jane@example.org, phone 555-123-4567, DOB 01/02/1980."
    result = redact_phi(text)
    categories = phi_category_counts(result.findings)
    assert result.detected
    assert "[EMAIL]" in result.redacted_text
    assert "[PHONE]" in result.redacted_text
    assert "jane@example.org" not in result.redacted_text
    assert categories["email"] == 1
    assert categories["phone"] == 1
    assert scan_phi("no identifiers in this synthetic sentence") == []


def test_quality_filter_explains_rejections():
    quality = QualityFilter(QualityFilterConfig(min_chars=50, min_words=5))
    bad = quality.evaluate("bad bad bad")
    assert not bad.passed
    assert any(reason.startswith("too_short_chars") for reason in bad.reasons)
    assert any(reason.startswith("excessive_repetition") for reason in bad.reasons)
    good = quality.evaluate(
        "This randomized clinical study reports treatment outcomes and adverse events in adult participants over twelve weeks."
    )
    assert good.passed


def _record(record_id: str, text: str, score: float = 1.0) -> DatasetRecord:
    return DatasetRecord(id=record_id, source="unit", text=text, license="CC0", quality_score=score)


def test_exact_deduplication_keeps_highest_quality_record():
    duplicate_text = "This randomized clinical trial reports clinically meaningful efficacy and safety outcomes for adults."
    records = [
        _record("low", duplicate_text, 0.5),
        _record("high", duplicate_text, 1.0),
        _record(
            "other", "A distinct observational study reports separate outcomes in a different population."
        ),
    ]
    result = exact_deduplicate(records)
    assert result.removed_count == 1
    assert {record.id for record in result.kept} == {"high", "other"}
    assert result.duplicate_groups[0].duplicate_ids == ["low"]


def test_near_duplicate_detection_uses_exact_jaccard_verification():
    base = " ".join(
        ["adult patients received metformin and clinicians measured glucose outcomes every week"] * 3
    )
    near = base + " in a multicenter clinic network"
    unrelated = "Pediatric vaccination scheduling and parental counseling were analyzed in a separate cohort."
    records = [_record("base", base), _record("near", near), _record("other", unrelated)]
    groups = near_duplicate_groups(
        records, NearDuplicateConfig(shingle_size=3, num_permutations=32, band_size=4, jaccard_threshold=0.65)
    )
    assert groups
    assert set(groups[0].duplicate_ids + [groups[0].canonical_id]) == {"base", "near"}

    exact, near_result = deduplicate_records(
        records, NearDuplicateConfig(shingle_size=3, num_permutations=32, band_size=4, jaccard_threshold=0.65)
    )
    assert exact.removed_count == 0
    assert near_result.removed_count == 1
    assert "other" in {record.id for record in near_result.kept}


def test_build_dataset_end_to_end_manifest_and_artifacts(tmp_path):
    source_path = tmp_path / "source.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    rows = []
    for index in range(6):
        rows.append(
            {
                "id": f"doc-{index}",
                "text": (
                    f"Synthetic clinical evidence document {index}. Adults in a randomized study received a defined intervention. "
                    "Clinicians measured symptoms, laboratory values, adverse events, and patient reported outcomes over twelve weeks."
                ),
                "license": "CC0",
                "synthetic": True,
                "task_type": "pico_extraction",
            }
        )
    rows.append(rows[0].copy() | {"id": "duplicate"})
    rows.append(
        {
            "id": "phi-doc",
            "text": "Synthetic note for Jane at jane@example.org. The randomized study report includes treatment outcomes and adverse events in adults over twelve weeks.",
            "license": "CC0",
            "synthetic": True,
        }
    )
    write_jsonl(source_path, rows)
    write_jsonl(
        eval_path, [{"input_text": "Completely unrelated frozen evaluation input requiring no overlap."}]
    )
    output_dir = tmp_path / "datasets"
    config = DatasetBuildConfig(
        dataset_name="unit-dataset",
        dataset_version="v1",
        output_dir=output_dir,
        sources=[
            DatasetSourceConfig(
                name="unit", type="jsonl", path=source_path, license_name="CC0", synthetic=True
            )
        ],
        quality=QualityFilterConfig(min_chars=20, min_words=5),
        split=SplitConfig(train_fraction=0.67, validation_fraction=0.17, test_fraction=0.16),
        eval_paths=[eval_path],
    )
    manifest = build_dataset(config)
    dataset_dir = output_dir / "unit-dataset" / "v1"
    assert manifest.quality_report.exact_duplicates_removed == 1
    assert manifest.quality_report.phi_detections >= 1
    assert manifest.synthetic_data_included
    assert not manifest.restricted_data_included
    assert (
        sum(value for key, value in manifest.record_counts.items() if key in {"train", "validation", "test"})
        == manifest.quality_report.output_records
    )
    assert (dataset_dir / "manifest.json").exists()
    assert (dataset_dir / "dataset_card.md").exists()
    assert read_jsonl(dataset_dir / "train.jsonl")
    serialized = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert serialized["train_hash"] == manifest.train_hash
