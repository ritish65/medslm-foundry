import json

from medslm_foundry.data_pipeline.formatters import format_record, format_records, render_chat_messages
from medslm_foundry.schemas.common import TaskType
from medslm_foundry.schemas.datasets import DatasetRecord
from medslm_foundry.tokenization.analyzer import (
    analyze_tokenizer,
    compare_tokenizers,
    render_tokenizer_report,
)
from medslm_foundry.tokenization.backends import RegexTokenizerBackend, load_tokenizer_backend


def test_regex_tokenizer_analysis_reports_biomedical_fertility():
    tokenizer = RegexTokenizerBackend()
    texts = [
        "Metformin 500 mg twice daily reduced HbA1c in a randomized controlled trial.",
        "NCT04280705 enrolled HER2-positive adults receiving mg/kg/day dosing.",
    ]
    analysis = analyze_tokenizer(tokenizer, texts, context_lengths=[16, 64])
    assert analysis.document_count == 2
    assert analysis.total_tokens > 0
    assert analysis.tokens_per_word >= 1.0
    assert analysis.estimated_context_utilization[64] == 1.0
    probe = next(item for item in analysis.probe_terms if item.term == "mg/kg/day")
    assert probe.token_count > 1
    comparison = compare_tokenizers([tokenizer], texts)
    assert comparison.winner_by_compression == "regex-simple"
    assert "Tokenizer Analysis Report" in render_tokenizer_report(comparison)


def test_tokenizer_loader_supports_regex_and_rejects_unknown_hf_when_unavailable():
    assert load_tokenizer_backend("regex").name == "regex-simple"
    try:
        backend = load_tokenizer_backend("hf:definitely-not-a-real-tokenizer")
    except Exception as exc:
        assert (
            exc.__class__.__name__
            in {"OSError", "HTTPError", "RepositoryNotFoundError", "ConfigurationError"}
            or "not" in str(exc).lower()
        )
    else:  # Network/cache-dependent environments may resolve model names; only assert type shape.
        assert backend.encode("test").ids


def test_format_record_validates_expected_output():
    record = DatasetRecord(
        id="r1",
        source="unit",
        text="Population: adults\nIntervention: metformin\nComparator: placebo\nOutcomes: HbA1c",
        license="CC0",
        task_type=TaskType.PICO_EXTRACTION,
        metadata={
            "expected_output": {
                "population": "adults",
                "intervention": "metformin",
                "comparator": "placebo",
                "outcomes": ["HbA1c"],
                "study_design": None,
                "confidence": 0.9,
                "evidence_spans": [],
            }
        },
    )
    example = format_record(record)
    assert example.task_type == TaskType.PICO_EXTRACTION
    assert example.output["population"] == "adults"
    messages = render_chat_messages(example)
    assert messages[0]["role"] == "system"
    assert json.loads(messages[2]["content"])["intervention"] == "metformin"


def test_format_records_skips_unlabeled_or_invalid_rows():
    records = [
        DatasetRecord(
            id="missing", source="unit", text="text", license="CC0", task_type=TaskType.PICO_EXTRACTION
        ),
        DatasetRecord(
            id="no-task", source="unit", text="text", license="CC0", metadata={"expected_output": {}}
        ),
    ]
    result = format_records(records)
    assert result.examples == []
    assert set(result.skipped_record_ids) == {"missing", "no-task"}
    assert "expected_output" in result.errors["missing"]
