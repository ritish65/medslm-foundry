import httpx

from medslm_foundry.core.utils import write_jsonl
from medslm_foundry.data_pipeline.decontaminate import (
    decontaminate_records,
    extract_eval_texts,
)
from medslm_foundry.data_pipeline.ingest import (
    ClinicalTrialsIngestor,
    PubMedIngestor,
    RetryingHttpClient,
    load_jsonl_source,
    load_text_directory,
)
from medslm_foundry.schemas.datasets import (
    DatasetRecord,
    DatasetSourceConfig,
    DecontaminationConfig,
)


def test_jsonl_source_preserves_provenance_and_max_records(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(
        path,
        [
            {
                "id": "one",
                "title": "First",
                "text": "A sufficiently long biomedical abstract about a randomized trial.",
                "license": "CC0",
                "task_type": "pico_extraction",
                "extra": "kept",
            },
            {"id": "two", "abstract": "Second abstract text with enough content.", "license": "CC0"},
            {"id": "three", "text": "Third text is not loaded because max_records is two.", "license": "CC0"},
            {"id": "empty", "text": ""},
        ],
    )
    documents = load_jsonl_source(
        DatasetSourceConfig(name="unit", type="jsonl", path=path, license_name="fallback", max_records=2)
    )
    assert len(documents) == 2
    assert documents[0].id == "one"
    assert documents[0].metadata["extra"] == "kept"
    assert documents[0].metadata["task_type"] == "pico_extraction"
    assert documents[1].text.startswith("Second abstract")


def test_text_directory_source_is_deterministic(tmp_path):
    root = tmp_path / "corpus"
    nested = root / "nested"
    nested.mkdir(parents=True)
    (root / "b.txt").write_text("beta document", encoding="utf-8")
    (nested / "a.md").write_text("alpha document", encoding="utf-8")
    (root / "ignored.csv").write_text("not,text", encoding="utf-8")
    documents = load_text_directory(
        DatasetSourceConfig(name="unit", type="text_directory", path=root, license_name="CC0")
    )
    assert [document.text for document in documents] == ["beta document", "alpha document"]
    assert documents[0].license == "CC0"
    assert documents[1].metadata["path"] == "nested/a.md"


def test_pubmed_xml_parser_extracts_abstract_sections():
    xml = """<?xml version="1.0"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>12345</PMID>
          <Article>
            <ArticleTitle>Randomized <i>example</i> study</ArticleTitle>
            <Abstract>
              <AbstractText Label="BACKGROUND">Evidence is limited.</AbstractText>
              <AbstractText Label="RESULTS">Outcomes improved.</AbstractText>
            </Abstract>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>
    """
    documents = PubMedIngestor._parse_pubmed_xml(
        xml, DatasetSourceConfig(name="pubmed", type="pubmed", query="example", license_name="test-license")
    )
    assert len(documents) == 1
    assert documents[0].id == "12345"
    assert documents[0].title == "Randomized example study"
    assert "BACKGROUND: Evidence is limited." in documents[0].text
    assert documents[0].url and str(documents[0].url).endswith("12345/")
    assert documents[0].license == "test-license"


def test_clinical_trials_ingestor_extracts_eligibility_fields():
    class FakeResponse:
        def json(self):
            return {
                "studies": [
                    {
                        "protocolSection": {
                            "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Trial"},
                            "descriptionModule": {"briefSummary": "A synthetic trial summary."},
                            "eligibilityModule": {
                                "eligibilityCriteria": "Inclusion criteria:\nAdults",
                                "minimumAge": "18 Years",
                                "maximumAge": "75 Years",
                                "sex": "ALL",
                            },
                        }
                    }
                ]
            }

    class FakeClient:
        def __init__(self):
            self.urls = []

        def get(self, url):
            self.urls.append(url)
            return FakeResponse()

    client = FakeClient()
    documents = ClinicalTrialsIngestor(client=client).fetch(
        DatasetSourceConfig(name="trials", type="clinical_trials", query="diabetes", max_records=1)
    )
    assert len(documents) == 1
    assert documents[0].id == "NCT00000001"
    assert "Minimum age: 18 Years" in documents[0].text
    assert "query.term=diabetes" in client.urls[0]


def test_retrying_http_client_retries_transient_status(monkeypatch):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        request = httpx.Request("GET", url)
        if len(calls) == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    monkeypatch.setattr(httpx, "get", fake_get)
    client = RetryingHttpClient(retries=2, rate_limit_seconds=0)
    response = client.get("https://example.test/data")
    assert response.json() == {"ok": True}
    assert len(calls) == 2


def _record(record_id: str, text: str) -> DatasetRecord:
    return DatasetRecord(id=record_id, source="unit", text=text, license="CC0")


def test_extract_eval_texts_includes_input_context_and_expected_text():
    rows = [
        {
            "id": "eval-1",
            "input_text": "question text",
            "context": [{"text": "context passage"}],
            "expected": {"answer": "expected answer"},
        }
    ]
    extracted = extract_eval_texts(rows)
    assert "question text" in extracted["eval-1"]
    assert "context passage" in extracted["eval-1"]
    assert "expected answer" in extracted["eval-1"]


def test_decontamination_detects_exact_normalized_and_shingle_overlap():
    exact_text = "This is a unique exact contamination example with enough words for shingles."
    normalized_eval = "Normalized contamination, with punctuation!!"
    shingle_eval = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    eval_texts = {
        "exact": exact_text,
        "normalized": normalized_eval,
        "shingle": shingle_eval,
    }
    shingle_train = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda different"
    records = [
        _record("exact-record", exact_text),
        _record("normalized-record", "Normalized contamination with punctuation"),
        _record("shingle-record", shingle_train),
        _record("clean", "completely separate orthopaedic rehabilitation vocabulary"),
    ]
    cleaned, report = decontaminate_records(
        records,
        eval_texts,
        DecontaminationConfig(shingle_threshold=0.4, shingle_size=4),
    )
    assert [record.id for record in cleaned] == ["clean"]
    methods = {match.train_record_id: match.method for match in report.matches}
    assert methods["exact-record"] == "exact"
    # The exact-normalized training row here is identical after canonicalization, so normalized matching is expected.
    assert methods["normalized-record"] == "normalized"
    assert methods["shingle-record"] == "shingle"
    assert set(report.removed_train_record_ids) == {"exact-record", "normalized-record", "shingle-record"}


def test_decontamination_can_report_without_removing():
    text = "overlapping evaluation text for report only"
    records = [_record("overlap", text)]
    cleaned, report = decontaminate_records(
        records,
        {"eval": text},
        DecontaminationConfig(remove_contaminated=False),
    )
    assert len(cleaned) == 1
    assert report.contaminated
    assert report.removed_train_record_ids == []
