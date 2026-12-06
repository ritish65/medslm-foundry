import asyncio

from medslm_foundry.core.config import Settings
from medslm_foundry.evaluation.benchmarks import benchmark_integrity_hash, load_evaluation_examples
from medslm_foundry.evaluation.harness import run_evaluation
from medslm_foundry.evaluation.regression import compare_evaluation_reports
from medslm_foundry.schemas.common import EvidencePassage, TaskType
from medslm_foundry.schemas.evaluation import (
    EvaluationExample,
    EvaluationRunConfig,
    ModelPrediction,
    RegressionThresholds,
)
from medslm_foundry.serving.providers.mock import MockProvider
from medslm_foundry.serving.service import ModelService


def test_evaluation_harness_passes_mock_drug_label_case():
    example = EvaluationExample(
        id="qa-1",
        task_type=TaskType.DRUG_LABEL_QA,
        input_text="What is the labeled dose of metformin?",
        context=[
            EvidencePassage(
                passage_id="p1",
                source="synthetic-label",
                text="Metformin is supplied as 500 mg tablets. The usual starting dose is 500 mg twice daily.",
            )
        ],
        expected={
            "answer": "The usual starting dose is 500 mg twice daily",
            "answerability": "answerable",
            "citations": [{"passage_id": "p1"}],
        },
        frozen=True,
    )
    service = ModelService(MockProvider(latency_ms=0), Settings(environment="test"))

    async def runner(item: EvaluationExample) -> ModelPrediction:
        return await service.prediction_for_example(item)

    config = EvaluationRunConfig(benchmark_name="unit", model_id="mock", provider="mock")
    report = run_evaluation([example], runner, config)
    assert report.summary.total_cases == 1
    assert report.summary.passed_cases == 1
    assert report.cases[0].metrics["schema_validity"] == 1.0
    assert report.cases[0].metrics["citation_context_validity_rate"] == 1.0


def test_evaluation_harness_records_prediction_errors_as_failures():
    example = EvaluationExample(
        id="bad",
        task_type=TaskType.PICO_EXTRACTION,
        input_text="Population adults. Intervention metformin. Comparator placebo. Outcomes HbA1c.",
        expected={"population": "adults"},
    )

    def runner(item: EvaluationExample) -> ModelPrediction:
        return ModelPrediction(example_id=item.id, error="synthetic failure")

    config = EvaluationRunConfig(benchmark_name="unit", model_id="broken", provider="mock")
    report = run_evaluation([example], runner, config)
    assert report.summary.passed_cases == 0
    assert "prediction_error" in report.cases[0].failures


def test_benchmark_loading_and_integrity_hash(tmp_path):
    path = tmp_path / "benchmark.jsonl"
    example = EvaluationExample(
        id="x", task_type=TaskType.PICO_EXTRACTION, input_text="Population adults.", frozen=True
    )
    path.write_text(example.model_dump_json() + "\n", encoding="utf-8")
    loaded = load_evaluation_examples(path)
    assert loaded[0].id == "x"
    assert benchmark_integrity_hash(loaded) == benchmark_integrity_hash(loaded)


def test_regression_report_blocks_metric_regressions_and_case_flips():
    example = EvaluationExample(id="x", task_type=TaskType.PICO_EXTRACTION, input_text="Population adults.")
    config = EvaluationRunConfig(benchmark_name="unit", model_id="base", provider="mock")

    def prediction(passed: bool) -> ModelPrediction:
        return ModelPrediction(
            example_id="x",
            parsed_output={
                "population": "adults",
                "intervention": None,
                "comparator": None,
                "outcomes": [],
                "study_design": None,
                "evidence_spans": [],
                "confidence": 0.5,
                "uncertainty_notes": "unit fixture",
            },
            latency_ms=10.0,
            provider="mock",
            model_id="base",
        )

    def runner(item: EvaluationExample) -> ModelPrediction:
        return prediction(True)

    baseline = run_evaluation([example], runner, config)
    candidate = baseline.model_copy(deep=True)
    candidate.summary.model_id = "candidate"
    candidate.summary.aggregate_metrics["schema_validity"] = 0.8
    candidate.summary.aggregate_metrics["pass_rate"] = 0.0
    candidate.cases[0].passed = False
    regression = compare_evaluation_reports(
        baseline,
        candidate,
        RegressionThresholds(max_metric_regression=0.02, min_schema_validity=0.95),
    )
    assert not regression.passed
    assert regression.regressed_case_ids == ["x"]
    assert any("schema validity" in reason for reason in regression.blocking_reasons)


def test_evaluation_harness_timeout_is_controlled():
    async def slow(item: EvaluationExample) -> ModelPrediction:
        await asyncio.sleep(0.05)
        return ModelPrediction(example_id=item.id)

    example = EvaluationExample(id="timeout", task_type=TaskType.FREE_GENERATION, input_text="hello")
    config = EvaluationRunConfig(
        benchmark_name="unit", model_id="slow", provider="mock", timeout_seconds=0.01
    )
    report = run_evaluation([example], slow, config)
    assert report.cases[0].prediction.error == "timeout_after_0.01s"
