import json

import pytest

from medslm_foundry.cli import main
from medslm_foundry.core.config import load_yaml_config
from medslm_foundry.core.errors import DatasetError
from medslm_foundry.core.utils import write_jsonl
from medslm_foundry.data_pipeline.pipeline import build_dataset
from medslm_foundry.evaluation.benchmarks import (
    frozen_benchmark_metadata,
    load_evaluation_examples,
    write_frozen_benchmark_lock,
)
from medslm_foundry.evaluation.harness import run_evaluation
from medslm_foundry.evaluation.regression import compare_evaluation_reports
from medslm_foundry.evaluation.reporting import render_regression_report
from medslm_foundry.schemas.common import TaskType
from medslm_foundry.schemas.datasets import DatasetBuildConfig
from medslm_foundry.schemas.evaluation import EvaluationExample, EvaluationRunConfig, ModelPrediction


def test_cli_build_dataset_output_override_and_immutability(tmp_path):
    output = tmp_path / "datasets"
    assert main(["build-dataset", "--config", "configs/data/demo.yaml", "--output", str(output)]) == 0
    artifact_dir = output / "medslm-demo" / "0.1.0"
    assert (artifact_dir / "manifest.json").exists()
    assert (artifact_dir / "dataset_card.md").exists()

    config = DatasetBuildConfig.model_validate(
        load_yaml_config("configs/data/demo.yaml") | {"output_dir": output}
    )
    with pytest.raises(DatasetError, match="immutable"):
        build_dataset(config)


def test_cli_analyze_tokenizer_writes_machine_and_markdown_reports(tmp_path):
    input_path = tmp_path / "texts.jsonl"
    write_jsonl(input_path, [{"text": "Metformin 500 mg affects HbA1c in adults."}])
    output = tmp_path / "tokenizer-report"
    assert (
        main(
            [
                "analyze-tokenizer",
                "--tokenizer",
                "regex",
                "--input",
                str(input_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    analysis = json.loads((output / "tokenizer_analysis.json").read_text(encoding="utf-8"))
    assert analysis["analyses"]
    assert analysis["winner_by_compression"] == "regex-simple"
    assert "Tokenizer Analysis Report" in (output / "tokenizer_analysis.md").read_text(encoding="utf-8")


def test_cli_evaluate_frozen_benchmark_writes_reports(tmp_path):
    output = tmp_path / "eval"
    result = main(
        [
            "evaluate",
            "--benchmark",
            "data/evals/frozen_benchmark.jsonl",
            "--output",
            str(output),
            "--name",
            "unit-frozen",
            "--model-id",
            "medslm-mock",
        ]
    )
    assert result == 0
    json_path = output / "unit-frozen-medslm-mock.json"
    markdown_path = output / "unit-frozen-medslm-mock.md"
    assert json_path.exists()
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["summary"]["total_cases"] > 0
    assert "Evaluation Report" in markdown_path.read_text(encoding="utf-8")


def test_cli_training_dry_run_and_package_model(tmp_path):
    rows = tmp_path / "sft.jsonl"
    write_jsonl(rows, [{"instruction": "extract", "input": "text", "output": {"x": 1}}])
    config = tmp_path / "sft.yaml"
    config.write_text(
        "\n".join(
            [
                "experiment_name: dry-cli",
                f"output_dir: {tmp_path / 'training-out'}",
                f"dataset_path: {rows}",
                "max_steps: 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["train-sft", "--config", str(config), "--dry-run"]) == 0

    source = tmp_path / "model-source"
    source.mkdir()
    (source / "config.json").write_text("{}\n", encoding="utf-8")
    artifact = tmp_path / "packaged"
    assert (
        main(
            [
                "package-model",
                "--source-dir",
                str(source),
                "--output-dir",
                str(artifact),
                "--model-id",
                "cli-model",
                "--artifact-version",
                "v1",
                "--license",
                "Apache-2.0",
            ]
        )
        == 0
    )
    assert (artifact / "model_manifest.json").exists()


def test_frozen_benchmark_lock_and_regression_markdown(tmp_path):
    examples = load_evaluation_examples("data/evals/frozen_benchmark.jsonl")
    metadata = frozen_benchmark_metadata("data/evals/frozen_benchmark.jsonl", examples)
    assert metadata["example_count"] == len(examples)
    assert metadata["frozen_count"] > 0
    lock_path = tmp_path / "locks" / "benchmark.lock.json"
    write_frozen_benchmark_lock("data/evals/frozen_benchmark.jsonl", examples, lock_path)
    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    assert locked["content_sha256"] == metadata["content_sha256"]

    example = EvaluationExample(id="x", task_type=TaskType.PICO_EXTRACTION, input_text="Population adults.")

    def runner(item):
        return ModelPrediction(
            example_id=item.id,
            parsed_output={
                "population": "adults",
                "intervention": None,
                "comparator": None,
                "outcomes": [],
                "study_design": None,
                "evidence_spans": [],
                "confidence": 0.5,
                "uncertainty_notes": "unit",
            },
        )

    config = EvaluationRunConfig(benchmark_name="unit", model_id="base", provider="mock")
    report = run_evaluation([example], runner, config)
    regression = compare_evaluation_reports(report, report)
    rendered = render_regression_report(regression)
    assert "Model Regression Report" in rendered
    assert "Gate passed: **true**" in rendered
    assert "schema_validity" in rendered
