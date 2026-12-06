"""Unified MedSLM Foundry command-line interface."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from medslm_foundry.core.config import Settings, load_yaml_config
from medslm_foundry.core.utils import atomic_write_json, read_jsonl
from medslm_foundry.data_pipeline.pipeline import build_dataset
from medslm_foundry.evaluation.benchmarks import load_evaluation_examples
from medslm_foundry.evaluation.harness import run_evaluation
from medslm_foundry.evaluation.reporting import write_evaluation_report
from medslm_foundry.profiling.benchmark import (
    ServingBenchmarkConfig,
    run_serving_benchmark,
    write_benchmark_result,
)
from medslm_foundry.schemas.datasets import DatasetBuildConfig
from medslm_foundry.schemas.evaluation import EvaluationRunConfig
from medslm_foundry.schemas.training import AdapterTrainingConfig, DPOTrainingConfig
from medslm_foundry.serving.providers.mock import MockProvider
from medslm_foundry.serving.service import ModelService
from medslm_foundry.tokenization.analyzer import compare_tokenizers, render_tokenizer_report
from medslm_foundry.tokenization.backends import load_tokenizer_backend


def _load_texts(path: Path) -> list[str]:
    if path.suffix == ".jsonl":
        texts = []
        for row in read_jsonl(path):
            value = row.get("text") or row.get("input") or row.get("input_text")
            if isinstance(value, str):
                texts.append(value)
        return texts
    return [path.read_text(encoding="utf-8")]


def cmd_build_dataset(args: argparse.Namespace) -> int:
    raw = load_yaml_config(args.config)
    if args.output:
        raw["output_dir"] = args.output
    config = DatasetBuildConfig.model_validate(raw)
    manifest = build_dataset(config)
    print(
        json.dumps(
            {
                "dataset": manifest.dataset_name,
                "version": manifest.dataset_version,
                "record_counts": manifest.record_counts,
            },
            indent=2,
        )
    )
    return 0


def cmd_analyze_tokenizer(args: argparse.Namespace) -> int:
    texts = _load_texts(Path(args.input))
    tokenizers = [load_tokenizer_backend(spec, revision=args.revision) for spec in args.tokenizer]
    comparison = compare_tokenizers(tokenizers, texts)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "tokenizer_analysis.json", comparison.model_dump(mode="json"))
    (output / "tokenizer_analysis.md").write_text(
        render_tokenizer_report(comparison), encoding="utf-8", newline="\n"
    )
    print(f"wrote tokenizer analysis to {output}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    examples = load_evaluation_examples(args.benchmark)
    settings = Settings(environment="test", auth_disabled=True, enable_audit_log=False, model_provider="mock")
    service = ModelService(MockProvider(args.model_id), settings)

    async def runner(example):  # type: ignore[no-untyped-def]
        return await service.prediction_for_example(example, model_id=args.model_id)

    config = EvaluationRunConfig(
        benchmark_name=args.name,
        model_id=args.model_id,
        provider="mock",
        dataset_version=args.dataset_version,
        concurrency=args.concurrency,
        timeout_seconds=args.timeout_seconds,
        max_examples=args.max_examples,
    )
    report = run_evaluation(examples, runner, config)
    json_path, markdown_path = write_evaluation_report(report, args.output)
    print(f"wrote {json_path} and {markdown_path}")
    return 0 if report.summary.failed_cases == 0 else 2


def cmd_benchmark_serving(args: argparse.Namespace) -> int:
    if args.config:
        config = ServingBenchmarkConfig.model_validate(load_yaml_config(args.config))
    else:
        config = ServingBenchmarkConfig(
            base_url=args.base_url,
            api_key=args.api_key,
            prompts=args.prompt,
            total_requests=args.requests,
            concurrency=args.concurrency,
            warmup_requests=args.warmup,
            max_tokens=args.max_tokens,
            stream=args.stream,
        )
    result = asyncio.run(run_serving_benchmark(config))
    json_path, markdown_path = write_benchmark_result(result, args.output, args.name)
    print(f"wrote {json_path} and {markdown_path}")
    return 0 if result.failed_requests == 0 else 2


def cmd_train_sft(args: argparse.Namespace) -> int:
    from medslm_foundry.training.transformers_adapters import train_sft

    raw = load_yaml_config(args.config)
    config = AdapterTrainingConfig.model_validate(raw)
    metrics = train_sft(config, dry_run=args.dry_run)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def cmd_train_dpo(args: argparse.Namespace) -> int:
    from medslm_foundry.training.transformers_adapters import train_dpo

    raw = load_yaml_config(args.config)
    config = DPOTrainingConfig.model_validate(raw)
    metrics = train_dpo(config, dry_run=args.dry_run)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


def cmd_package_model(args: argparse.Namespace) -> int:
    from medslm_foundry.compression.packaging import package_model_artifact

    manifest = package_model_artifact(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        model_id=args.model_id,
        artifact_version=args.artifact_version,
        license=args.license,
        base_model=args.base_model,
        artifact_type=args.artifact_type,
        dataset_versions=args.dataset_version or [],
        quantization=args.quantization,
    )
    print(json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="medslm", description="MedSLM Foundry lifecycle CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-dataset", help="build/version a dataset from YAML config")
    build.add_argument("--config", required=True)
    build.add_argument("--output", help="override the output directory declared in the YAML config")
    build.set_defaults(func=cmd_build_dataset)

    tokenize = subparsers.add_parser("analyze-tokenizer", help="compare tokenizer behavior")
    tokenize.add_argument(
        "--tokenizer", action="append", required=True, help="regex, tokenizers:/path, or hf:model"
    )
    tokenize.add_argument("--input", required=True)
    tokenize.add_argument("--output", required=True)
    tokenize.add_argument("--revision")
    tokenize.set_defaults(func=cmd_analyze_tokenizer)

    evaluate = subparsers.add_parser(
        "evaluate", help="run a frozen benchmark with deterministic mock provider"
    )
    evaluate.add_argument("--benchmark", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--name", default="medslm-benchmark")
    evaluate.add_argument("--model-id", default="medslm-mock")
    evaluate.add_argument("--dataset-version", default="unknown")
    evaluate.add_argument("--concurrency", type=int, default=4)
    evaluate.add_argument("--timeout-seconds", type=float, default=30.0)
    evaluate.add_argument("--max-examples", type=int)
    evaluate.set_defaults(func=cmd_evaluate)

    benchmark = subparsers.add_parser("benchmark-serving", help="benchmark HTTP serving latency/throughput")
    benchmark.add_argument("--config")
    benchmark.add_argument("--base-url", default="http://localhost:8000")
    benchmark.add_argument("--api-key")
    benchmark.add_argument(
        "--prompt", action="append", default=["Summarize the supplied biomedical evidence."]
    )
    benchmark.add_argument("--requests", type=int, default=50)
    benchmark.add_argument("--concurrency", type=int, default=4)
    benchmark.add_argument("--warmup", type=int, default=3)
    benchmark.add_argument("--max-tokens", type=int, default=128)
    benchmark.add_argument("--stream", action="store_true")
    benchmark.add_argument("--output", default="artifacts/reports")
    benchmark.add_argument("--name", default="serving_benchmark")
    benchmark.set_defaults(func=cmd_benchmark_serving)

    sft = subparsers.add_parser("train-sft", help="run SFT/LoRA/QLoRA training")
    sft.add_argument("--config", required=True)
    sft.add_argument("--dry-run", action="store_true")
    sft.set_defaults(func=cmd_train_sft)

    dpo = subparsers.add_parser("train-dpo", help="run DPO training")
    dpo.add_argument("--config", required=True)
    dpo.add_argument("--dry-run", action="store_true")
    dpo.set_defaults(func=cmd_train_dpo)

    package = subparsers.add_parser("package-model", help="package a validated model artifact")
    package.add_argument("--source-dir", required=True)
    package.add_argument("--output-dir", required=True)
    package.add_argument("--model-id", required=True)
    package.add_argument("--artifact-version", required=True)
    package.add_argument("--license", required=True)
    package.add_argument("--base-model")
    package.add_argument(
        "--artifact-type", default="full", choices=["full", "adapter", "quantized", "onnx", "gguf"]
    )
    package.add_argument("--dataset-version", action="append")
    package.add_argument("--quantization")
    package.set_defaults(func=cmd_package_model)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
