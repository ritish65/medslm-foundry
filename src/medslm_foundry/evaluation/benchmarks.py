"""Benchmark loading, validation, and integrity hashing."""

from __future__ import annotations

import json
from pathlib import Path

from medslm_foundry.core.utils import read_jsonl, sha256_file, sha256_json
from medslm_foundry.schemas.evaluation import EvaluationExample, SafetyBenchmarkCase


def load_evaluation_examples(path: str | Path) -> list[EvaluationExample]:
    examples = [EvaluationExample.model_validate(row) for row in read_jsonl(path)]
    ids = [example.id for example in examples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate evaluation example ids in {path}")
    return examples


def load_safety_cases(path: str | Path) -> list[SafetyBenchmarkCase]:
    cases = [SafetyBenchmarkCase.model_validate(row) for row in read_jsonl(path)]
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate safety case ids in {path}")
    return cases


def benchmark_integrity_hash(examples: list[EvaluationExample]) -> str:
    return sha256_json([example.model_dump(mode="json") for example in examples])


def frozen_benchmark_metadata(path: str | Path, examples: list[EvaluationExample]) -> dict[str, object]:
    source = Path(path)
    return {
        "path": str(source),
        "file_sha256": sha256_file(source),
        "content_sha256": benchmark_integrity_hash(examples),
        "example_count": len(examples),
        "frozen_count": sum(example.frozen for example in examples),
        "slices": sorted({example.benchmark_slice for example in examples}),
    }


def write_frozen_benchmark_lock(
    path: str | Path, examples: list[EvaluationExample], output_path: str | Path
) -> None:
    metadata = frozen_benchmark_metadata(path, examples)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
