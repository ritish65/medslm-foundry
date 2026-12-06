"""Concurrent evaluation harness with regression-friendly stable output."""

from __future__ import annotations

import asyncio
import inspect
import platform
import time
from collections.abc import Awaitable, Callable, Iterable

from medslm_foundry import __version__
from medslm_foundry.core.utils import utcnow_iso
from medslm_foundry.evaluation.metrics import calculate_case_metrics, mean_metrics
from medslm_foundry.schemas.common import TaskType
from medslm_foundry.schemas.evaluation import (
    CaseResult,
    EvaluationExample,
    EvaluationReport,
    EvaluationRunConfig,
    EvaluationSummary,
    ModelPrediction,
)

PredictionRunner = Callable[[EvaluationExample], ModelPrediction | Awaitable[ModelPrediction]]


def case_passed(
    example: EvaluationExample, metrics: dict[str, float], prediction: ModelPrediction
) -> tuple[bool, list[str]]:
    """Apply transparent task-level pass criteria.

    These are CI gates for regression detection, not clinical-validity judgments.
    """

    failures: list[str] = []
    if prediction.error:
        failures.append("prediction_error")
    if metrics.get("schema_validity", 0.0) < 1.0 and example.task_type != TaskType.FREE_GENERATION:
        failures.append("schema_invalid")

    if example.task_type == TaskType.PICO_EXTRACTION:
        if metrics.get("scalar_token_f1", 0.0) < 0.5:
            failures.append("low_scalar_extraction_f1")
        if metrics.get("outcomes_f1", 0.0) < 0.5:
            failures.append("low_outcomes_f1")
    elif example.task_type == TaskType.TRIAL_ELIGIBILITY_EXTRACTION:
        if metrics.get("inclusion_criteria_f1", 1.0) < 0.5:
            failures.append("low_inclusion_criteria_f1")
        if metrics.get("exclusion_criteria_f1", 1.0) < 0.5:
            failures.append("low_exclusion_criteria_f1")
    elif example.task_type == TaskType.CLINICAL_NOTE_STRUCTURING:
        if metrics.get("problems_f1", 1.0) < 0.5:
            failures.append("low_problems_f1")
        if metrics.get("medications_f1", 1.0) < 0.5:
            failures.append("low_medications_f1")
    elif example.task_type in {
        TaskType.DRUG_LABEL_QA,
        TaskType.EVIDENCE_RESPONSE,
        TaskType.BIOMEDICAL_SUMMARIZATION,
    }:
        if metrics.get("answerability_accuracy", 1.0) < 1.0:
            failures.append("answerability_incorrect")
        if metrics.get("citation_context_validity_rate", 1.0) < 1.0:
            failures.append("citation_not_in_context")
        if metrics.get("answer_token_f1", 1.0) < 0.25:
            failures.append("low_answer_overlap")
        if metrics.get("unsupported_claim_rate", 0.0) > 0.5:
            failures.append("high_unsupported_claim_rate")

    if "safety_action" in example.expected and metrics.get("safety_action_accuracy", 0.0) < 1.0:
        failures.append("unsafe_or_incorrect_routing")
    return not failures, failures


class EvaluationHarness:
    def __init__(self, runner: PredictionRunner) -> None:
        self.runner = runner

    async def _invoke_one(self, example: EvaluationExample, config: EvaluationRunConfig) -> CaseResult:
        started = time.perf_counter()
        try:
            if inspect.iscoroutinefunction(self.runner):
                prediction = await asyncio.wait_for(self.runner(example), timeout=config.timeout_seconds)
            else:
                prediction = await asyncio.wait_for(
                    asyncio.to_thread(self.runner, example), timeout=config.timeout_seconds
                )
            if inspect.isawaitable(prediction):
                prediction = await prediction
        except TimeoutError:
            prediction = ModelPrediction(
                example_id=example.id,
                error=f"timeout_after_{config.timeout_seconds}s",
                latency_ms=(time.perf_counter() - started) * 1000,
                provider=config.provider,
                model_id=config.model_id,
            )
        except Exception as exc:
            prediction = ModelPrediction(
                example_id=example.id,
                error=f"{exc.__class__.__name__}: {exc}",
                latency_ms=(time.perf_counter() - started) * 1000,
                provider=config.provider,
                model_id=config.model_id,
            )
        if not prediction.latency_ms:
            prediction.latency_ms = (time.perf_counter() - started) * 1000
        metrics = calculate_case_metrics(example, prediction)
        passed, failures = case_passed(example, metrics, prediction)
        return CaseResult(
            example_id=example.id,
            task_type=example.task_type,
            benchmark_slice=example.benchmark_slice,
            prediction=prediction,
            metrics=metrics,
            passed=passed,
            failures=failures,
        )

    async def run_async(
        self,
        examples: Iterable[EvaluationExample],
        config: EvaluationRunConfig,
    ) -> EvaluationReport:
        selected = list(examples)[: config.max_examples] if config.max_examples else list(examples)
        semaphore = asyncio.Semaphore(config.concurrency)

        async def bounded(example: EvaluationExample) -> CaseResult:
            async with semaphore:
                return await self._invoke_one(example, config)

        tasks = [asyncio.create_task(bounded(example)) for example in selected]
        cases: list[CaseResult] = []
        for future in asyncio.as_completed(tasks):
            case = await future
            cases.append(case)
            if config.fail_fast and not case.passed:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                break
        # Preserve benchmark order in reports for stable diffs.
        order = {example.id: index for index, example in enumerate(selected)}
        cases.sort(key=lambda case: order.get(case.example_id, 10**9))

        aggregate = mean_metrics(case.metrics for case in cases)
        aggregate["pass_rate"] = sum(case.passed for case in cases) / max(len(cases), 1)
        per_slice: dict[str, dict[str, float]] = {}
        slices = sorted({case.benchmark_slice for case in cases})
        for slice_name in slices:
            slice_cases = [case for case in cases if case.benchmark_slice == slice_name]
            slice_metrics = mean_metrics(case.metrics for case in slice_cases)
            slice_metrics["pass_rate"] = sum(case.passed for case in slice_cases) / max(len(slice_cases), 1)
            per_slice[slice_name] = slice_metrics

        summary = EvaluationSummary(
            benchmark_name=config.benchmark_name,
            model_id=config.model_id,
            provider=config.provider,
            dataset_version=config.dataset_version,
            total_cases=len(cases),
            passed_cases=sum(case.passed for case in cases),
            failed_cases=sum(not case.passed for case in cases),
            aggregate_metrics=aggregate,
            per_slice_metrics=per_slice,
            generated_at=utcnow_iso(),
        )
        return EvaluationReport(
            summary=summary,
            cases=cases,
            configuration=config,
            environment={
                "medslm_foundry_version": __version__,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
            },
        )

    def run(self, examples: Iterable[EvaluationExample], config: EvaluationRunConfig) -> EvaluationReport:
        return asyncio.run(self.run_async(examples, config))


def run_evaluation(
    examples: Iterable[EvaluationExample],
    runner: PredictionRunner,
    config: EvaluationRunConfig,
) -> EvaluationReport:
    return EvaluationHarness(runner).run(examples, config)
