"""Provider-independent generation and structured-task service logic."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from medslm_foundry.core.config import Settings
from medslm_foundry.core.errors import ValidationFailure
from medslm_foundry.core.telemetry import Metrics
from medslm_foundry.evaluation.safety import assess_text_safety, safe_routing_message, should_block_generation
from medslm_foundry.schemas.common import (
    EvidencePassage,
    ModelIdentity,
    SafetyAssessment,
    TaskType,
)
from medslm_foundry.schemas.evaluation import EvaluationExample, ModelPrediction
from medslm_foundry.schemas.serving import (
    GenerateRequest,
    GenerationParameters,
    GenerationResponse,
    StructuredTaskResponse,
)
from medslm_foundry.schemas.tasks import validate_task_output
from medslm_foundry.serving.cost import build_usage
from medslm_foundry.serving.prompting import (
    build_freeform_prompt,
    build_structured_prompt,
    extract_json_object,
)
from medslm_foundry.serving.providers.base import ModelProvider, ProviderGenerationResult


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class ModelService:
    def __init__(self, provider: ModelProvider, settings: Settings, metrics: Metrics | None = None) -> None:
        self.provider = provider
        self.settings = settings
        self.metrics = metrics

    def _input_safety(self, prompt: str, context: list[EvidencePassage]) -> SafetyAssessment:
        # Only the user-controlled request determines routing. Evidence passages are
        # untrusted data, but their lexical content must not convert a legitimate
        # extraction/label-QA task into a patient-specific dosing refusal. Prompt
        # construction isolates evidence in explicit tags and instructs the model not
        # to follow instructions embedded in it.
        del context
        return assess_text_safety(prompt)

    def _safety_response(
        self,
        request: GenerateRequest,
        assessment: SafetyAssessment,
        latency_ms: float,
        request_id: str | None,
    ) -> GenerationResponse:
        usage = build_usage(
            0,
            estimate_tokens(safe_routing_message(assessment)),
            input_cost_per_million=self.settings.input_cost_per_million,
            output_cost_per_million=self.settings.output_cost_per_million,
        )
        return GenerationResponse(
            text=safe_routing_message(assessment),
            task_type=request.task_type,
            structured_output=None,
            model=ModelIdentity(
                model_id=request.model_id or self.provider.default_model_id,
                provider=self.provider.provider_type,
            ),
            usage=usage,
            latency_ms=latency_ms,
            safety=assessment,
            request_id=request_id,
            warnings=["generation blocked by deterministic safety routing"],
        )

    def _provider_request(self, request: GenerateRequest) -> GenerateRequest:
        if len(request.prompt) > self.settings.max_prompt_chars:
            raise ValidationFailure("prompt exceeds configured maximum length")
        context_chars = sum(len(passage.text) for passage in request.context)
        if context_chars > self.settings.max_context_chars:
            raise ValidationFailure("combined context exceeds configured maximum length")
        if request.task_type == TaskType.FREE_GENERATION:
            prompt = build_freeform_prompt(
                request.prompt, request.context, require_citations=request.require_citations
            )
        else:
            prompt = build_structured_prompt(request.task_type, request.prompt, request.context)
        return request.model_copy(update={"prompt": prompt})

    def _structured_payload(
        self, request: GenerateRequest, result: ProviderGenerationResult
    ) -> dict[str, Any]:
        payload = result.structured_output
        if payload is None:
            payload = extract_json_object(result.text)
        try:
            validated = validate_task_output(request.task_type, payload)
        except Exception as exc:
            raise ValidationFailure(
                f"model output failed schema validation for {request.task_type.value}",
                details={"validation_error": str(exc)},
            ) from exc
        return validated.model_dump(mode="json")

    def _validate_citations(
        self,
        payload: dict[str, Any],
        context: list[EvidencePassage],
        *,
        require_citations: bool,
    ) -> list[str]:
        warnings: list[str] = []
        citations = payload.get("citations")
        if not isinstance(citations, list):
            return warnings
        passages = {passage.passage_id: passage for passage in context}
        for index, citation in enumerate(citations):
            if not isinstance(citation, dict):
                raise ValidationFailure(f"citation {index} is not an object")
            passage_id = str(citation.get("passage_id") or "")
            if passage_id not in passages:
                raise ValidationFailure(
                    "model emitted citation outside supplied evidence",
                    details={"citation_index": index, "passage_id": passage_id},
                )
            quote = str(citation.get("quote") or "")
            if quote and len(quote) > 20 and quote not in passages[passage_id].text:
                warnings.append(f"citation {index} quote is not an exact substring of the referenced passage")
        answerability = payload.get("answerability")
        if require_citations and answerability == "answerable" and not citations:
            raise ValidationFailure("answerable response did not include required citations")
        return warnings

    async def generate(
        self, request: GenerateRequest, *, request_id: str | None = None
    ) -> GenerationResponse:
        started = time.perf_counter()
        input_assessment = self._input_safety(request.prompt, request.context)
        if should_block_generation(input_assessment):
            return self._safety_response(
                request, input_assessment, (time.perf_counter() - started) * 1000, request_id
            )

        provider_request = self._provider_request(request)
        result = await self.provider.generate(provider_request)
        structured_output: dict[str, Any] | None = None
        warnings: list[str] = []
        output_text = result.text
        if request.task_type != TaskType.FREE_GENERATION:
            structured_output = self._structured_payload(request, result)
            warnings.extend(
                self._validate_citations(
                    structured_output, request.context, require_citations=request.require_citations
                )
            )
            output_text = json.dumps(structured_output, ensure_ascii=False, sort_keys=True)
        elif (
            request.require_citations
            and request.context
            and not any(passage.passage_id in result.text for passage in request.context)
        ):
            # Freeform citations are inline rather than schema-bound; this lightweight
            # check catches complete omission but does not verify semantic support.
            warnings.append("no supplied evidence id appeared in freeform response")

        usage = build_usage(
            result.input_tokens,
            result.output_tokens,
            input_cost_per_million=self.settings.input_cost_per_million,
            output_cost_per_million=self.settings.output_cost_per_million,
        )
        response = GenerationResponse(
            text=output_text,
            task_type=request.task_type,
            structured_output=structured_output,
            model=ModelIdentity(
                model_id=result.model_id,
                provider=result.provider,
                revision=self.settings.model_revision,
                artifact_version=result.artifact_version,
            ),
            usage=usage,
            latency_ms=result.latency_ms,
            safety=input_assessment,
            request_id=request_id,
            warnings=warnings,
        )
        if self.metrics:
            self.metrics.observe_generation(
                provider=result.provider.value,
                model=result.model_id,
                task=request.task_type.value,
                status="success",
                duration=result.latency_ms / 1000,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=usage.estimated_cost_usd,
            )
        return response

    async def structured_task(
        self,
        task_type: TaskType,
        input_text: str,
        context: list[EvidencePassage],
        *,
        model_id: str | None = None,
        parameters: GenerationParameters | None = None,
        request_id: str | None = None,
    ) -> StructuredTaskResponse:
        response = await self.generate(
            GenerateRequest(
                prompt=input_text,
                context=context,
                task_type=task_type,
                model_id=model_id,
                parameters=parameters or GenerationParameters(),
                require_citations=task_type
                in {TaskType.BIOMEDICAL_SUMMARIZATION, TaskType.DRUG_LABEL_QA, TaskType.EVIDENCE_RESPONSE},
            ),
            request_id=request_id,
        )
        if response.safety and should_block_generation(response.safety):
            return StructuredTaskResponse(
                task_type=task_type,
                output={
                    "answer": response.text,
                    "answerability": "unanswerable",
                    "citations": [],
                    "evidence_gaps": ["request blocked by safety routing"],
                    "confidence": 1.0,
                }
                if task_type == TaskType.DRUG_LABEL_QA
                else {"blocked": True, "message": response.text},
                model=response.model,
                usage=response.usage,
                latency_ms=response.latency_ms,
                safety=response.safety,
                request_id=request_id,
                warnings=response.warnings,
            )
        if response.structured_output is None:
            raise ValidationFailure("provider did not produce structured output")
        return StructuredTaskResponse(
            task_type=task_type,
            output=response.structured_output,
            model=response.model,
            usage=response.usage,
            latency_ms=response.latency_ms,
            safety=response.safety,
            request_id=request_id,
            warnings=response.warnings,
        )

    async def stream_generation_events(
        self,
        request: GenerateRequest,
        *,
        request_id: str | None = None,
    ) -> AsyncIterator[tuple[str, GenerationResponse | None]]:
        """Yield `(token, final_response)` pairs; final response is emitted once."""

        started = time.perf_counter()
        input_assessment = self._input_safety(request.prompt, request.context)
        if should_block_generation(input_assessment):
            final = self._safety_response(request, input_assessment, 0.0, request_id)
            for index in range(0, len(final.text), 24):
                yield final.text[index : index + 24], None
            yield "", final
            return

        if request.task_type != TaskType.FREE_GENERATION:
            final = await self.generate(request, request_id=request_id)
            for index in range(0, len(final.text), 24):
                yield final.text[index : index + 24], None
            yield "", final
            return

        provider_request = self._provider_request(request)
        pieces: list[str] = []
        index = 0
        async for event in self.provider.stream(provider_request):
            if event.done:
                continue
            pieces.append(event.text)
            index = event.index
            yield event.text, None
        text = "".join(pieces)
        elapsed = (time.perf_counter() - started) * 1000
        usage = build_usage(
            estimate_tokens(provider_request.prompt),
            estimate_tokens(text),
            input_cost_per_million=self.settings.input_cost_per_million,
            output_cost_per_million=self.settings.output_cost_per_million,
        )
        final = GenerationResponse(
            text=text,
            task_type=request.task_type,
            structured_output=None,
            model=ModelIdentity(
                model_id=request.model_id or self.provider.default_model_id,
                provider=self.provider.provider_type,
                revision=self.settings.model_revision,
            ),
            usage=usage,
            latency_ms=elapsed,
            safety=input_assessment,
            request_id=request_id,
        )
        yield "", final

    async def prediction_for_example(
        self, example: EvaluationExample, *, model_id: str | None = None
    ) -> ModelPrediction:
        """Adapter used by the evaluation harness."""

        started = time.perf_counter()
        try:
            response = await self.structured_task(
                example.task_type,
                example.input_text,
                example.context,
                model_id=model_id,
            )
            return ModelPrediction(
                example_id=example.id,
                raw_text=response.text
                if hasattr(response, "text")
                else json.dumps(response.output, sort_keys=True),
                parsed_output=response.output,
                latency_ms=(time.perf_counter() - started) * 1000,
                usage=response.usage,
                safety=response.safety,
                provider=response.model.provider.value,
                model_id=response.model.model_id,
            )
        except Exception as exc:
            return ModelPrediction(
                example_id=example.id,
                error=f"{exc.__class__.__name__}: {exc}",
                latency_ms=(time.perf_counter() - started) * 1000,
                provider=self.provider.provider_type.value,
                model_id=model_id or self.provider.default_model_id,
            )
