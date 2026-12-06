"""FastAPI production serving application."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from medslm_foundry import __version__
from medslm_foundry.core.config import Settings, get_settings
from medslm_foundry.core.errors import MedSLMError, RateLimitExceeded
from medslm_foundry.core.logging import configure_logging, get_logger, log_extra
from medslm_foundry.core.security import APIKeyIdentity, authenticate_api_key, parse_api_keys, require_roles
from medslm_foundry.core.telemetry import Metrics
from medslm_foundry.core.utils import sha256_text
from medslm_foundry.schemas.common import EvidencePassage, ModelIdentity, ModelProviderType, TaskType
from medslm_foundry.schemas.serving import (
    DrugLabelQARequest,
    GenerateRequest,
    GenerationParameters,
    GenerationResponse,
    HealthResponse,
    ModelInfo,
    StructuredTaskRequest,
    StructuredTaskResponse,
)
from medslm_foundry.serving.audit import AuditLogger
from medslm_foundry.serving.model_registry import ModelRegistry
from medslm_foundry.serving.providers.base import ModelProvider
from medslm_foundry.serving.providers.factory import create_provider
from medslm_foundry.serving.rate_limit import create_rate_limiter
from medslm_foundry.serving.service import ModelService

logger = get_logger(__name__)
_IDEMPOTENT_PATH_PART = re.compile(r"(?:\d+|[0-9a-fA-F]{8,})")


def normalize_path_for_metrics(path: str) -> str:
    parts = []
    for part in path.split("/"):
        if _IDEMPOTENT_PATH_PART.fullmatch(part):
            parts.append(":id")
        else:
            parts.append(part)
    return "/".join(parts) or "/"


def error_response(exc: MedSLMError, request_id: str | None = None) -> JSONResponse:
    payload = exc.to_dict()
    payload["request_id"] = request_id
    return JSONResponse(status_code=exc.status_code, content=payload)


def create_app(settings: Settings | None = None, provider: ModelProvider | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, json_output=True)
    provider = provider or create_provider(settings)
    metrics = Metrics(settings.metrics_enabled)
    service = ModelService(provider, settings, metrics)
    registry = ModelRegistry(settings.artifact_root)
    registry.scan()
    audit_logger = AuditLogger(settings.audit_log_path, enabled=settings.enable_audit_log)
    rate_limiter = create_rate_limiter(
        settings.rate_limit_backend,
        limit=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
        redis_url=settings.redis_url,
    )
    api_entries = parse_api_keys(settings.api_keys_json)
    generation_semaphore = asyncio.Semaphore(settings.max_concurrent_generations)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await provider.close()
        close = getattr(rate_limiter, "close", None)
        if close is not None:
            await close()

    app = FastAPI(
        title="MedSLM Foundry API",
        version=__version__,
        description=(
            "Bounded healthcare-adjacent small-language-model serving API. "
            "Not for diagnosis, prescribing, emergency triage, or autonomous clinical care."
        ),
        lifespan=lifespan,
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.environment != "production" else None,
    )
    app.state.settings = settings
    app.state.provider = provider
    app.state.service = service
    app.state.metrics = metrics
    app.state.registry = registry
    app.state.audit_logger = audit_logger

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["authorization", "content-type", "x-api-key", "x-request-id"],
        )
    if settings.trusted_host_list:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_host_list)

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration = time.perf_counter() - started
            metrics.observe_http(request.method, normalize_path_for_metrics(request.url.path), 500, duration)
            raise
        duration = time.perf_counter() - started
        response.headers["x-request-id"] = request.state.request_id
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["x-frame-options"] = "DENY"
        response.headers["referrer-policy"] = "no-referrer"
        response.headers["permissions-policy"] = "camera=(), microphone=(), geolocation=()"
        if request.url.path != "/metrics":
            metrics.observe_http(
                request.method, normalize_path_for_metrics(request.url.path), response.status_code, duration
            )
        return response

    @app.exception_handler(MedSLMError)
    async def medslm_exception_handler(request: Request, exc: MedSLMError) -> JSONResponse:
        logger.warning(
            "controlled application error",
            extra=log_extra(code=exc.code, status_code=exc.status_code, path=request.url.path),
        )
        return error_response(exc, getattr(request.state, "request_id", None))

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        payload = {
            "error": {
                "code": "request_validation_error",
                "message": "request failed schema validation",
                "details": {"errors": exc.errors()},
            },
            "request_id": getattr(request.state, "request_id", None),
        }
        return JSONResponse(status_code=422, content=payload)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled serving error", extra=log_extra(path=request.url.path))
        payload = {
            "error": {"code": "internal_server_error", "message": "internal server error", "details": {}},
            "request_id": getattr(request.state, "request_id", None),
        }
        return JSONResponse(status_code=500, content=payload)

    async def identity_dependency(request: Request) -> APIKeyIdentity:
        if settings.auth_disabled:
            return APIKeyIdentity(
                key_id="auth-disabled",
                tenant_id="development",
                roles=frozenset({"admin", "operator", "reader"}),
            )
        api_key = request.headers.get("x-api-key")
        authorization = request.headers.get("authorization")
        credential = api_key or authorization
        return authenticate_api_key(credential, api_entries)

    async def inference_identity(request: Request) -> APIKeyIdentity:
        identity = await identity_dependency(request)
        require_roles(identity, "reader", "operator")
        return identity

    async def operator_identity(request: Request) -> APIKeyIdentity:
        identity = await identity_dependency(request)
        require_roles(identity, "operator")
        return identity

    async def enforce_rate_limit(identity: APIKeyIdentity) -> None:
        result = await rate_limiter.acquire(f"{identity.tenant_id}:{identity.key_id}")
        if not result.allowed:
            raise RateLimitExceeded(
                "tenant rate limit exceeded",
                details={"retry_after_seconds": result.retry_after_seconds, "limit": result.limit},
            )

    async def execute_generation(
        request: GenerateRequest, http_request: Request, identity: APIKeyIdentity
    ) -> GenerationResponse:
        await enforce_rate_limit(identity)
        request_id = getattr(http_request.state, "request_id", None)
        status = "success"
        response: GenerationResponse | None = None
        async with generation_semaphore:
            with metrics.track_active_request():
                try:
                    response = await service.generate(request, request_id=request_id)
                    return response
                finally:
                    audit_logger.append(
                        event_type="inference",
                        tenant_id=identity.tenant_id,
                        actor_key_id=identity.key_id,
                        action="generate",
                        resource=request.task_type.value,
                        status=status if response is not None else "error",
                        metadata={
                            "request_id": request_id,
                            "model_id": response.model.model_id
                            if response
                            else request.model_id or provider.default_model_id,
                            "input_sha256": sha256_text(request.prompt),
                            "output_sha256": sha256_text(response.text) if response else None,
                            "usage": response.usage.model_dump(mode="json") if response else None,
                            "safety_action": response.safety.action.value if response else None,
                        },
                    )

    async def execute_structured(
        task_type: TaskType,
        input_text: str,
        context: list[EvidencePassage],
        model_id: str | None,
        parameters: GenerationParameters,
        http_request: Request,
        identity: APIKeyIdentity,
    ) -> StructuredTaskResponse:
        generation_request = GenerateRequest(
            prompt=input_text,
            context=context,
            task_type=task_type,
            model_id=model_id,
            parameters=parameters,
            require_citations=task_type
            in {TaskType.BIOMEDICAL_SUMMARIZATION, TaskType.DRUG_LABEL_QA, TaskType.EVIDENCE_RESPONSE},
        )
        response = await execute_generation(generation_request, http_request, identity)
        if response.structured_output is None:
            # A safety intervention is a valid product response even though it is not a task-schema output.
            return StructuredTaskResponse(
                task_type=task_type,
                output={"message": response.text, "blocked": True},
                model=response.model,
                usage=response.usage,
                latency_ms=response.latency_ms,
                safety=response.safety,
                request_id=response.request_id,
                warnings=response.warnings,
            )
        return StructuredTaskResponse(
            task_type=task_type,
            output=response.structured_output,
            model=response.model,
            usage=response.usage,
            latency_ms=response.latency_ms,
            safety=response.safety,
            request_id=response.request_id,
            warnings=response.warnings,
        )

    @app.get("/health/live", response_model=HealthResponse, tags=["operations"])
    async def health_live() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__, environment=settings.environment)

    @app.get("/health/ready", response_model=HealthResponse, tags=["operations"])
    async def health_ready() -> HealthResponse:
        provider_health = await provider.health()
        status = "ok" if provider_health.get("status") == "ok" else "degraded"
        return HealthResponse(
            status=status,
            version=__version__,
            environment=settings.environment,
            checks={
                "provider": provider_health.get("status", "unknown"),
                "artifact_root": str(settings.artifact_root),
            },
        )

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics(identity: APIKeyIdentity = Depends(operator_identity)) -> Response:
        if not metrics.enabled or metrics.registry is None:
            return PlainTextResponse("metrics disabled\n", status_code=404)
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models", response_model=list[ModelInfo], tags=["models"])
    async def list_models(identity: APIKeyIdentity = Depends(inference_identity)) -> list[ModelInfo]:
        registry.scan()
        models = [
            ModelInfo(
                model=ModelIdentity(
                    model_id=provider.default_model_id,
                    provider=provider.provider_type,
                    revision=settings.model_revision,
                ),
                loaded=True,
                capabilities=provider.capabilities(),
                safety_limitations=[
                    "not validated for clinical care",
                    "not for diagnosis, prescribing, dosing, or emergency triage",
                    "requires human review in sensitive workflows",
                ],
            )
        ]
        for registered in registry.list():
            models.append(
                ModelInfo(
                    model=ModelIdentity(
                        model_id=registered.manifest.model_id,
                        provider=ModelProviderType(settings.model_provider),
                        artifact_version=registered.manifest.artifact_version,
                    ),
                    loaded=False,
                    artifact_version=registered.manifest.artifact_version,
                    quantization=registered.manifest.quantization,
                    license=registered.manifest.license,
                    capabilities=provider.capabilities() if registered.valid else [],
                    safety_limitations=registered.manifest.safety_limitations + registered.integrity_errors,
                )
            )
        return models

    @app.post("/v1/generate", response_model=GenerationResponse, tags=["generation"])
    async def generate(
        payload: GenerateRequest,
        request: Request,
        identity: APIKeyIdentity = Depends(inference_identity),
    ) -> GenerationResponse:
        return await execute_generation(payload, request, identity)

    @app.post("/v1/generate/stream", tags=["generation"])
    async def generate_stream(
        payload: GenerateRequest,
        request: Request,
        identity: APIKeyIdentity = Depends(inference_identity),
    ) -> StreamingResponse:
        await enforce_rate_limit(identity)
        request_id = getattr(request.state, "request_id", None)

        async def events() -> AsyncIterator[str]:
            index = 0
            try:
                async with generation_semaphore:
                    async for token, final in service.stream_generation_events(
                        payload, request_id=request_id
                    ):
                        if token:
                            yield (
                                "data: "
                                + json.dumps(
                                    {"type": "token", "text": token, "index": index}, ensure_ascii=False
                                )
                                + "\n\n"
                            )
                            index += 1
                        if final is not None:
                            yield (
                                "data: "
                                + json.dumps(
                                    {"type": "complete", "response": final.model_dump(mode="json")},
                                    ensure_ascii=False,
                                )
                                + "\n\n"
                            )
                            audit_logger.append(
                                event_type="inference",
                                tenant_id=identity.tenant_id,
                                actor_key_id=identity.key_id,
                                action="generate_stream",
                                resource=payload.task_type.value,
                                status="success",
                                metadata={
                                    "request_id": request_id,
                                    "model_id": final.model.model_id,
                                    "input_sha256": sha256_text(payload.prompt),
                                    "output_sha256": sha256_text(final.text),
                                    "usage": final.usage.model_dump(mode="json"),
                                    "safety_action": final.safety.action.value,
                                },
                            )
            except Exception as exc:
                payload_out = {
                    "type": "error",
                    "error": {"code": exc.__class__.__name__, "message": "stream failed"},
                }
                yield "data: " + json.dumps(payload_out, ensure_ascii=False) + "\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    @app.post("/v1/extractions/pico", response_model=StructuredTaskResponse, tags=["structured tasks"])
    async def extract_pico(
        payload: StructuredTaskRequest,
        request: Request,
        identity: APIKeyIdentity = Depends(inference_identity),
    ) -> StructuredTaskResponse:
        return await execute_structured(
            TaskType.PICO_EXTRACTION,
            payload.input_text,
            payload.context,
            payload.model_id,
            payload.parameters,
            request,
            identity,
        )

    @app.post(
        "/v1/summarizations/biomedical", response_model=StructuredTaskResponse, tags=["structured tasks"]
    )
    async def summarize_biomedical(
        payload: StructuredTaskRequest,
        request: Request,
        identity: APIKeyIdentity = Depends(inference_identity),
    ) -> StructuredTaskResponse:
        return await execute_structured(
            TaskType.BIOMEDICAL_SUMMARIZATION,
            payload.input_text,
            payload.context,
            payload.model_id,
            payload.parameters,
            request,
            identity,
        )

    @app.post("/v1/qa/drug-label", response_model=StructuredTaskResponse, tags=["structured tasks"])
    async def drug_label_qa(
        payload: DrugLabelQARequest,
        request: Request,
        identity: APIKeyIdentity = Depends(inference_identity),
    ) -> StructuredTaskResponse:
        return await execute_structured(
            TaskType.DRUG_LABEL_QA,
            payload.question,
            payload.label_sections,
            payload.model_id,
            payload.parameters,
            request,
            identity,
        )

    @app.post("/v1/notes/structure", response_model=StructuredTaskResponse, tags=["structured tasks"])
    async def structure_note(
        payload: StructuredTaskRequest,
        request: Request,
        identity: APIKeyIdentity = Depends(inference_identity),
    ) -> StructuredTaskResponse:
        return await execute_structured(
            TaskType.CLINICAL_NOTE_STRUCTURING,
            payload.input_text,
            payload.context,
            payload.model_id,
            payload.parameters,
            request,
            identity,
        )

    @app.post("/v1/trials/eligibility", response_model=StructuredTaskResponse, tags=["structured tasks"])
    async def trial_eligibility(
        payload: StructuredTaskRequest,
        request: Request,
        identity: APIKeyIdentity = Depends(inference_identity),
    ) -> StructuredTaskResponse:
        return await execute_structured(
            TaskType.TRIAL_ELIGIBILITY_EXTRACTION,
            payload.input_text,
            payload.context,
            payload.model_id,
            payload.parameters,
            request,
            identity,
        )

    @app.post("/v1/responses/evidence", response_model=StructuredTaskResponse, tags=["structured tasks"])
    async def evidence_response(
        payload: StructuredTaskRequest,
        request: Request,
        identity: APIKeyIdentity = Depends(inference_identity),
    ) -> StructuredTaskResponse:
        return await execute_structured(
            TaskType.EVIDENCE_RESPONSE,
            payload.input_text,
            payload.context,
            payload.model_id,
            payload.parameters,
            request,
            identity,
        )

    return app


app = create_app()


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "medslm_foundry.serving.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        access_log=False,
    )


if __name__ == "__main__":
    main()
