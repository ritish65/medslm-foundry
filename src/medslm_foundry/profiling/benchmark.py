"""HTTP inference benchmark harness for TTFT, latency, throughput, and cost."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import Field, SecretStr

from medslm_foundry.core.utils import atomic_write_json, percentile, utcnow_iso
from medslm_foundry.schemas.common import StrictModel


class ServingBenchmarkConfig(StrictModel):
    base_url: str
    api_key: SecretStr | None = None
    endpoint: str = "/v1/generate"
    stream_endpoint: str = "/v1/generate/stream"
    prompts: list[str] = Field(min_length=1)
    total_requests: int = Field(default=100, ge=1)
    concurrency: int = Field(default=8, ge=1, le=256)
    warmup_requests: int = Field(default=5, ge=0)
    max_tokens: int = Field(default=128, ge=1, le=4096)
    timeout_seconds: float = Field(default=60.0, gt=0)
    stream: bool = False
    task_type: str = "free_generation"


class RequestMeasurement(StrictModel):
    status_code: int
    latency_ms: float
    ttft_ms: float | None = None
    output_tokens: int = 0
    input_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None


class ServingBenchmarkResult(StrictModel):
    started_at: str
    elapsed_seconds: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    concurrency: int
    stream: bool
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    throughput_requests_per_second: float
    output_tokens_per_second: float
    mean_cost_usd_per_request: float
    cost_per_million_requests: float
    errors: dict[str, int] = Field(default_factory=dict)
    hardware_context: dict[str, Any] = Field(default_factory=dict)


def _headers(config: ServingBenchmarkConfig) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    if config.api_key:
        headers["x-api-key"] = config.api_key.get_secret_value()
    return headers


def _payload(config: ServingBenchmarkConfig, prompt: str) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "task_type": config.task_type,
        "parameters": {"max_tokens": config.max_tokens, "temperature": 0.0, "top_p": 1.0, "stop": []},
    }


async def _measure_nonstream(
    client: httpx.AsyncClient, config: ServingBenchmarkConfig, prompt: str
) -> RequestMeasurement:
    started = time.perf_counter()
    try:
        response = await client.post(
            config.base_url.rstrip("/") + config.endpoint, json=_payload(config, prompt)
        )
        latency = (time.perf_counter() - started) * 1000
        usage: dict[str, Any] = {}
        if response.headers.get("content-type", "").startswith("application/json"):
            usage = response.json().get("usage", {}) if response.status_code < 500 else {}
        error = None if response.is_success else f"http_{response.status_code}"
        return RequestMeasurement(
            status_code=response.status_code,
            latency_ms=latency,
            ttft_ms=None,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=float(usage.get("estimated_cost_usd") or 0.0),
            error=error,
        )
    except Exception as exc:
        return RequestMeasurement(
            status_code=0,
            latency_ms=(time.perf_counter() - started) * 1000,
            error=exc.__class__.__name__,
        )


async def _measure_stream(
    client: httpx.AsyncClient, config: ServingBenchmarkConfig, prompt: str
) -> RequestMeasurement:
    started = time.perf_counter()
    ttft: float | None = None
    output_text_parts: list[str] = []
    status_code = 0
    error: str | None = None
    usage: dict[str, Any] = {}
    try:
        async with client.stream(
            "POST",
            config.base_url.rstrip("/") + config.stream_endpoint,
            json=_payload(config, prompt),
        ) as response:
            status_code = response.status_code
            if not response.is_success:
                error = f"http_{response.status_code}"
                await response.aread()
            else:
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    if ttft is None:
                        ttft = (time.perf_counter() - started) * 1000
                    data = line.removeprefix("data:").strip()
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "token":
                        output_text_parts.append(str(event.get("text") or ""))
                    elif event.get("type") == "complete":
                        usage = event.get("response", {}).get("usage", {}) or {}
    except Exception as exc:
        error = exc.__class__.__name__
    latency = (time.perf_counter() - started) * 1000
    return RequestMeasurement(
        status_code=status_code,
        latency_ms=latency,
        ttft_ms=ttft,
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or max(1, len("".join(output_text_parts)) // 4)),
        cost_usd=float(usage.get("estimated_cost_usd") or 0.0),
        error=error,
    )


async def run_serving_benchmark(config: ServingBenchmarkConfig) -> ServingBenchmarkResult:
    """Run a concurrency-controlled benchmark.

    TTFT is meaningful only in streaming mode. Non-streaming deployments should use the
    streaming endpoint for TTFT even if production clients consume non-streaming responses.
    """

    headers = _headers(config)
    timeout = httpx.Timeout(config.timeout_seconds)
    started_at = utcnow_iso()
    semaphore = asyncio.Semaphore(config.concurrency)
    async with httpx.AsyncClient(headers=headers, timeout=timeout, follow_redirects=True) as client:

        async def one(index: int) -> RequestMeasurement:
            prompt = config.prompts[index % len(config.prompts)]
            async with semaphore:
                if config.stream:
                    return await _measure_stream(client, config, prompt)
                return await _measure_nonstream(client, config, prompt)

        # Warm-up is intentionally excluded from reported metrics.
        if config.warmup_requests:
            await asyncio.gather(*(one(index) for index in range(config.warmup_requests)))
        started = time.perf_counter()
        measurements = await asyncio.gather(*(one(index) for index in range(config.total_requests)))
        elapsed = time.perf_counter() - started

    latencies = [measurement.latency_ms for measurement in measurements]
    ttfts = [measurement.ttft_ms for measurement in measurements if measurement.ttft_ms is not None]
    errors: dict[str, int] = {}
    for measurement in measurements:
        if measurement.error:
            errors[measurement.error] = errors.get(measurement.error, 0) + 1
    successful = sum(
        1 for measurement in measurements if not measurement.error and 200 <= measurement.status_code < 300
    )
    output_tokens = sum(measurement.output_tokens for measurement in measurements)
    total_cost = sum(measurement.cost_usd for measurement in measurements)
    mean_cost = total_cost / max(len(measurements), 1)

    try:
        from medslm_foundry.profiling.gpu import gpu_environment_report

        hardware_context = gpu_environment_report()
    except Exception:
        hardware_context = {}

    return ServingBenchmarkResult(
        started_at=started_at,
        elapsed_seconds=elapsed,
        total_requests=len(measurements),
        successful_requests=successful,
        failed_requests=len(measurements) - successful,
        concurrency=config.concurrency,
        stream=config.stream,
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        latency_p99_ms=percentile(latencies, 99),
        ttft_p50_ms=percentile(ttfts, 50) if ttfts else None,
        ttft_p95_ms=percentile(ttfts, 95) if ttfts else None,
        throughput_requests_per_second=len(measurements) / max(elapsed, 1e-9),
        output_tokens_per_second=output_tokens / max(elapsed, 1e-9),
        mean_cost_usd_per_request=mean_cost,
        cost_per_million_requests=mean_cost * 1_000_000,
        errors=errors,
        hardware_context=hardware_context,
    )


def render_benchmark_report(
    result: ServingBenchmarkResult, *, title: str = "Inference Benchmark Report"
) -> str:
    return f"""# {title}

- Started: `{result.started_at}`
- Requests: {result.successful_requests}/{result.total_requests} successful
- Concurrency: {result.concurrency}
- Streaming: `{str(result.stream).lower()}`
- Elapsed seconds: {result.elapsed_seconds:.3f}

| Metric | Value |
|---|---:|
| Latency p50 ms | {result.latency_p50_ms:.2f} |
| Latency p95 ms | {result.latency_p95_ms:.2f} |
| Latency p99 ms | {result.latency_p99_ms:.2f} |
| TTFT p50 ms | {result.ttft_p50_ms if result.ttft_p50_ms is not None else "not measured"} |
| TTFT p95 ms | {result.ttft_p95_ms if result.ttft_p95_ms is not None else "not measured"} |
| Throughput req/s | {result.throughput_requests_per_second:.2f} |
| Output tokens/s | {result.output_tokens_per_second:.2f} |
| Mean cost/request USD | {result.mean_cost_usd_per_request:.8f} |
| Cost/million requests USD | {result.cost_per_million_requests:.2f} |

Errors: `{result.errors}`

Hardware context:

```json
{json.dumps(result.hardware_context, indent=2, sort_keys=True)}
```

Benchmark interpretation requires model/version, decoding configuration, prompt lengths, hardware, driver/runtime versions, and quality results. Do not compare latency numbers across different quality configurations without reporting quality degradation.
"""


def write_benchmark_result(
    result: ServingBenchmarkResult, output_dir: str | Path, name: str = "serving_benchmark"
) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / f"{name}.json"
    markdown_path = output / f"{name}.md"
    atomic_write_json(json_path, result.model_dump(mode="json"))
    markdown_path.write_text(render_benchmark_report(result), encoding="utf-8", newline="\n")
    return json_path, markdown_path
