import asyncio
import json

import httpx
import pytest

from medslm_foundry.core.config import Settings
from medslm_foundry.profiling.benchmark import (
    ServingBenchmarkConfig,
    render_benchmark_report,
    run_serving_benchmark,
    write_benchmark_result,
)
from medslm_foundry.profiling.cost import (
    cost_per_million_requests,
    gpu_hourly_cost_per_request,
    token_cost,
    utilization_adjusted_cost,
)
from medslm_foundry.profiling.gpu import gpu_environment_report, query_gpus
from medslm_foundry.serving.app import create_app
from medslm_foundry.serving.providers.mock import MockProvider


def run(coro):
    return asyncio.run(coro)


def asgi_benchmark_app(monkeypatch):
    app = create_app(
        settings=Settings(environment="test", auth_disabled=True, enable_audit_log=False),
        provider=MockProvider(latency_ms=0),
    )
    real_async_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.ASGITransport(app=app)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    return app


@pytest.mark.parametrize("stream", [False, True])
def test_serving_benchmark_aggregates_latency_throughput_and_cost(monkeypatch, tmp_path, stream):
    asgi_benchmark_app(monkeypatch)
    config = ServingBenchmarkConfig(
        base_url="http://testserver",
        prompts=["hello benchmark"],
        total_requests=4,
        concurrency=2,
        warmup_requests=1,
        max_tokens=32,
        stream=stream,
    )
    result = run(run_serving_benchmark(config))
    assert result.total_requests == 4
    assert result.successful_requests == 4
    assert result.failed_requests == 0
    assert result.latency_p50_ms >= 0
    assert result.output_tokens_per_second > 0
    if stream:
        assert result.ttft_p50_ms is not None

    rendered = render_benchmark_report(result)
    assert "Inference Benchmark Report" in rendered
    json_path, markdown_path = write_benchmark_result(result, tmp_path, "bench")
    assert json_path.exists()
    assert markdown_path.exists()
    written = json.loads(json_path.read_text(encoding="utf-8"))
    assert written["successful_requests"] == 4


def test_inference_cost_model_validation_and_arithmetic():
    assert token_cost(1_000_000, 500_000, 2.0, 10.0) == pytest.approx(7.0)
    assert cost_per_million_requests(0.002) == pytest.approx(2000.0)
    assert gpu_hourly_cost_per_request(4.0, 1000, gpu_count=2) == pytest.approx(0.008)
    assert utilization_adjusted_cost(4.0, 1000, 0.5) == pytest.approx(0.008)
    with pytest.raises(ValueError):
        cost_per_million_requests(-1)
    with pytest.raises(ValueError):
        gpu_hourly_cost_per_request(1.0, 0)
    with pytest.raises(ValueError):
        utilization_adjusted_cost(1.0, 100, 0)


def test_gpu_environment_report_is_explicit_on_cpu_or_inventory_on_gpu():
    snapshots = query_gpus()
    report = gpu_environment_report()
    assert report["gpu_count"] == len(snapshots)
    assert isinstance(report["gpus"], list)
    assert "measurement_note" in report
