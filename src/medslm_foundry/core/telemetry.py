"""Prometheus metrics and lightweight request telemetry."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

try:
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
except ImportError:  # pragma: no cover - dependency is required, fallback protects embedded use
    CollectorRegistry = None  # type: ignore[assignment,misc]
    Counter = Gauge = Histogram = None  # type: ignore[assignment,misc]


class Metrics:
    """Application metrics isolated in a per-app registry to make tests repeatable."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and CollectorRegistry is not None
        self.registry = CollectorRegistry() if self.enabled else None
        if not self.enabled:
            return
        self.http_requests = Counter(
            "medslm_http_requests_total",
            "HTTP requests",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.http_request_duration = Histogram(
            "medslm_http_request_duration_seconds",
            "HTTP request duration",
            ["method", "path"],
            registry=self.registry,
        )
        self.generation_requests = Counter(
            "medslm_generation_requests_total",
            "Generation requests",
            ["provider", "model", "task", "status"],
            registry=self.registry,
        )
        self.generation_duration = Histogram(
            "medslm_generation_duration_seconds",
            "Generation duration",
            ["provider", "model", "task"],
            registry=self.registry,
        )
        self.tokens = Counter(
            "medslm_tokens_total",
            "Tokens processed",
            ["provider", "model", "direction"],
            registry=self.registry,
        )
        self.cost = Counter(
            "medslm_estimated_cost_usd_total",
            "Estimated inference cost in USD",
            ["provider", "model"],
            registry=self.registry,
        )
        self.active_requests = Gauge(
            "medslm_active_generation_requests",
            "Active generation requests",
            registry=self.registry,
        )

    def observe_http(self, method: str, path: str, status: int, duration: float) -> None:
        if not self.enabled:
            return
        self.http_requests.labels(method, path, str(status)).inc()
        self.http_request_duration.labels(method, path).observe(duration)

    def observe_generation(
        self,
        *,
        provider: str,
        model: str,
        task: str,
        status: str,
        duration: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        if not self.enabled:
            return
        self.generation_requests.labels(provider, model, task, status).inc()
        self.generation_duration.labels(provider, model, task).observe(duration)
        if input_tokens:
            self.tokens.labels(provider, model, "input").inc(input_tokens)
        if output_tokens:
            self.tokens.labels(provider, model, "output").inc(output_tokens)
        if cost_usd:
            self.cost.labels(provider, model).inc(cost_usd)

    @contextmanager
    def track_active_request(self) -> Iterator[None]:
        if self.enabled:
            self.active_requests.inc()
        try:
            yield
        finally:
            if self.enabled:
                self.active_requests.dec()


def monotonic_ms() -> float:
    return time.perf_counter() * 1000.0
