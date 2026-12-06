"""Tenant-aware fixed-window rate limiting."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from medslm_foundry.core.errors import ConfigurationError


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_seconds: float
    limit: int


class RateLimiter(ABC):
    @abstractmethod
    async def acquire(self, key: str, *, cost: int = 1) -> RateLimitResult: ...


class InMemoryRateLimiter(RateLimiter):
    """Per-process fixed-window limiter.

    Correct for a single process and tests. Multi-replica production deployments must
    use the Redis backend or an externally managed API gateway limiter.
    """

    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._buckets: dict[str, tuple[float, int]] = {}
        self._lock = asyncio.Lock()

    async def acquire(self, key: str, *, cost: int = 1) -> RateLimitResult:
        now = time.monotonic()
        async with self._lock:
            reset_at, count = self._buckets.get(key, (now + self.window_seconds, 0))
            if now >= reset_at:
                reset_at = now + self.window_seconds
                count = 0
            allowed = count + cost <= self.limit
            if allowed:
                count += cost
            self._buckets[key] = (reset_at, count)
            return RateLimitResult(
                allowed=allowed,
                remaining=max(self.limit - count, 0),
                retry_after_seconds=max(reset_at - now, 0.0),
                limit=self.limit,
            )


class RedisRateLimiter(RateLimiter):
    """Atomic Redis fixed-window limiter suitable for multi-replica deployments."""

    _script = """
local current = redis.call('INCRBY', KEYS[1], ARGV[1])
if tonumber(current) == tonumber(ARGV[1]) then
  redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
local ttl = redis.call('PTTL', KEYS[1])
return {current, ttl}
"""

    def __init__(self, redis_url: str, limit: int, window_seconds: float) -> None:
        try:
            import redis.asyncio as redis
        except ImportError as exc:
            raise ConfigurationError(
                "redis rate limiting requires pip install 'medslm-foundry[redis]'"
            ) from exc
        self._redis = redis.from_url(redis_url, decode_responses=True)  # type: ignore[no-untyped-call]
        self.limit = limit
        self.window_ms = int(window_seconds * 1000)

    async def acquire(self, key: str, *, cost: int = 1) -> RateLimitResult:
        namespaced = f"medslm:rate_limit:{key}"
        current, ttl = await self._redis.eval(self._script, 1, namespaced, str(cost), str(self.window_ms))
        current_int = int(current)
        allowed = current_int <= self.limit
        return RateLimitResult(
            allowed=allowed,
            remaining=max(self.limit - current_int, 0),
            retry_after_seconds=max(int(ttl), 0) / 1000,
            limit=self.limit,
        )

    async def close(self) -> None:
        await self._redis.aclose()


def create_rate_limiter(backend: str, *, limit: int, window_seconds: float, redis_url: str) -> RateLimiter:
    if backend == "memory":
        return InMemoryRateLimiter(limit, window_seconds)
    if backend == "redis":
        return RedisRateLimiter(redis_url, limit, window_seconds)
    raise ConfigurationError(f"unsupported rate-limit backend: {backend}")
