"""Runtime and file-backed configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Serving/runtime settings loaded from environment variables.

    Secrets are supplied through the environment or a secret manager; they are never
    read from repository files. `auth_disabled` is an explicit development-only
    escape hatch and is rejected when environment is production.
    """

    model_config = SettingsConfigDict(
        env_prefix="MEDSLM_", env_file=".env", extra="ignore", protected_namespaces=()
    )

    environment: Literal["development", "test", "staging", "production"] = "development"
    debug: bool = False
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"
    auth_disabled: bool = False
    api_keys_json: str = "[]"
    cors_origins: str = ""
    trusted_hosts: str = ""

    model_provider: Literal["mock", "transformers", "vllm", "openai_compatible"] = "mock"
    model_id: str = "medslm-dev"
    model_path: str | None = None
    model_revision: str | None = None
    vllm_base_url: str = "http://localhost:8001/v1"
    provider_timeout_seconds: float = 60.0
    provider_api_key: SecretStr | None = None
    max_concurrent_generations: int = 8

    artifact_root: Path = Path("artifacts/models")
    audit_log_path: Path = Path("logs/audit.jsonl")
    enable_audit_log: bool = True

    rate_limit_requests: int = 120
    rate_limit_window_seconds: float = 60.0
    rate_limit_backend: Literal["memory", "redis"] = "memory"
    redis_url: str = "redis://localhost:6379/0"

    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0

    metrics_enabled: bool = True
    max_prompt_chars: int = 64_000
    max_context_chars: int = 256_000

    @field_validator("api_keys_json")
    @classmethod
    def validate_api_keys_json(cls, value: str) -> str:
        import json

        try:
            parsed = json.loads(value or "[]")
        except json.JSONDecodeError as exc:
            raise ValueError("MEDSLM_API_KEYS_JSON must be valid JSON") from exc
        if not isinstance(parsed, list):
            raise ValueError("MEDSLM_API_KEYS_JSON must be a JSON list")
        return value or "[]"

    @field_validator("max_concurrent_generations", "rate_limit_requests")
    @classmethod
    def validate_positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be positive")
        return value

    def validate_runtime(self) -> None:
        if self.environment == "production":
            if self.auth_disabled:
                raise ValueError("authentication cannot be disabled in production")
            if self.model_provider == "mock":
                raise ValueError("mock provider cannot be used in production")
            import json

            try:
                configured_keys = json.loads(self.api_keys_json or "[]")
            except json.JSONDecodeError:
                configured_keys = []
            if not configured_keys:
                raise ValueError("production requires at least one configured API key")
            if self.rate_limit_backend == "memory":
                import warnings

                warnings.warn(
                    "in-memory rate limiting is per-process; use Redis for multi-replica production deployments",
                    RuntimeWarning,
                    stacklevel=2,
                )

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def trusted_host_list(self) -> list[str]:
        return [item.strip() for item in self.trusted_hosts.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_runtime()
    return settings


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"configuration at {path} must be a mapping")
    return data


def write_yaml_config(path: str | Path, config: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
