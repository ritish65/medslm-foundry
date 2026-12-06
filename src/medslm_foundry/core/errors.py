"""Typed application errors with HTTP-safe metadata."""

from __future__ import annotations

from typing import Any


class MedSLMError(Exception):
    """Base exception for controlled application failures."""

    code = "medslm_error"
    status_code = 500

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}


class ConfigurationError(MedSLMError):
    code = "configuration_error"
    status_code = 500


class ValidationFailure(MedSLMError):
    code = "validation_failure"
    status_code = 422


class AuthenticationError(MedSLMError):
    code = "authentication_error"
    status_code = 401


class AuthorizationError(MedSLMError):
    code = "authorization_error"
    status_code = 403


class RateLimitExceeded(MedSLMError):
    code = "rate_limit_exceeded"
    status_code = 429


class ProviderError(MedSLMError):
    code = "provider_error"
    status_code = 502


class ProviderTimeout(ProviderError):
    code = "provider_timeout"
    status_code = 504


class ModelArtifactError(MedSLMError):
    code = "model_artifact_error"
    status_code = 500


class SafetyIntervention(MedSLMError):
    code = "safety_intervention"
    status_code = 422


class DatasetError(MedSLMError):
    code = "dataset_error"
    status_code = 422


class CheckpointError(MedSLMError):
    code = "checkpoint_error"
    status_code = 500
