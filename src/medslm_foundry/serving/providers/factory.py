"""Provider construction from runtime settings."""

from __future__ import annotations

from medslm_foundry.core.config import Settings
from medslm_foundry.core.errors import ConfigurationError
from medslm_foundry.schemas.common import ModelProviderType
from medslm_foundry.serving.providers.base import ModelProvider
from medslm_foundry.serving.providers.mock import MockProvider
from medslm_foundry.serving.providers.openai_compatible import OpenAICompatibleProvider
from medslm_foundry.serving.providers.transformers_local import TransformersLocalProvider


def create_provider(settings: Settings) -> ModelProvider:
    if settings.model_provider == "mock":
        return MockProvider(settings.model_id)
    if settings.model_provider == "transformers":
        if not settings.model_path:
            raise ConfigurationError("MEDSLM_MODEL_PATH is required for transformers provider")
        return TransformersLocalProvider(
            settings.model_path,
            revision=settings.model_revision,
            timeout_seconds=settings.provider_timeout_seconds,
        )
    if settings.model_provider == "vllm":
        return OpenAICompatibleProvider(
            settings.vllm_base_url,
            settings.model_id,
            api_key=settings.provider_api_key.get_secret_value() if settings.provider_api_key else None,
            timeout_seconds=settings.provider_timeout_seconds,
            provider_type=ModelProviderType.VLLM,
        )
    if settings.model_provider == "openai_compatible":
        return OpenAICompatibleProvider(
            settings.vllm_base_url,
            settings.model_id,
            api_key=settings.provider_api_key.get_secret_value() if settings.provider_api_key else None,
            timeout_seconds=settings.provider_timeout_seconds,
            provider_type=ModelProviderType.OPENAI_COMPATIBLE,
        )
    raise ConfigurationError(f"unsupported provider: {settings.model_provider}")
