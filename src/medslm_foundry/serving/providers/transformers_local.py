"""Local Transformers model provider."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from typing import Any, cast

from medslm_foundry.core.errors import ConfigurationError, ProviderError, ProviderTimeout
from medslm_foundry.schemas.common import ModelProviderType, TaskType
from medslm_foundry.schemas.serving import GenerateRequest
from medslm_foundry.serving.prompting import extract_json_object
from medslm_foundry.serving.providers.base import ModelProvider, ProviderGenerationResult, ProviderStreamEvent


class TransformersLocalProvider(ModelProvider):
    """Thread-safe lazy local Hugging Face causal-LM provider.

    This provider is a correct baseline, not an optimized inference engine. Use vLLM,
    ONNX Runtime, or TensorRT-LLM benchmarking for production serving decisions.
    """

    provider_type = ModelProviderType.TRANSFORMERS

    def __init__(
        self,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        device: str | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.revision = revision
        self.device = device
        self.timeout_seconds = timeout_seconds
        self.default_model_id = model_name_or_path
        self._model: Any = None
        self._tokenizer: Any = None
        self._load_lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ConfigurationError(
                    "local serving requires optional dependencies: pip install 'medslm-foundry[serve-local]'"
                ) from exc
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, revision=self.revision)
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = cast(
                Any,
                AutoModelForCausalLM.from_pretrained(
                    self.model_name_or_path,
                    revision=self.revision,
                    torch_dtype="auto",
                ),
            ).to(device)
            self._model.eval()
            self._device = device

    def _generate_sync(self, request: GenerateRequest) -> ProviderGenerationResult:
        self._load()
        import torch

        started = time.perf_counter()
        encoded = self._tokenizer(request.prompt, return_tensors="pt").to(self._device)
        input_tokens = int(encoded["input_ids"].shape[-1])
        do_sample = request.parameters.temperature > 0
        try:
            with torch.no_grad():
                output_ids = self._model.generate(
                    **encoded,
                    max_new_tokens=request.parameters.max_tokens,
                    temperature=request.parameters.temperature if do_sample else None,
                    top_p=request.parameters.top_p if do_sample else None,
                    do_sample=do_sample,
                    pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                )
        except torch.cuda.OutOfMemoryError as exc:
            raise ProviderError("local model generation exhausted GPU memory") from exc
        except Exception as exc:
            raise ProviderError(f"local model generation failed: {exc.__class__.__name__}") from exc
        completion_ids = output_ids[0, input_tokens:]
        text = str(self._tokenizer.decode(completion_ids, skip_special_tokens=True)).strip()
        structured = None
        if text.startswith("{") or "```json" in text:
            try:
                structured = extract_json_object(text)
            except Exception:
                structured = None
        latency = (time.perf_counter() - started) * 1000
        return ProviderGenerationResult(
            text=text,
            structured_output=structured,
            model_id=request.model_id or self.default_model_id,
            provider=self.provider_type,
            input_tokens=input_tokens,
            output_tokens=int(completion_ids.shape[-1]),
            latency_ms=latency,
        )

    async def generate(self, request: GenerateRequest) -> ProviderGenerationResult:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._generate_sync, request), timeout=self.timeout_seconds
            )
        except TimeoutError as exc:
            raise ProviderTimeout("local model generation timed out") from exc

    async def stream(self, request: GenerateRequest) -> AsyncIterator[ProviderStreamEvent]:
        # Baseline provider does not implement token-by-token decoding. Returning one
        # measured chunk preserves API semantics without pretending to be optimized.
        result = await self.generate(request)
        yield ProviderStreamEvent(text=result.text, index=0)
        yield ProviderStreamEvent(text="", index=1, done=True, finish_reason=result.finish_reason)

    async def health(self) -> dict[str, str]:
        return {
            "status": "ok",
            "provider": self.provider_type.value,
            "model_id": self.default_model_id,
            "loaded": str(self._model is not None).lower(),
        }

    def capabilities(self) -> list[TaskType]:
        return list(TaskType)

    async def close(self) -> None:
        self._model = None
        self._tokenizer = None
