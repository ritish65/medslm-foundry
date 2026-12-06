import asyncio
import json
import time

import httpx
import pytest

from medslm_foundry.core.config import Settings
from medslm_foundry.core.errors import (
    ConfigurationError,
    ProviderError,
    ProviderTimeout,
    ValidationFailure,
)
from medslm_foundry.schemas.common import ModelProviderType
from medslm_foundry.schemas.serving import GenerateRequest
from medslm_foundry.serving.prompting import build_freeform_prompt, extract_json_object
from medslm_foundry.serving.providers.factory import create_provider
from medslm_foundry.serving.providers.mock import MockProvider
from medslm_foundry.serving.providers.openai_compatible import OpenAICompatibleProvider
from medslm_foundry.serving.providers.transformers_local import TransformersLocalProvider


def run(coro):
    return asyncio.run(coro)


def test_extract_json_object_handles_fencing_nested_strings_and_trailing_text():
    payload = {"answer": 'nested } brace in "string"', "citations": [{"passage_id": "p1"}]}
    text = "```json\n" + json.dumps(payload) + "\n```\ntrailing"
    assert extract_json_object(text) == payload
    assert extract_json_object('prefix {"a": {"b": 1}} suffix') == {"a": {"b": 1}}
    with pytest.raises(ValidationFailure, match="unterminated"):
        extract_json_object('{"a": "unclosed"')
    with pytest.raises(ValidationFailure, match="did not contain"):
        extract_json_object("no object")


def test_freeform_prompt_separates_user_request_and_evidence():
    prompt = build_freeform_prompt("Summarize this evidence", [], require_citations=True)
    assert "User request:" in prompt
    assert "Cite evidence ids inline" in prompt
    assert "No external evidence passages supplied" in prompt


def test_provider_factory_constructs_mock_and_authenticated_openai_compatible_provider():
    mock = create_provider(Settings(environment="test", model_provider="mock", model_id="unit-mock"))
    assert isinstance(mock, MockProvider)
    settings = Settings(
        environment="test",
        model_provider="openai_compatible",
        model_id="remote-model",
        provider_api_key="secret-provider-key",
    )
    provider = create_provider(settings)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.provider_type == ModelProviderType.OPENAI_COMPATIBLE
    assert provider._client.headers["authorization"] == "Bearer secret-provider-key"
    run(provider.close())


def test_provider_factory_requires_model_path_for_transformers():
    with pytest.raises(ConfigurationError, match="MODEL_PATH"):
        create_provider(Settings(environment="test", model_provider="transformers"))


def openai_provider(handler):
    transport = httpx.MockTransport(handler)
    provider = OpenAICompatibleProvider(
        "http://vllm.test/v1", "remote-model", api_key="key", timeout_seconds=1
    )
    provider._client = httpx.AsyncClient(transport=transport, timeout=1)
    return provider


def test_openai_compatible_generate_parses_completion_and_usage():
    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content.decode())
        assert payload["model"] == "remote-model"
        assert payload["stream"] is False
        return httpx.Response(
            200,
            json={
                "model": "remote-model",
                "choices": [{"message": {"content": '{"answer":"ok"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 5},
            },
        )

    provider = openai_provider(handler)
    result = run(provider.generate(GenerateRequest(prompt="hello")))
    assert result.text == '{"answer":"ok"}'
    assert result.input_tokens == 11
    assert result.output_tokens == 5
    assert result.finish_reason == "stop"
    run(provider.close())


def test_openai_compatible_generate_errors_are_controlled():
    provider = openai_provider(lambda request: httpx.Response(500, json={"error": "backend"}))
    with pytest.raises(ProviderError, match="HTTP 500"):
        run(provider.generate(GenerateRequest(prompt="hello")))
    run(provider.close())

    provider = openai_provider(lambda request: httpx.Response(200, content=b"not-json"))
    with pytest.raises(ProviderError, match="non-JSON"):
        run(provider.generate(GenerateRequest(prompt="hello")))
    run(provider.close())

    provider = openai_provider(lambda request: httpx.Response(200, json={"unexpected": True}))
    with pytest.raises(ProviderError, match="malformed"):
        run(provider.generate(GenerateRequest(prompt="hello")))
    run(provider.close())


def test_openai_compatible_stream_parses_server_sent_events():
    content = (
        'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request):
        payload = json.loads(request.content.decode())
        assert payload["stream"] is True
        return httpx.Response(200, text=content, headers={"content-type": "text/event-stream"})

    provider = openai_provider(handler)

    async def collect():
        return [event async for event in provider.stream(GenerateRequest(prompt="hello"))]

    events = run(collect())
    assert [event.text for event in events[:2]] == ["hello", " world"]
    assert events[-1].done
    assert events[-1].finish_reason == "stop"
    run(provider.close())


def test_transformers_local_timeout_is_controlled(monkeypatch):
    provider = TransformersLocalProvider("unused", timeout_seconds=0.01)

    def slow_generate(request):
        time.sleep(0.05)
        raise AssertionError("timeout test should not complete generation")

    monkeypatch.setattr(provider, "_generate_sync", slow_generate)
    with pytest.raises(ProviderTimeout, match="timed out"):
        run(provider.generate(GenerateRequest(prompt="hello")))
    assert run(provider.health())["loaded"] == "false"
