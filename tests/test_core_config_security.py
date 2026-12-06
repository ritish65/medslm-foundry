import json

import pytest

from medslm_foundry.core.config import Settings, load_yaml_config, write_yaml_config
from medslm_foundry.core.errors import AuthenticationError, ConfigurationError
from medslm_foundry.core.security import authenticate_api_key, hash_secret, parse_api_keys, require_roles
from medslm_foundry.core.utils import read_jsonl, sha256_text, write_jsonl


def test_jsonl_roundtrip_and_sha256(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [{"id": "a", "text": "hello"}, {"id": "b", "text": "world"}]
    assert write_jsonl(path, rows) == 2
    assert list(read_jsonl(path)) == rows
    assert sha256_text("hello") == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_yaml_config_roundtrip(tmp_path):
    path = tmp_path / "config.yaml"
    write_yaml_config(path, {"name": "demo", "enabled": True})
    assert load_yaml_config(path) == {"name": "demo", "enabled": True}


def test_parse_and_authenticate_api_key_without_plaintext_match():
    raw = json.dumps(
        [
            {
                "key_id": "key-1",
                "tenant_id": "tenant-a",
                "secret_sha256": hash_secret("test-secret"),
                "roles": ["reader"],
            }
        ]
    )
    entries = parse_api_keys(raw)
    identity = authenticate_api_key("Bearer test-secret", entries)
    assert identity.key_id == "key-1"
    assert identity.tenant_id == "tenant-a"
    require_roles(identity, "reader")
    with pytest.raises(AuthenticationError):
        authenticate_api_key("wrong-secret", entries)


def test_parse_api_keys_rejects_invalid_configuration():
    with pytest.raises(ConfigurationError):
        parse_api_keys('{"key_id":"not-a-list"}')
    with pytest.raises(ConfigurationError):
        parse_api_keys(
            '[{"key_id":"a","tenant_id":"t","secret":"x"},{"key_id":"a","tenant_id":"t","secret":"y"}]'
        )


def test_production_runtime_rejects_unsafe_escape_hatches():
    settings = Settings(environment="production", auth_disabled=True, model_provider="vllm")
    with pytest.raises(ValueError, match="authentication cannot be disabled"):
        settings.validate_runtime()
    settings = Settings(environment="production", model_provider="mock")
    with pytest.raises(ValueError, match="mock provider"):
        settings.validate_runtime()
