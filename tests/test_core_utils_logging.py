import json
import logging

import pytest

from medslm_foundry.core.logging import JsonFormatter, log_extra, redact_secrets
from medslm_foundry.core.utils import (
    atomic_write_json,
    batched,
    canonical_json,
    ensure_directory,
    percentile,
    seeded_shuffle,
    sha256_file,
    sha256_json,
    stable_id,
    utcnow_iso,
)
from medslm_foundry.serving.audit import AuditLogger


def test_atomic_json_hashes_and_deterministic_helpers(tmp_path):
    target = tmp_path / "nested" / "value.json"
    atomic_write_json(target, {"b": 1, "a": "x"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": "x", "b": 1}
    assert sha256_file(target) == sha256_file(target)
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert sha256_json({"a": 1}) == sha256_json({"a": 1})
    assert stable_id("a", 1) == stable_id("a", 1)
    assert utcnow_iso().endswith("Z")
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValueError):
        list(batched([1], 0))
    assert sorted(seeded_shuffle([1, 2, 3], 17)) == [1, 2, 3]
    assert seeded_shuffle([1, 2, 3, 4], 17) == seeded_shuffle([1, 2, 3, 4], 17)
    assert percentile([], 95) == 0.0
    assert percentile([10, 20, 30], 50) == 20
    with pytest.raises(ValueError):
        percentile([1], 101)
    assert ensure_directory(tmp_path / "new" / "dir").is_dir()


def test_secret_redaction_covers_assignments_bearers_and_nested_fields():
    payload = {
        "api_key": "abc",
        "nested": {"note": "token=abc123 Authorization: Bearer very-secret"},
        "items": ["password=hunter2"],
    }
    redacted = redact_secrets(payload)
    assert redacted["api_key"] == "<redacted>"
    assert "abc123" not in json.dumps(redacted)
    assert "very-secret" not in json.dumps(redacted)
    assert "hunter2" not in json.dumps(redacted)
    assert redact_secrets(("token=abc",)) == ("token=<redacted>",)


def test_json_formatter_includes_prefixed_redacted_fields():
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
    for key, value in log_extra(api_key="secret", path="/v1/test").items():
        setattr(record, key, value)
    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "hello"
    assert payload["api_key"] == "<redacted>"
    assert payload["path"] == "/v1/test"


def test_audit_chain_links_records_and_rejects_corrupt_existing_log(tmp_path):
    path = tmp_path / "audit.jsonl"
    audit = AuditLogger(path)
    first = audit.append(
        event_type="inference",
        tenant_id="tenant",
        actor_key_id="key",
        action="generate",
        resource="task",
        status="success",
        metadata={"api_key": "must-redact"},
    )
    second = audit.append(
        event_type="inference",
        tenant_id="tenant",
        actor_key_id="key",
        action="generate",
        resource="task",
        status="success",
    )
    assert first and second
    assert second["previous_hash"] == first["record_hash"]
    assert first["metadata"]["api_key"] == "<redacted>"

    reloaded = AuditLogger(path)
    assert reloaded._last_hash == second["record_hash"]
    path.write_text('{"record_hash":"not-a-valid-chain"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        AuditLogger(path)
