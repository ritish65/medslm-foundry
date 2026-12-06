"""Structured JSON logging with secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from typing import Any

_SECRET_ASSIGNMENT = re.compile(r"(?i)\b(api[_-]?key|authorization|token|secret|password)\s*=\s*([^\s,;]+)")
_BEARER = re.compile(r"(?i)bearer\s+[a-z0-9._\-+/=]+")
_SENSITIVE_KEY_MARKERS = ("secret", "token", "password", "authorization", "api_key")


def is_sensitive_key(key: str) -> bool:
    return any(marker in key.lower() for marker in _SENSITIVE_KEY_MARKERS)


def redact_secrets(value: Any) -> Any:
    if isinstance(value, str):
        redacted = _SECRET_ASSIGNMENT.sub(lambda match: f"{match.group(1)}=<redacted>", value)
        return _BEARER.sub("Bearer <redacted>", redacted)
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if is_sensitive_key(key):
                result[key] = "<redacted>"
            else:
                result[key] = redact_secrets(item)
        return result
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item) for item in value)
    return value


class JsonFormatter(logging.Formatter):
    """Minimal JSON formatter that never serializes secrets in structured fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat().replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key.startswith("medslm_"):
                field_name = key.removeprefix("medslm_")
                payload[field_name] = "<redacted>" if is_sensitive_key(field_name) else redact_secrets(value)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO", *, json_output: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        JsonFormatter()
        if json_output
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_extra(**kwargs: Any) -> dict[str, Any]:
    """Prefix structured keys so the formatter can distinguish them safely."""

    return {f"medslm_{key}": value for key, value in kwargs.items()}
