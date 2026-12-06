"""Tamper-evident append-only audit logging.

Audit records contain hashes of sensitive content rather than raw prompts or model
outputs. The hash chain makes post-hoc unnoticed modification of committed records
harder, but organizations should still ship logs to immutable centralized storage.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from medslm_foundry.core.logging import redact_secrets
from medslm_foundry.core.utils import canonical_json, sha256_text, utcnow_iso


class AuditLogger:
    def __init__(self, path: str | Path, *, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self._lock = threading.Lock()
        self._last_hash = "0" * 64
        if enabled and self.path.exists():
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
                if lines:
                    self._last_hash = str(json.loads(lines[-1]).get("record_hash") or self._last_hash)
            except Exception as exc:
                # Do not silently use a corrupt audit chain. Require operator intervention.
                raise ValueError(f"audit log at {self.path} is unreadable or corrupt") from exc

    def append(
        self,
        *,
        event_type: str,
        tenant_id: str,
        actor_key_id: str,
        action: str,
        resource: str,
        status: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        safe_metadata = redact_secrets(metadata or {})
        record = {
            "timestamp": utcnow_iso(),
            "event_type": event_type,
            "tenant_id": tenant_id,
            "actor_key_id": actor_key_id,
            "action": action,
            "resource": resource,
            "status": status,
            "metadata": safe_metadata,
            "previous_hash": self._last_hash,
        }
        record_hash = sha256_text(canonical_json(record))
        record["record_hash"] = record_hash
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n")
            self._last_hash = record_hash
        return record


def content_hash(value: str | None) -> str | None:
    return sha256_text(value) if value is not None else None
