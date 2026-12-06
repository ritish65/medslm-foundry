"""API-key authentication and role authorization helpers."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterable
from dataclasses import dataclass

from medslm_foundry.core.errors import AuthenticationError, AuthorizationError, ConfigurationError


@dataclass(frozen=True)
class APIKeyIdentity:
    key_id: str
    tenant_id: str
    roles: frozenset[str]

    def has_any_role(self, required: Iterable[str]) -> bool:
        required_set = set(required)
        return bool(required_set.intersection(self.roles)) or "admin" in self.roles


@dataclass(frozen=True)
class APIKeyEntry:
    key_id: str
    secret_sha256: str
    tenant_id: str
    roles: frozenset[str]


def hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def parse_api_keys(raw_json: str) -> list[APIKeyEntry]:
    try:
        raw_entries = json.loads(raw_json or "[]")
    except json.JSONDecodeError as exc:
        raise ConfigurationError("API key configuration is not valid JSON") from exc
    if not isinstance(raw_entries, list):
        raise ConfigurationError("API key configuration must be a list")

    entries: list[APIKeyEntry] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_entries):
        if not isinstance(item, dict):
            raise ConfigurationError(f"API key entry {index} must be an object")
        key_id = str(item.get("key_id") or "").strip()
        tenant_id = str(item.get("tenant_id") or "").strip()
        secret = item.get("secret")
        secret_sha256 = item.get("secret_sha256")
        roles = item.get("roles", ["reader"])
        if not key_id or not tenant_id:
            raise ConfigurationError(f"API key entry {index} requires key_id and tenant_id")
        if key_id in seen:
            raise ConfigurationError(f"duplicate API key id {key_id!r}")
        if not secret and not secret_sha256:
            raise ConfigurationError(f"API key entry {key_id!r} requires secret or secret_sha256")
        if not isinstance(roles, list) or not all(isinstance(role, str) for role in roles):
            raise ConfigurationError(f"API key entry {key_id!r} roles must be a list of strings")
        seen.add(key_id)
        entries.append(
            APIKeyEntry(
                key_id=key_id,
                secret_sha256=str(secret_sha256 or hash_secret(str(secret))),
                tenant_id=tenant_id,
                roles=frozenset(roles),
            )
        )
    return entries


def authenticate_api_key(api_key: str | None, entries: list[APIKeyEntry]) -> APIKeyIdentity:
    if not api_key:
        raise AuthenticationError("missing API key")
    if api_key.startswith("Bearer "):
        api_key = api_key.removeprefix("Bearer ").strip()
    candidate_hash = hash_secret(api_key)
    matched: APIKeyEntry | None = None
    # Compare every entry rather than exiting early to reduce key-index timing leakage.
    for entry in entries:
        if hmac.compare_digest(candidate_hash, entry.secret_sha256):
            matched = entry
    if matched is None:
        raise AuthenticationError("invalid API key")
    return APIKeyIdentity(key_id=matched.key_id, tenant_id=matched.tenant_id, roles=matched.roles)


def require_roles(identity: APIKeyIdentity, *roles: str) -> None:
    if not identity.has_any_role(roles):
        raise AuthorizationError(f"requires one of: {', '.join(roles)}")
