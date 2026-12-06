"""Versioned model-artifact registry with integrity validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from medslm_foundry.core.errors import ModelArtifactError
from medslm_foundry.core.utils import sha256_file
from medslm_foundry.schemas.training import ModelArtifactManifest


@dataclass
class RegisteredModel:
    manifest: ModelArtifactManifest
    root: Path
    integrity_errors: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.integrity_errors


class ModelRegistry:
    def __init__(self, artifact_root: str | Path) -> None:
        self.artifact_root = Path(artifact_root)
        self._models: dict[str, RegisteredModel] = {}

    @staticmethod
    def _artifact_path(root: Path, relative: str) -> tuple[Path | None, str | None]:
        """Resolve a manifest-relative path without allowing root escape."""

        posix = PurePosixPath(relative)
        if (
            not relative
            or posix.is_absolute()
            or "\\" in relative
            or ":" in relative
            or any(part in {"..", ""} for part in posix.parts)
        ):
            return None, f"unsafe artifact path: {relative}"
        candidate = root.joinpath(*posix.parts)
        try:
            resolved_root = root.resolve()
            resolved_candidate = candidate.resolve(strict=False)
        except OSError:
            return None, f"unresolvable artifact path: {relative}"
        if not resolved_candidate.is_relative_to(resolved_root):
            return None, f"artifact path escapes root: {relative}"
        return candidate, None

    def scan(self) -> None:
        self._models.clear()
        if not self.artifact_root.exists():
            return
        for manifest_path in sorted(self.artifact_root.glob("*/model_manifest.json")):
            root = manifest_path.parent
            try:
                manifest = ModelArtifactManifest.model_validate(
                    json.loads(manifest_path.read_text(encoding="utf-8"))
                )
                errors = self.validate_integrity(root, manifest)
                self._models[manifest.model_id] = RegisteredModel(
                    manifest=manifest, root=root, integrity_errors=errors
                )
            except Exception as exc:
                invalid_id = f"invalid:{root.name}"
                # Preserve visibility of corrupt artifacts without allowing serving.
                dummy = {
                    "artifact_version": "invalid",
                    "model_id": invalid_id,
                    "created_at": "1970-01-01T00:00:00Z",
                    "license": "unknown",
                }
                manifest = ModelArtifactManifest.model_validate(dummy)
                self._models[invalid_id] = RegisteredModel(
                    manifest=manifest,
                    root=root,
                    integrity_errors=[f"manifest invalid: {exc}"],
                )

    @staticmethod
    def validate_integrity(root: Path, manifest: ModelArtifactManifest) -> list[str]:
        errors: list[str] = []
        for relative, expected_hash in manifest.files.items():
            path, path_error = ModelRegistry._artifact_path(root, relative)
            if path_error is not None or path is None:
                errors.append(path_error or f"unsafe artifact path: {relative}")
                continue
            if not path.exists():
                errors.append(f"missing file: {relative}")
                continue
            actual = sha256_file(path)
            if actual != expected_hash:
                errors.append(f"hash mismatch: {relative}")
        if manifest.evaluation_report_path:
            report_path, report_error = ModelRegistry._artifact_path(root, manifest.evaluation_report_path)
            if report_error is not None:
                errors.append(f"evaluation report {report_error}")
            elif report_path is None or not report_path.exists():
                errors.append("evaluation report referenced but missing")
        if manifest.model_card_path:
            card_path, card_error = ModelRegistry._artifact_path(root, manifest.model_card_path)
            if card_error is not None:
                errors.append(f"model card {card_error}")
            elif card_path is None or not card_path.exists():
                errors.append("model card referenced but missing")
        return errors

    def list(self, *, valid_only: bool = False) -> list[RegisteredModel]:
        values = sorted(self._models.values(), key=lambda item: item.manifest.model_id)
        if valid_only:
            return [item for item in values if item.valid]
        return values

    def get(self, model_id: str) -> RegisteredModel:
        try:
            return self._models[model_id]
        except KeyError as exc:
            raise ModelArtifactError(f"model artifact not registered: {model_id}") from exc

    def require_valid(self, model_id: str) -> RegisteredModel:
        model = self.get(model_id)
        if not model.valid:
            raise ModelArtifactError(
                f"model artifact failed integrity validation: {model_id}",
                details={"errors": model.integrity_errors},
            )
        return model
