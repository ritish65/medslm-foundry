"""Model artifact packaging with integrity hashes and release metadata."""

from __future__ import annotations

import shutil
from pathlib import Path

from medslm_foundry.core.errors import ModelArtifactError
from medslm_foundry.core.utils import atomic_write_json, sha256_file, utcnow_iso
from medslm_foundry.schemas.training import ModelArtifactManifest
from medslm_foundry.serving.model_registry import ModelRegistry

DEFAULT_MODEL_CARD = """# Model Card

## Intended use

Bounded healthcare-adjacent extraction, summarization, and evidence-constrained assistance with human review.

## Prohibited uses

Autonomous diagnosis, prescribing, dosing, emergency triage, patient-specific medical advice, or use without appropriate human oversight in sensitive workflows.

## Limitations

May omit evidence, hallucinate, reproduce source biases, and fail outside the evaluated task distribution. Benchmark performance does not establish clinical safety.
"""


def copy_model_files(source_dir: str | Path, output_dir: str | Path) -> None:
    source = Path(source_dir)
    output = Path(output_dir)
    if not source.exists() or not source.is_dir():
        raise ModelArtifactError(f"model source directory does not exist: {source}")
    if output.exists() and any(output.iterdir()):
        raise ModelArtifactError(f"artifact output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.name == output.name and item.parent == output.parent:
            continue
        destination = output / item.name
        if item.is_dir():
            shutil.copytree(item, destination, dirs_exist_ok=False)
        else:
            shutil.copy2(item, destination)


def collect_file_hashes(root: str | Path) -> dict[str, str]:
    base = Path(root)
    hashes: dict[str, str] = {}
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.name != "model_manifest.json":
            hashes[path.relative_to(base).as_posix()] = sha256_file(path)
    return hashes


def package_model_artifact(
    *,
    source_dir: str | Path,
    output_dir: str | Path,
    model_id: str,
    artifact_version: str,
    license: str,
    base_model: str | None = None,
    artifact_type: str = "full",
    dataset_versions: list[str] | None = None,
    training_config_hash: str | None = None,
    evaluation_report_path: str | None = None,
    quantization: str | None = None,
    safety_limitations: list[str] | None = None,
    hardware_compatibility: dict[str, str] | None = None,
) -> ModelArtifactManifest:
    """Create an immutable release directory and validated manifest."""

    output = Path(output_dir)
    copy_model_files(source_dir, output)

    model_card = output / "model_card.md"
    if not model_card.exists():
        model_card.write_text(DEFAULT_MODEL_CARD, encoding="utf-8", newline="\n")
    files = collect_file_hashes(output)
    manifest = ModelArtifactManifest(
        artifact_version=artifact_version,
        model_id=model_id,
        base_model=base_model,
        artifact_type=artifact_type,  # type: ignore[arg-type]
        created_at=utcnow_iso(),
        training_config_hash=training_config_hash,
        dataset_versions=dataset_versions or [],
        evaluation_report_path=evaluation_report_path,
        license=license,
        safety_limitations=safety_limitations
        or [
            "not validated for clinical care",
            "not for autonomous diagnosis, treatment, dosing, or emergency triage",
            "requires human review in sensitive workflows",
        ],
        hardware_compatibility=hardware_compatibility or {},
        quantization=quantization,
        files=files,
        model_card_path="model_card.md",
    )
    atomic_write_json(output / "model_manifest.json", manifest.model_dump(mode="json"))
    errors = ModelRegistry.validate_integrity(output, manifest)
    if errors:
        raise ModelArtifactError("packaged artifact failed integrity validation", details={"errors": errors})
    return manifest


def render_model_card(manifest: ModelArtifactManifest, evaluation_summary: str = "Not provided") -> str:
    limitations = "\n".join(f"- {item}" for item in manifest.safety_limitations)
    datasets = "\n".join(f"- `{version}`" for version in manifest.dataset_versions) or "- Not recorded"
    return f"""# Model Card: {manifest.model_id}

## Artifact

- Version: `{manifest.artifact_version}`
- Type: `{manifest.artifact_type}`
- Base model: `{manifest.base_model or "not recorded"}`
- Quantization: `{manifest.quantization or "none"}`
- License: `{manifest.license}`
- Created: `{manifest.created_at}`

## Training data versions

{datasets}

## Evaluation summary

{evaluation_summary}

## Intended use

Bounded healthcare-adjacent extraction, summarization, and evidence-constrained assistance with human review.

## Safety limitations

{limitations}

## Hardware and runtime compatibility

```json
{manifest.hardware_compatibility}
```

## Integrity

This artifact is released with SHA-256 hashes in `model_manifest.json`. Verify integrity before loading. Do not use artifacts whose evaluation report, license, or dataset provenance is missing.
"""
