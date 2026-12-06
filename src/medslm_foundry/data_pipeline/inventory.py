"""Dataset inventory and dataset-card generation."""

from __future__ import annotations

from medslm_foundry.schemas.datasets import DatasetManifest, LicenseRecord


def collect_licenses(records_license_pairs: list[tuple[str, str]]) -> list[LicenseRecord]:
    """Create a deterministic license inventory from `(source, license)` pairs."""

    unique = sorted(set(records_license_pairs))
    return [
        LicenseRecord(
            source_name=source,
            license_name=license_name,
            redistribution_allowed=None if license_name.lower() in {"unknown", ""} else None,
            commercial_use_allowed=None,
            notes="Verify redistribution and commercial-use terms before publishing derived artifacts.",
        )
        for source, license_name in unique
    ]


def render_dataset_card(manifest: DatasetManifest) -> str:
    licenses = (
        "\n".join(
            f"- **{license.source_name}**: {license.license_name}"
            + (f" ({license.license_url})" if license.license_url else "")
            + (f" — {license.notes}" if license.notes else "")
            for license in manifest.licenses
        )
        or "- No licensed sources recorded"
    )
    counts = "\n".join(f"- {name}: {count}" for name, count in sorted(manifest.record_counts.items()))
    decontamination = manifest.decontamination_report
    decontamination_text = "Not run"
    if decontamination:
        decontamination_text = (
            f"{len(decontamination.matches)} matches across "
            f"{decontamination.train_records_checked} training and {decontamination.eval_records_checked} evaluation records; "
            f"{len(decontamination.removed_train_record_ids)} training records removed"
        )
    return f"""# Dataset Card: {manifest.dataset_name} `{manifest.dataset_version}`

## Summary

This dataset was built for bounded healthcare-adjacent language-model tasks such as
PICO extraction, evidence-constrained question answering, biomedical summarization,
synthetic-note structuring, and clinical-trial eligibility extraction. It is not a
clinical training corpus and must not be represented as suitable for autonomous care.

## Provenance and licensing

{licenses}

## Versioning

- Dataset version: `{manifest.dataset_version}`
- Preprocessing version: `{manifest.preprocessing_version}`
- Source snapshot hash: `{manifest.source_snapshot}`
- Config hash: `{manifest.config_hash}`
- Created at: `{manifest.created_at}`

## Split hashes and counts

{counts}

- Train hash: `{manifest.train_hash}`
- Validation hash: `{manifest.validation_hash}`
- Test hash: `{manifest.test_hash}`

## Quality processing

- Input records: {manifest.quality_report.input_records}
- Output records: {manifest.quality_report.output_records}
- Quality rejections: {manifest.quality_report.rejected_records}
- Exact duplicates removed: {manifest.quality_report.exact_duplicates_removed}
- Near duplicates removed: {manifest.quality_report.near_duplicates_removed}
- PHI/PII detections redacted: {manifest.quality_report.phi_detections}

## Decontamination

{decontamination_text}

## Synthetic and restricted data

- Synthetic data included: `{str(manifest.synthetic_data_included).lower()}`
- Restricted data included: `{str(manifest.restricted_data_included).lower()}`

## Known limitations

- Public abstracts and labels do not represent the full evidence base.
- Regex PHI/PII screening is defense-in-depth and is not formal de-identification.
- License compatibility must be reviewed before redistribution or commercial use.
- Synthetic examples are labeled but may encode generator artifacts.
- Dataset quality filtering does not establish biomedical truthfulness.

{manifest.notes}
"""
