"""Dataset, provenance, quality, and versioning contracts."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, HttpUrl, field_validator, model_validator

from medslm_foundry.core.utils import sha256_text, utcnow_iso
from medslm_foundry.schemas.common import MetadataModel, SplitName, StrictModel, TaskType


class LicenseRecord(StrictModel):
    source_name: str
    license_name: str
    license_url: HttpUrl | None = None
    redistribution_allowed: bool | None = None
    commercial_use_allowed: bool | None = None
    requires_registration: bool = False
    notes: str = ""


class SourceDocument(MetadataModel):
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)
    title: str | None = None
    url: HttpUrl | None = None
    license: str = "unknown"
    retrieval_date: date | None = None
    publication_date: date | None = None
    language: str | None = None
    synthetic: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return sha256_text(self.text)


class DatasetRecord(MetadataModel):
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_document_id: str | None = None
    text: str = Field(min_length=1)
    normalized_text_hash: str = ""
    exact_hash: str = ""
    license: str = "unknown"
    task_type: TaskType | None = None
    split: SplitName | None = None
    synthetic: bool = False
    quality_score: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def populate_hashes(self) -> DatasetRecord:
        if not self.exact_hash:
            self.exact_hash = sha256_text(self.text)
        if not self.normalized_text_hash:
            normalized = " ".join(self.text.lower().split())
            self.normalized_text_hash = sha256_text(normalized)
        return self


class FilterDecision(StrictModel):
    passed: bool
    filter_name: str
    reasons: list[str] = Field(default_factory=list)
    score: float | None = Field(default=None, ge=0.0, le=1.0)


class QualityFilterConfig(StrictModel):
    min_chars: int = Field(default=100, ge=0)
    max_chars: int = Field(default=100_000, ge=1)
    min_words: int = Field(default=10, ge=0)
    max_repeated_token_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    max_control_character_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    allow_non_english: bool = False
    remove_boilerplate: bool = True


class NearDuplicateConfig(StrictModel):
    shingle_size: int = Field(default=5, ge=2)
    num_permutations: int = Field(default=64, ge=16)
    band_size: int = Field(default=8, ge=2)
    jaccard_threshold: float = Field(default=0.82, ge=0.0, le=1.0)


class DecontaminationConfig(StrictModel):
    exact_match: bool = True
    normalized_match: bool = True
    shingle_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    shingle_size: int = Field(default=8, ge=2)
    remove_contaminated: bool = True


class SplitConfig(StrictModel):
    train_fraction: float = Field(default=0.8, gt=0.0, lt=1.0)
    validation_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    test_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    seed: int = 17

    @model_validator(mode="after")
    def fractions_sum_to_one(self) -> SplitConfig:
        total = self.train_fraction + self.validation_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-6:
            raise ValueError("split fractions must sum to 1.0")
        return self


class DecontaminationMatch(StrictModel):
    train_record_id: str
    eval_record_id: str
    method: Literal["exact", "normalized", "shingle"]
    score: float = Field(ge=0.0, le=1.0)


class DecontaminationReport(StrictModel):
    generated_at: str = Field(default_factory=utcnow_iso)
    train_records_checked: int = Field(ge=0)
    eval_records_checked: int = Field(ge=0)
    matches: list[DecontaminationMatch] = Field(default_factory=list)
    removed_train_record_ids: list[str] = Field(default_factory=list)
    config: DecontaminationConfig

    @property
    def contaminated(self) -> bool:
        return bool(self.matches)


class DatasetQualityReport(StrictModel):
    generated_at: str = Field(default_factory=utcnow_iso)
    input_records: int = Field(ge=0)
    output_records: int = Field(ge=0)
    rejected_records: int = Field(ge=0)
    exact_duplicates_removed: int = Field(ge=0)
    near_duplicates_removed: int = Field(ge=0)
    phi_detections: int = Field(ge=0)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    per_source_counts: dict[str, int] = Field(default_factory=dict)


class DatasetManifest(StrictModel):
    dataset_name: str
    dataset_version: str
    created_at: str = Field(default_factory=utcnow_iso)
    source_snapshot: str
    preprocessing_version: str
    config_hash: str
    train_hash: str
    validation_hash: str
    test_hash: str
    record_counts: dict[str, int]
    licenses: list[LicenseRecord]
    quality_report: DatasetQualityReport
    decontamination_report: DecontaminationReport | None = None
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    synthetic_data_included: bool = False
    restricted_data_included: bool = False
    notes: str = ""


class InstructionExample(StrictModel):
    id: str
    task_type: TaskType
    instruction: str
    input: str
    output: dict[str, Any]
    source_record_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DatasetSourceConfig(StrictModel):
    name: str
    type: Literal["jsonl", "text_directory", "pubmed", "clinical_trials"]
    path: Path | None = None
    license_name: str = "unknown"
    source_name: str | None = None
    synthetic: bool = False
    query: str | None = None
    max_records: int = Field(default=1000, ge=1)


class DatasetBuildConfig(StrictModel):
    dataset_name: str
    dataset_version: str
    preprocessing_version: str = "1"
    output_dir: Path = Path("data/processed")
    sources: list[DatasetSourceConfig]
    quality: QualityFilterConfig = Field(default_factory=QualityFilterConfig)
    near_duplicate: NearDuplicateConfig = Field(default_factory=NearDuplicateConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    decontamination: DecontaminationConfig = Field(default_factory=DecontaminationConfig)
    eval_paths: list[Path] = Field(default_factory=list)
    seed: int = 17

    @field_validator("sources")
    @classmethod
    def require_sources(cls, value: list[DatasetSourceConfig]) -> list[DatasetSourceConfig]:
        if not value:
            raise ValueError("at least one data source is required")
        return value
