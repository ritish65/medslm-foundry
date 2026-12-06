"""Deterministic train/validation/test splitting."""

from __future__ import annotations

from medslm_foundry.core.utils import sha256_text
from medslm_foundry.schemas.common import SplitName
from medslm_foundry.schemas.datasets import DatasetRecord, SplitConfig


def stable_fraction(key: str, seed: int) -> float:
    digest = sha256_text(f"{seed}:{key}")
    return int(digest[:16], 16) / float(0xFFFFFFFFFFFFFFFF)


def assign_splits(records: list[DatasetRecord], config: SplitConfig) -> dict[SplitName, list[DatasetRecord]]:
    """Assign records to deterministic hash-ordered splits.

    Hash ordering avoids correlated ordering in source files while exact quotas keep
    small dataset builds reproducible and useful.
    """

    ordered = sorted(records, key=lambda record: stable_fraction(record.id, config.seed))
    total = len(ordered)
    test_count = int(round(total * config.test_fraction))
    validation_count = int(round(total * config.validation_fraction))
    if total >= 3:
        if config.test_fraction > 0:
            test_count = max(1, test_count)
        if config.validation_fraction > 0:
            validation_count = max(1, validation_count)
        if test_count + validation_count >= total:
            test_count = 1 if config.test_fraction > 0 else 0
            validation_count = 1 if config.validation_fraction > 0 else 0

    validation_end = validation_count
    test_end = validation_count + test_count
    validation = ordered[:validation_end]
    test = ordered[validation_end:test_end]
    train = ordered[test_end:]

    for record in train:
        record.split = SplitName.TRAIN
    for record in validation:
        record.split = SplitName.VALIDATION
    for record in test:
        record.split = SplitName.TEST
    return {SplitName.TRAIN: train, SplitName.VALIDATION: validation, SplitName.TEST: test}
