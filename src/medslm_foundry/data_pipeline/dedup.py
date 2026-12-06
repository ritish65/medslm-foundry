"""Exact and approximate duplicate detection.

The near-duplicate implementation uses deterministic MinHash candidate generation
with exact shingle-Jaccard verification. It is dependency-free and appropriate for
portfolio-scale corpus construction; very large corpora should use a distributed
index but can retain the same correctness contract.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from medslm_foundry.core.utils import sha256_text
from medslm_foundry.schemas.datasets import DatasetRecord, NearDuplicateConfig

_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)
_PRIME = (1 << 61) - 1
_MASK = (1 << 64) - 1


@dataclass
class DuplicateGroup:
    canonical_id: str
    duplicate_ids: list[str] = field(default_factory=list)
    max_similarity: float = 0.0


@dataclass
class DeduplicationResult:
    kept: list[DatasetRecord]
    duplicate_groups: list[DuplicateGroup]

    @property
    def removed_count(self) -> int:
        return sum(len(group.duplicate_ids) for group in self.duplicate_groups)


def dedup_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def shingles(text: str, size: int) -> frozenset[str]:
    words = dedup_tokens(text)
    if len(words) < size:
        return frozenset({" ".join(words)}) if words else frozenset()
    return frozenset(" ".join(words[index : index + size]) for index in range(len(words) - size + 1))


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    union = left.union(right)
    if not union:
        return 0.0
    return len(left.intersection(right)) / len(union)


def exact_deduplicate(records: list[DatasetRecord]) -> DeduplicationResult:
    best_by_hash: dict[str, DatasetRecord] = {}
    groups: dict[str, DuplicateGroup] = {}
    for record in records:
        key = record.normalized_text_hash or sha256_text(" ".join(record.text.lower().split()))
        existing = best_by_hash.get(key)
        if existing is None:
            best_by_hash[key] = record
            groups[key] = DuplicateGroup(canonical_id=record.id)
            continue
        duplicate = record
        if record.quality_score > existing.quality_score:
            _canonical, duplicate = record, existing
            best_by_hash[key] = record
            groups[key].canonical_id = record.id
        groups[key].duplicate_ids.append(duplicate.id)
        groups[key].max_similarity = 1.0
    return DeduplicationResult(
        kept=list(best_by_hash.values()),
        duplicate_groups=[group for group in groups.values() if group.duplicate_ids],
    )


def _hash_shingle(value: str) -> int:
    return int.from_bytes(bytes.fromhex(sha256_text(value)[:16]), "big")


class MinHashSignature:
    """Deterministic MinHash implementation using universal hash coefficients."""

    def __init__(self, num_permutations: int, seed: int = 1337) -> None:
        if num_permutations <= 0:
            raise ValueError("num_permutations must be positive")
        rng = random.Random(seed)
        self.coefficients = [
            (rng.randrange(1, _PRIME), rng.randrange(0, _PRIME)) for _ in range(num_permutations)
        ]

    def compute(self, values: frozenset[str]) -> tuple[int, ...]:
        if not values:
            return tuple(0 for _ in self.coefficients)
        hashed = [_hash_shingle(value) for value in values]
        signature: list[int] = []
        for a, b in self.coefficients:
            signature.append(min(((a * value + b) % _PRIME) & _MASK for value in hashed))
        return tuple(signature)


def near_duplicate_groups(records: list[DatasetRecord], config: NearDuplicateConfig) -> list[DuplicateGroup]:
    if len(records) < 2:
        return []
    minhash = MinHashSignature(config.num_permutations)
    shingle_sets = {record.id: shingles(record.text, config.shingle_size) for record in records}
    signatures = {record_id: minhash.compute(values) for record_id, values in shingle_sets.items()}

    candidates: set[tuple[str, str]] = set()

    # Exact shingle postings provide deterministic high recall for portfolio-scale
    # corpora. MinHash bands below add an approximate path compatible with larger-scale
    # implementations, but correctness never depends solely on a probabilistic bucket hit.
    shingle_postings: dict[str, list[str]] = {}
    for record_id, shingle_set in shingle_sets.items():
        for shingle in shingle_set:
            shingle_postings.setdefault(shingle, []).append(record_id)
    for posting_ids in shingle_postings.values():
        if len(posting_ids) < 2 or len(posting_ids) > 1000:
            # Extremely common shingles are usually boilerplate and explode pairwise cost.
            # MinHash bands can still catch those documents below.
            continue
        ordered_ids = sorted(posting_ids)
        for index, left in enumerate(ordered_ids):
            for right in ordered_ids[index + 1 :]:
                candidates.add((left, right))

    for band_start in range(0, config.num_permutations, config.band_size):
        buckets: dict[tuple[int, ...], list[str]] = {}
        band_end = min(band_start + config.band_size, config.num_permutations)
        for record_id, signature in signatures.items():
            buckets.setdefault(signature[band_start:band_end], []).append(record_id)
        for bucket_ids in buckets.values():
            if len(bucket_ids) < 2:
                continue
            ordered_ids = sorted(bucket_ids)
            for index, left in enumerate(ordered_ids):
                for right in ordered_ids[index + 1 :]:
                    candidates.add((left, right))

    parent = {record.id: record.id for record in records}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    similarity_by_pair: dict[tuple[str, str], float] = {}
    for left, right in candidates:
        similarity = jaccard(shingle_sets[left], shingle_sets[right])
        if similarity >= config.jaccard_threshold:
            similarity_by_pair[(left, right)] = similarity
            union(left, right)

    grouped: dict[str, set[str]] = {}
    for left, right in similarity_by_pair:
        root = find(left)
        grouped.setdefault(root, set()).update({left, right})

    result: list[DuplicateGroup] = []
    records_by_id = {record.id: record for record in records}
    for ids_set in grouped.values():
        ids = sorted(ids_set)
        canonical = max(
            ids, key=lambda item: (records_by_id[item].quality_score, len(records_by_id[item].text), item)
        )
        duplicates = [item for item in ids if item != canonical]
        max_similarity = max(
            (score for pair, score in similarity_by_pair.items() if pair[0] in ids and pair[1] in ids),
            default=0.0,
        )
        result.append(
            DuplicateGroup(canonical_id=canonical, duplicate_ids=duplicates, max_similarity=max_similarity)
        )
    return result


def deduplicate_records(
    records: list[DatasetRecord], config: NearDuplicateConfig
) -> tuple[DeduplicationResult, DeduplicationResult]:
    """Return exact and near-dedup results after removing exact then near duplicates."""

    exact = exact_deduplicate(records)
    near_groups = near_duplicate_groups(exact.kept, config)
    removed = {duplicate for group in near_groups for duplicate in group.duplicate_ids}
    kept = [record for record in exact.kept if record.id not in removed]
    near = DeduplicationResult(kept=kept, duplicate_groups=near_groups)
    return exact, near
