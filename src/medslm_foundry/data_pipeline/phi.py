"""Conservative PHI/PII screening and redaction.

Regex screening is a defense-in-depth control, not a guarantee of de-identification.
Public portfolio datasets must still use public or synthetic sources only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PHIFinding:
    category: str
    start: int
    end: int
    placeholder: str


@dataclass(frozen=True)
class PHIScanResult:
    findings: list[PHIFinding]
    redacted_text: str

    @property
    def detected(self) -> bool:
        return bool(self.findings)


_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE), "[EMAIL]"),
    ("phone", re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)"), "[PHONE]"),
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), "[SSN]"),
    (
        "mrn",
        re.compile(r"(?i)\b(?:mrn|medical record(?: number)?|patient id)[:#\s]*[a-z0-9-]{5,}\b"),
        "[MEDICAL_RECORD_ID]",
    ),
    (
        "date_of_birth",
        re.compile(
            r"(?i)\b(?:dob|date of birth)[:#\s]*(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|[a-z]+\s+\d{1,2},?\s+\d{4})"
        ),
        "[DATE_OF_BIRTH]",
    ),
    ("ipv4", re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"), "[IP_ADDRESS]"),
    (
        "street_address",
        re.compile(
            r"(?i)\b\d{1,6}\s+[a-z0-9 .'-]+\s+(?:street|st\.?|avenue|ave\.?|road|rd\.?|lane|ln\.?|drive|dr\.?|boulevard|blvd\.?)\b"
        ),
        "[STREET_ADDRESS]",
    ),
]


def scan_phi(text: str) -> list[PHIFinding]:
    findings: list[PHIFinding] = []
    for category, pattern, placeholder in _PATTERNS:
        for match in pattern.finditer(text):
            findings.append(
                PHIFinding(category=category, start=match.start(), end=match.end(), placeholder=placeholder)
            )
    findings.sort(key=lambda item: (item.start, item.end))

    # Drop overlaps, preferring the earliest and longest match. This avoids nested MRN/date artifacts.
    non_overlapping: list[PHIFinding] = []
    last_end = -1
    for finding in sorted(findings, key=lambda item: (item.start, -(item.end - item.start))):
        if finding.start >= last_end:
            non_overlapping.append(finding)
            last_end = finding.end
    return sorted(non_overlapping, key=lambda item: item.start)


def redact_phi(text: str) -> PHIScanResult:
    findings = scan_phi(text)
    if not findings:
        return PHIScanResult(findings=[], redacted_text=text)
    pieces: list[str] = []
    cursor = 0
    for finding in findings:
        pieces.append(text[cursor : finding.start])
        pieces.append(finding.placeholder)
        cursor = finding.end
    pieces.append(text[cursor:])
    return PHIScanResult(findings=findings, redacted_text="".join(pieces))


def phi_category_counts(findings: list[PHIFinding]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding.category] = counts.get(finding.category, 0) + 1
    return counts
