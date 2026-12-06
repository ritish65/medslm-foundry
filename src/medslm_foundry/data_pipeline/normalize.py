"""Text extraction and normalization for biomedical source documents."""

from __future__ import annotations

import re
import unicodedata
from html import unescape
from html.parser import HTMLParser

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTILINE_RE = re.compile(r"\n{3,}")
_TAG_RE = re.compile(r"<[^>]+>")

_BOILERPLATE_LINE_RE = re.compile(
    r"(?i)^(?:copyright\s*©?|all rights reserved|download(?:ed)? (?:from|pdf)|table of contents|"
    r"click here|view large image|article tools|share this article|advertisement)\b"
)


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"p", "br", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def text(self) -> str:
        return "".join(self.parts)


def strip_html(text: str) -> str:
    """Convert simple HTML/XML fragments to text without executing or fetching anything."""

    if "<" not in text or ">" not in text:
        return unescape(text)
    parser = _HTMLTextExtractor()
    try:
        parser.feed(text)
        extracted = parser.text()
    except Exception:
        extracted = _TAG_RE.sub(" ", text)
    return unescape(extracted)


def remove_boilerplate_lines(text: str) -> tuple[str, int]:
    """Remove obvious navigation/publishing boilerplate while preserving scientific content."""

    kept: list[str] = []
    removed = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and len(stripped) < 180 and _BOILERPLATE_LINE_RE.search(stripped):
            removed += 1
            continue
        kept.append(line)
    return "\n".join(kept), removed


def normalize_text(text: str, *, remove_boilerplate: bool = True) -> tuple[str, dict[str, int]]:
    """Normalize text deterministically.

    Operations are deliberately conservative: Unicode NFKC, HTML entity/tag removal,
    control-character removal, whitespace normalization, and obvious boilerplate-line
    removal. Scientific capitalization, symbols, and sentence boundaries are retained.
    """

    stats = {"boilerplate_lines_removed": 0, "control_characters_removed": 0}
    normalized = unicodedata.normalize("NFKC", text)
    normalized = strip_html(normalized)
    normalized, control_count = _CONTROL_RE.subn(" ", normalized)
    stats["control_characters_removed"] = control_count
    if remove_boilerplate:
        normalized, removed = remove_boilerplate_lines(normalized)
        stats["boilerplate_lines_removed"] = removed
    lines = []
    for line in normalized.splitlines():
        line = _WHITESPACE_RE.sub(" ", line).strip()
        if line:
            lines.append(line)
    normalized = "\n".join(lines)
    normalized = _MULTILINE_RE.sub("\n\n", normalized).strip()
    return normalized, stats


def canonicalize_for_matching(text: str) -> str:
    """Lowercase, punctuation-insensitive canonical form used for exact-match comparisons."""

    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"[^\w\s]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())
