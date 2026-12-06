"""Dataset quality filters."""

from __future__ import annotations

import re
import string
from collections import Counter

from medslm_foundry.schemas.datasets import FilterDecision, QualityFilterConfig

_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)
_COMMON_ENGLISH = {
    "the",
    "and",
    "of",
    "in",
    "to",
    "with",
    "for",
    "was",
    "were",
    "is",
    "are",
    "study",
    "patients",
    "results",
    "methods",
    "treatment",
}


def tokenize_words(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class QualityFilter:
    """Configurable conservative quality gate.

    The filter intentionally explains every rejection so dataset builds are auditable.
    It does not attempt to judge scientific truth; unsupported-content detection is a
    model/evaluation concern rather than a cheap preprocessing heuristic.
    """

    def __init__(self, config: QualityFilterConfig) -> None:
        self.config = config

    def evaluate(self, text: str) -> FilterDecision:
        reasons: list[str] = []
        if len(text) < self.config.min_chars:
            reasons.append(f"too_short_chars:{len(text)}")
        if len(text) > self.config.max_chars:
            reasons.append(f"too_long_chars:{len(text)}")

        words = tokenize_words(text)
        if len(words) < self.config.min_words:
            reasons.append(f"too_short_words:{len(words)}")

        control_count = sum(1 for char in text if ord(char) < 32 and char not in "\n\t")
        control_ratio = control_count / max(len(text), 1)
        if control_ratio > self.config.max_control_character_ratio:
            reasons.append(f"excessive_control_characters:{control_ratio:.4f}")

        repetition_ratio = self._repeated_token_ratio(words)
        if repetition_ratio > self.config.max_repeated_token_ratio:
            reasons.append(f"excessive_repetition:{repetition_ratio:.3f}")

        if not self.config.allow_non_english and not self._appears_english(text, words):
            reasons.append("language_not_english_or_unknown")

        if self._has_encoding_artifacts(text):
            reasons.append("encoding_artifacts")

        score = max(0.0, 1.0 - len(reasons) * 0.2)
        return FilterDecision(passed=not reasons, filter_name="quality", reasons=reasons, score=score)

    @staticmethod
    def _repeated_token_ratio(words: list[str]) -> float:
        if not words:
            return 1.0
        counts = Counter(words)
        most_common = counts.most_common(1)[0][1]
        return most_common / len(words)

    @staticmethod
    def _appears_english(text: str, words: list[str]) -> bool:
        if not text:
            return False
        ascii_letters = sum(
            1
            for char in text
            if char in string.ascii_letters or char.isspace() or char in string.punctuation or char.isdigit()
        )
        ascii_ratio = ascii_letters / max(len(text), 1)
        if ascii_ratio < 0.75:
            return False
        if len(words) < 20:
            return True
        common_count = sum(1 for word in words if word in _COMMON_ENGLISH)
        return common_count / len(words) >= 0.01

    @staticmethod
    def _has_encoding_artifacts(text: str) -> bool:
        if "�" in text:
            return True
        mojibake_markers = ("Ã©", "Ã¨", "â€™", "â€œ", "â€�", "Â ")
        return any(marker in text for marker in mojibake_markers)


def apply_quality_filter(texts: list[str], config: QualityFilterConfig) -> list[FilterDecision]:
    quality_filter = QualityFilter(config)
    return [quality_filter.evaluate(text) for text in texts]
