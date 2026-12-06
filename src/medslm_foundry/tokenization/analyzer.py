"""Biomedical tokenizer analysis."""

from __future__ import annotations

import re
from collections.abc import Iterable

from pydantic import Field

from medslm_foundry.core.utils import percentile, utcnow_iso
from medslm_foundry.schemas.common import StrictModel
from medslm_foundry.tokenization.backends import TokenizerBackend

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)

BIOMEDICAL_PROBE_TERMS = [
    "acetaminophen",
    "amlodipine",
    "metformin",
    "atorvastatin",
    "pembrolizumab",
    "nirmatrelvir",
    "ritonavir",
    "NCT04280705",
    "HER2-positive",
    "eGFR",
    "mg/kg/day",
    "μg",
    "β-blocker",
    "TNF-α",
    "q12h",
    "0.9% sodium chloride",
]


class TermTokenizationStats(StrictModel):
    term: str
    token_count: int
    character_count: int
    characters_per_token: float
    tokens: list[str] = Field(default_factory=list)


class TokenizerAnalysis(StrictModel):
    tokenizer_name: str
    generated_at: str = Field(default_factory=utcnow_iso)
    document_count: int
    total_characters: int
    total_words: int
    total_tokens: int
    tokens_per_word: float
    characters_per_token: float
    mean_tokens_per_document: float
    p50_tokens_per_document: float
    p95_tokens_per_document: float
    max_tokens_per_document: int
    vocab_size: int | None = None
    probe_terms: list[TermTokenizationStats]
    estimated_context_utilization: dict[int, float] = Field(default_factory=dict)


class TokenizerComparison(StrictModel):
    analyses: list[TokenizerAnalysis]
    winner_by_compression: str | None = None
    winner_by_fertility: str | None = None


def analyze_tokenizer(
    tokenizer: TokenizerBackend,
    texts: Iterable[str],
    *,
    probe_terms: list[str] | None = None,
    context_lengths: list[int] | None = None,
) -> TokenizerAnalysis:
    documents = list(texts)
    token_counts: list[int] = []
    total_characters = 0
    total_words = 0
    for text in documents:
        encoded = tokenizer.encode(text)
        token_counts.append(len(encoded.ids))
        total_characters += len(text)
        total_words += len(_WORD_RE.findall(text))
    total_tokens = sum(token_counts)
    probes = []
    for term in probe_terms or BIOMEDICAL_PROBE_TERMS:
        encoded = tokenizer.encode(term)
        count = len(encoded.ids)
        probes.append(
            TermTokenizationStats(
                term=term,
                token_count=count,
                character_count=len(term),
                characters_per_token=len(term) / max(count, 1),
                tokens=encoded.tokens,
            )
        )
    utilization: dict[int, float] = {}
    for length in context_lengths or [1024, 2048, 4096, 8192]:
        utilization[length] = sum(1 for count in token_counts if count <= length) / max(len(token_counts), 1)
    return TokenizerAnalysis(
        tokenizer_name=tokenizer.name,
        document_count=len(documents),
        total_characters=total_characters,
        total_words=total_words,
        total_tokens=total_tokens,
        tokens_per_word=total_tokens / max(total_words, 1),
        characters_per_token=total_characters / max(total_tokens, 1),
        mean_tokens_per_document=total_tokens / max(len(documents), 1),
        p50_tokens_per_document=percentile([float(count) for count in token_counts], 50),
        p95_tokens_per_document=percentile([float(count) for count in token_counts], 95),
        max_tokens_per_document=max(token_counts, default=0),
        vocab_size=tokenizer.vocab_size,
        probe_terms=probes,
        estimated_context_utilization=utilization,
    )


def compare_tokenizers(tokenizers: list[TokenizerBackend], texts: Iterable[str]) -> TokenizerComparison:
    documents = list(texts)
    analyses = [analyze_tokenizer(tokenizer, documents) for tokenizer in tokenizers]
    if not analyses:
        return TokenizerComparison(analyses=[])
    compression_winner = max(analyses, key=lambda analysis: analysis.characters_per_token).tokenizer_name
    fertility_winner = min(analyses, key=lambda analysis: analysis.tokens_per_word).tokenizer_name
    return TokenizerComparison(
        analyses=analyses,
        winner_by_compression=compression_winner,
        winner_by_fertility=fertility_winner,
    )


def render_tokenizer_report(comparison: TokenizerComparison) -> str:
    rows = []
    for analysis in comparison.analyses:
        rows.append(
            "| {name} | {tokens_per_word:.3f} | {chars_per_token:.2f} | {mean:.1f} | {p95:.1f} | {vocab} |".format(
                name=analysis.tokenizer_name,
                tokens_per_word=analysis.tokens_per_word,
                chars_per_token=analysis.characters_per_token,
                mean=analysis.mean_tokens_per_document,
                p95=analysis.p95_tokens_per_document,
                vocab=analysis.vocab_size or "dynamic",
            )
        )
    probe_lines: list[str] = []
    if comparison.analyses:
        first = comparison.analyses[0]
        probe_lines.extend(
            f"- `{probe.term}`: {probe.token_count} tokens ({', '.join(probe.tokens[:8])})"
            for probe in first.probe_terms
        )
    return (
        "\n".join(
            [
                "# Tokenizer Analysis Report",
                "",
                "| Tokenizer | Tokens/word | Chars/token | Mean tokens/doc | p95 tokens/doc | Vocab |",
                "|---|---:|---:|---:|---:|---:|",
                *rows,
                "",
                f"Winner by compression: `{comparison.winner_by_compression}`",
                f"Winner by fertility: `{comparison.winner_by_fertility}`",
                "",
                "## Biomedical probe examples",
                *probe_lines,
                "",
                "Lower tokens/word generally reduces cost and increases effective context, but downstream task quality must be measured before selecting a tokenizer or vocabulary extension.",
            ]
        )
        + "\n"
    )
