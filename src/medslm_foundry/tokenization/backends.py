"""Tokenizer backend abstraction.

The production platform supports Hugging Face `tokenizers` files and Transformers
pretrained tokenizers. A regex backend is included for deterministic CPU-only tests
and pipeline development; it is not a model-training tokenizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from medslm_foundry.core.errors import ConfigurationError


@dataclass(frozen=True)
class TokenizedText:
    ids: list[int]
    tokens: list[str]


class TokenizerBackend(Protocol):
    name: str

    def encode(self, text: str) -> TokenizedText: ...

    def decode(self, ids: list[int]) -> str: ...

    @property
    def vocab_size(self) -> int | None: ...


class RegexTokenizerBackend:
    """Transparent baseline tokenizer used only for tests and tokenizer comparisons."""

    name = "regex-simple"
    _pattern = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def encode(self, text: str) -> TokenizedText:
        tokens = self._pattern.findall(text)
        # Stable process-independent ids are sufficient for analysis, not model training.
        import hashlib

        ids = [
            int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest()[:4], "big") % 1_000_000
            for token in tokens
        ]
        return TokenizedText(ids=ids, tokens=tokens)

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError("regex analysis tokenizer is not reversible")

    @property
    def vocab_size(self) -> None:
        return None


class TokenizersFileBackend:
    """Backend for a serialized Hugging Face `tokenizers` JSON artifact."""

    def __init__(self, path: str | Path, name: str | None = None) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - dependency declared in core package
            raise ConfigurationError("tokenizers package is required") from exc
        self._tokenizer = Tokenizer.from_file(str(path))
        self.name = name or Path(path).stem

    def encode(self, text: str) -> TokenizedText:
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        return TokenizedText(ids=list(encoding.ids), tokens=list(encoding.tokens))

    def decode(self, ids: list[int]) -> str:
        return str(self._tokenizer.decode(ids, skip_special_tokens=True))

    @property
    def vocab_size(self) -> int:
        return int(self._tokenizer.get_vocab_size())


class TransformersTokenizerBackend:
    """Backend for a pretrained Transformers tokenizer or a local tokenizer directory."""

    def __init__(self, model_name_or_path: str, revision: str | None = None) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ConfigurationError("transformers is required for pretrained tokenizer analysis") from exc
        self._tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=revision)
        self.name = model_name_or_path

    def encode(self, text: str) -> TokenizedText:
        ids = list(self._tokenizer.encode(text, add_special_tokens=False))
        tokens = [str(token) for token in self._tokenizer.convert_ids_to_tokens(ids)]
        return TokenizedText(ids=ids, tokens=tokens)

    def decode(self, ids: list[int]) -> str:
        return str(self._tokenizer.decode(ids, skip_special_tokens=True))

    @property
    def vocab_size(self) -> int:
        return int(len(self._tokenizer))


def load_tokenizer_backend(spec: str, *, revision: str | None = None) -> TokenizerBackend:
    """Load a tokenizer from a compact specification.

    Formats:
    - `regex` or `regex-simple`
    - `tokenizers:/path/to/tokenizer.json`
    - `hf:model-or-local-path`
    """

    if spec in {"regex", "regex-simple"}:
        return RegexTokenizerBackend()
    if spec.startswith("tokenizers:"):
        return TokenizersFileBackend(spec.removeprefix("tokenizers:"))
    if spec.startswith("hf:"):
        return TransformersTokenizerBackend(spec.removeprefix("hf:"), revision=revision)
    path = Path(spec)
    if path.exists() and path.is_file():
        return TokenizersFileBackend(path)
    return TransformersTokenizerBackend(spec, revision=revision)
