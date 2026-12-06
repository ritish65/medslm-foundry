"""Train domain-specific BPE tokenizers for controlled experiments."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from medslm_foundry.core.errors import ConfigurationError
from medslm_foundry.core.utils import atomic_write_json, sha256_file


def train_bpe_tokenizer(
    texts: Iterable[str],
    output_dir: str | Path,
    *,
    vocab_size: int = 32_000,
    min_frequency: int = 2,
    special_tokens: list[str] | None = None,
) -> dict[str, str | int | list[str]]:
    """Train a byte-level BPE tokenizer and write tokenizer plus provenance metadata."""

    try:
        from tokenizers import Tokenizer, decoders, pre_tokenizers, processors
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
    except ImportError as exc:
        raise ConfigurationError("tokenizers package is required for tokenizer training") from exc

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    specials = special_tokens or ["<pad>", "<bos>", "<eos>", "<unk>"]
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=specials, show_progress=False
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    tokenizer_path = output / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    metadata: dict[str, str | int | list[str]] = {
        "type": "byte_level_bpe",
        "vocab_size": tokenizer.get_vocab_size(),
        "requested_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "special_tokens": specials,
        "tokenizer_sha256": sha256_file(tokenizer_path),
    }
    atomic_write_json(output / "tokenizer_manifest.json", metadata)
    return metadata
