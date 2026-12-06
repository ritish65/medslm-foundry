"""Dependency-free transformer memory/FLOP scaling estimates."""

from __future__ import annotations

from medslm_foundry.schemas.training import TinyTransformerConfig


def estimate_parameter_count(config: TinyTransformerConfig) -> int:
    """Approximate unique parameter count for the tiny decoder architecture.

    Input/output embeddings are tied and therefore counted once. Biases are ignored
    when disabled and normalization weights are included approximately.
    """

    embedding = config.vocab_size * config.hidden_size
    attention = 4 * config.hidden_size * config.hidden_size
    feedforward = 3 * config.hidden_size * config.feedforward_size
    norms = (2 * config.num_layers + 1) * config.hidden_size
    biases = 0
    if config.use_bias:
        biases = config.num_layers * (
            4 * config.hidden_size + 2 * config.feedforward_size + config.hidden_size
        )
    return embedding + config.num_layers * (attention + feedforward) + norms + biases


def kv_cache_bytes_per_token(config: TinyTransformerConfig, dtype_bytes: int = 2) -> int:
    return 2 * config.num_layers * config.hidden_size * dtype_bytes


def estimate_kv_cache_bytes(
    config: TinyTransformerConfig, batch_size: int, sequence_length: int, dtype_bytes: int = 2
) -> int:
    if batch_size <= 0 or sequence_length < 0:
        raise ValueError("batch_size must be positive and sequence_length non-negative")
    return batch_size * sequence_length * kv_cache_bytes_per_token(config, dtype_bytes)


def causal_attention_pair_count(sequence_length: int) -> int:
    if sequence_length < 0:
        raise ValueError("sequence_length must be non-negative")
    return sequence_length * (sequence_length + 1) // 2


def scaling_report(config: TinyTransformerConfig, *, dtype_bytes: int = 2) -> dict[str, float]:
    parameters = estimate_parameter_count(config)
    return {
        "approximate_parameters": float(parameters),
        "parameter_memory_mb": parameters * dtype_bytes / 1024**2,
        "kv_cache_bytes_per_token": float(kv_cache_bytes_per_token(config, dtype_bytes)),
        "kv_cache_mb_batch1_len1024": estimate_kv_cache_bytes(config, 1, 1024, dtype_bytes) / 1024**2,
        "kv_cache_mb_batch8_len2048": estimate_kv_cache_bytes(config, 8, 2048, dtype_bytes) / 1024**2,
    }
