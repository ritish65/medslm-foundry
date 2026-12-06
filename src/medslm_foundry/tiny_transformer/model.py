"""Tiny decoder-only transformer implemented with explicit architectural components.

This module is intentionally readable rather than maximally fused. It is suitable for
architecture tests, small-scale training, and interview walkthroughs—not for claiming
state-of-the-art model quality.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from medslm_foundry.schemas.training import TinyTransformerConfig


class RMSNorm(nn.Module):  # type: ignore[misc]
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        input_dtype = value.dtype
        value = value.float()
        variance = value.pow(2).mean(dim=-1, keepdim=True)
        value = value * torch.rsqrt(variance + self.eps)
        return (self.weight * value).to(input_dtype)


def rotate_half(value: torch.Tensor) -> torch.Tensor:
    half = value.shape[-1] // 2
    first = value[..., :half]
    second = value[..., half:]
    return torch.cat((-second, first), dim=-1)


def apply_rotary_position_embedding(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q/k: [batch, heads, sequence, head_dim]; cos/sin: [sequence, head_dim]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    query_rotated = query * cos + rotate_half(query) * sin
    key_rotated = key * cos + rotate_half(key) * sin
    return query_rotated, key_rotated


class RotaryEmbedding(nn.Module):  # type: ignore[misc]
    def __init__(self, head_dim: int, max_sequence_length: int, theta: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_sequence_length).float()
        frequencies = torch.outer(positions, inv_freq)
        emb = torch.cat((frequencies, frequencies), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, sequence_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        if sequence_length > self.cos_cached.shape[0]:
            raise ValueError("sequence length exceeds rotary cache")
        return self.cos_cached[:sequence_length], self.sin_cached[:sequence_length]


class CausalSelfAttention(nn.Module):  # type: ignore[misc]
    def __init__(self, config: TinyTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.use_bias)
        self.output = nn.Linear(config.hidden_size, config.hidden_size, bias=config.use_bias)
        self.dropout = nn.Dropout(config.dropout)
        self.rotary = RotaryEmbedding(self.head_dim, config.max_sequence_length, config.rope_theta)

    def _split_heads(self, value: torch.Tensor) -> torch.Tensor:
        batch, sequence, _ = value.shape
        return value.view(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, sequence, _ = hidden.shape
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)
        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)
        cos, sin = self.rotary(sequence)
        query, key = apply_rotary_position_embedding(query, key, cos.to(query.dtype), sin.to(query.dtype))

        if attention_mask is None:
            output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=self.config.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            causal = torch.tril(torch.ones(sequence, sequence, dtype=torch.bool, device=hidden.device))
            padding = attention_mask[:, None, None, :].to(torch.bool)
            mask = causal[None, None, :, :] & padding
            output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=mask,
                dropout_p=self.config.dropout if self.training else 0.0,
            )
        output = output.transpose(1, 2).contiguous().view(batch, sequence, -1)
        return self.dropout(self.output(output))


class SwiGLUFeedForward(nn.Module):  # type: ignore[misc]
    def __init__(self, config: TinyTransformerConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.feedforward_size, bias=config.use_bias)
        self.up = nn.Linear(config.hidden_size, config.feedforward_size, bias=config.use_bias)
        self.down = nn.Linear(config.feedforward_size, config.hidden_size, bias=config.use_bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.silu(self.gate(hidden)) * self.up(hidden)))


class TransformerBlock(nn.Module):  # type: ignore[misc]
    def __init__(self, config: TinyTransformerConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size)
        self.attention = CausalSelfAttention(config)
        self.feedforward_norm = RMSNorm(config.hidden_size)
        self.feedforward = SwiGLUFeedForward(config)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden), attention_mask=attention_mask)
        hidden = hidden + self.feedforward(self.feedforward_norm(hidden))
        return hidden


class TinyDecoderLM(nn.Module):  # type: ignore[misc]
    """Decoder-only transformer language model with tied input/output embeddings."""

    def __init__(self, config: TinyTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config.max_sequence_length:
            raise ValueError("input sequence exceeds model maximum")
        hidden = self.token_embedding(input_ids)
        for block in self.blocks:
            hidden = block(hidden, attention_mask=attention_mask)
        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden)
        result: dict[str, torch.Tensor] = {"logits": logits}
        if targets is not None:
            result["loss"] = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return result

    def parameter_count(self, *, include_tied_once: bool = True) -> int:
        if include_tied_once:
            return sum(parameter.numel() for parameter in self.parameters())
        return sum(parameter.numel() for parameter in self.named_parameters(recurse=True))

    @torch.no_grad()  # type: ignore[misc]
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        generated = input_ids
        for _ in range(max_new_tokens):
            context = generated[:, -self.config.max_sequence_length :]
            logits = self(context)["logits"][:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits = logits.masked_fill(logits < values[:, -1, None], -torch.inf)
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            generated = torch.cat((generated, next_token), dim=1)
            if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                break
        return generated


def estimate_model_memory_bytes(config: TinyTransformerConfig, dtype_bytes: int = 2) -> int:
    """Estimate parameter memory only; activations, gradients, optimizer, and KV cache are extra."""

    embedding = config.vocab_size * config.hidden_size
    per_layer_attention = 4 * config.hidden_size * config.hidden_size
    per_layer_ff = 3 * config.hidden_size * config.feedforward_size
    norms = (2 * config.num_layers + 1) * config.hidden_size
    parameters = embedding + config.num_layers * (per_layer_attention + per_layer_ff) + norms
    return parameters * dtype_bytes


def kv_cache_bytes_per_token(config: TinyTransformerConfig, dtype_bytes: int = 2) -> int:
    """KV-cache bytes per token per sequence for a dense decoder-only model."""

    return 2 * config.num_layers * config.hidden_size * dtype_bytes


def estimate_kv_cache_bytes(
    config: TinyTransformerConfig, batch_size: int, sequence_length: int, dtype_bytes: int = 2
) -> int:
    return batch_size * sequence_length * kv_cache_bytes_per_token(config, dtype_bytes)


def theoretical_attention_flops(config: TinyTransformerConfig, sequence_length: int) -> int:
    """Rough dense causal-attention multiply-add count, useful for scaling discussions."""

    head_dim = config.hidden_size // config.num_attention_heads
    pair_count = sequence_length * (sequence_length + 1) // 2
    return 2 * config.num_layers * config.num_attention_heads * pair_count * head_dim * 2


def model_memory_report(config: TinyTransformerConfig) -> dict[str, float]:
    param_bytes = estimate_model_memory_bytes(config)
    kv_per_token = kv_cache_bytes_per_token(config)
    return {
        "parameter_memory_mb": param_bytes / 1024**2,
        "kv_cache_bytes_per_token": float(kv_per_token),
        "kv_cache_mb_batch1_len1024": estimate_kv_cache_bytes(config, 1, 1024) / 1024**2,
        "kv_cache_mb_batch8_len2048": estimate_kv_cache_bytes(config, 8, 2048) / 1024**2,
        "attention_gflops_len1024": theoretical_attention_flops(config, 1024) / 1e9,
    }
