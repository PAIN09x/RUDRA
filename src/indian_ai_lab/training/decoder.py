"""Versioned scratch decoder with a native FP32 attention path."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def decoder_parameter_count(vocab_size: int, width: int, layers: int, ff_dim: int, tie_weights: bool) -> int:
    """Count trainable scalars without allocating a model or admitting it for execution."""
    embeddings = vocab_size * width * (1 if tie_weights else 2)
    block = 4 * width**2 + 3 * width * ff_dim + 2 * width
    return embeddings + layers * block + width


@dataclass(frozen=True)
class DecoderConfig:
    vocab_size: int
    model_dim: int = 128
    layers: int = 3
    heads: int = 4
    ff_dim: int = 384
    max_sequence_length: int = 64
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_base: float = 10_000.0
    tie_weights: bool = True
    init_std: float = 0.02
    schema_version: int = 1
    model_type: str = "scratch_decoder"

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1 or self.model_type != "scratch_decoder":
            raise ValueError("Unsupported decoder model configuration")
        for name, minimum, maximum in (
            ("vocab_size", 259, 16384), ("model_dim", 2, 1024), ("layers", 1, 16),
            ("heads", 1, 32), ("ff_dim", 1, 4096), ("max_sequence_length", 2, 512),
        ):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
        if self.model_dim % (2 * self.heads):
            raise ValueError("Each attention head requires a positive even width for RoPE")
        for name, minimum, maximum in (
            ("dropout", 0, 0.99), ("norm_eps", 1e-12, 0.1),
            ("rope_base", 2, 1e8), ("init_std", 1e-6, 1),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be finite and in [{minimum}, {maximum}]")
        if type(self.tie_weights) is not bool or self.parameter_count > 4_000_000:
            raise ValueError("Expected boolean tie_weights and at most 4,000,000 parameters")

    @property
    def parameter_count(self) -> int:
        return decoder_parameter_count(self.vocab_size, self.model_dim, self.layers, self.ff_dim, self.tie_weights)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_rope(value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent feature pairs at each sequence position."""
    even, odd = value[..., ::2], value[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class DecoderBlock(nn.Module):
    """Pre-normalized causal attention and SwiGLU."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        width = config.model_dim
        self.heads = config.heads
        self.head_width = width // self.heads
        self.attention_norm = nn.RMSNorm(width, eps=config.norm_eps)
        self.ff_norm = nn.RMSNorm(width, eps=config.norm_eps)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.gate_up = nn.Linear(width, 2 * config.ff_dim, bias=False)
        self.down = nn.Linear(config.ff_dim, width, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        projections = self.qkv(self.attention_norm(x)).reshape(batch, length, 3, self.heads, self.head_width)
        query, key, value = projections.permute(2, 0, 3, 1, 4).unbind()
        query, key = apply_rope(query, cos, sin), apply_rope(key, cos, sin)
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_width)
        attention = self.dropout(scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1))
        context = (attention @ value).transpose(1, 2).reshape(batch, length, width)
        x = x + self.dropout(self.attention_out(context))
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.dropout(self.down(F.silu(gate) * up))


class ScratchDecoder(nn.Module):
    """FP32 decoder with a single stored embedding tensor when tying weights."""

    def __init__(self, config: DecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.model_dim)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.model_dim, eps=config.norm_eps)
        self.head = None if config.tie_weights else nn.Linear(config.model_dim, config.vocab_size, bias=False)
        pairs = torch.arange(0, config.model_dim // config.heads, 2, dtype=torch.float32)
        angles = torch.arange(config.max_sequence_length, dtype=torch.float32).outer(
            config.rope_base ** (-pairs / (config.model_dim // config.heads))
        )
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=config.init_std)

    def forward(self, tokens: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.dtype != torch.long or not 1 <= tokens.shape[1] <= self.config.max_sequence_length:
            raise ValueError("Expected [batch, sequence] int64 tokens within the configured context")
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        allowed = positions[:, None] >= positions
        if attention_mask is not None:
            if attention_mask.shape != tokens.shape or attention_mask.dtype != torch.bool:
                raise ValueError("Expected boolean attention mask matching input tokens")
            # Mask invalid keys. Allow an invalid query to see itself so even fully masked rows remain finite.
            allowed = (allowed & attention_mask[:, None, None, :]) | (
                (positions[:, None] == positions) & ~attention_mask[:, None, :, None]
            )
        x = self.embedding(tokens)
        for block in self.blocks:
            x = block(x, allowed, self.rope_cos[:length], self.rope_sin[:length])
        x = self.norm(x)
        return F.linear(x, self.embedding.weight) if self.head is None else self.head(x)
