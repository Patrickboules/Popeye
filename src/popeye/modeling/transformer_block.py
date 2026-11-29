
"""LLaMA-style Transformer Block for POPEYE."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feedforward import FeedForward
from .model_config import ModelConfig
from .rms_norm import RMSNorm


class TransformerBlock(nn.Module):
    """
    Pre-Norm LLaMA Transformer Block.

    Architecture:
        RMSNorm -> GQA Attention -> Residual
        RMSNorm -> SwiGLU FeedForward -> Residual

    Input:
        x: (batch, seq_len, embedding_dim)

    Output:
        output: (batch, seq_len, embedding_dim)
        updated_cache: (key, value) or None
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        # First normalization.
        self.attention_norm = RMSNorm(
            dim=config.embedding_dim,
            eps=config.norm_eps
        )

        # Grouped Query Attention.
        self.attention = MultiHeadAttention(config)

        # Second normalization.
        self.ffn_norm = RMSNorm(
            dim=config.embedding_dim,
            eps=config.norm_eps
        )

        # SwiGLU FeedForward.
        self.feed_forward = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None
    ]:

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape (batch, seq_len, embedding_dim)."
            )

        # First sublayer: Attention + residual connection.
        residual = x

        normalized_x = self.attention_norm(x)

        attention_output, updated_cache = self.attention(
            normalized_x,
            kv_cache=kv_cache,
            use_cache=use_cache
        )

        x = residual + attention_output

        # Second sublayer: FeedForward + residual connection.
        residual = x

        normalized_x = self.ffn_norm(x)

        ffn_output = self.feed_forward(normalized_x)

        x = residual + ffn_output

        return x, updated_cache
