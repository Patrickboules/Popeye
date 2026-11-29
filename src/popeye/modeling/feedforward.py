
"""SwiGLU FeedForward network for the POPEYE LLaMA-style model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_config import ModelConfig


class FeedForward(nn.Module):
    """
    LLaMA-style SwiGLU FeedForward network.

    Input:
        x: (batch_size, seq_len, embedding_dim)

    Output:
        output: (batch_size, seq_len, embedding_dim)
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        dim = config.embedding_dim
        hidden_dim = config.d_ff

        # Gate projection
        self.gate_proj = nn.Linear(
            dim,
            hidden_dim,
            bias=config.ffn_bias
        )

        # Up projection
        self.up_proj = nn.Linear(
            dim,
            hidden_dim,
            bias=config.ffn_bias
        )

        # Down projection
        self.down_proj = nn.Linear(
            hidden_dim,
            dim,
            bias=config.ffn_bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the SwiGLU transformation.
        """

        if x.shape[-1] != self.gate_proj.in_features:
            raise ValueError(
                "Input dimension must match embedding_dim."
            )

        # Apply gating mechanism.
        gate = F.silu(self.gate_proj(x))

        # Expand input representation.
        up = self.up_proj(x)

        # Combine gated and expanded representations.
        hidden = gate * up

        # Project back to embedding dimension.
        output = self.down_proj(hidden)

        return output
