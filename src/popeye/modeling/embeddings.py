
"""Token embeddings for the POPEYE LLaMA-style model."""

from __future__ import annotations

import torch
from torch import nn

from .model_config import ModelConfig


class Embeddings(nn.Module):
    """
    Converts token IDs into dense embedding vectors.

    Input:
        token_ids: (batch_size, sequence_length)

    Output:
        embeddings: (batch_size, sequence_length, embedding_dim)

    Positional information is handled separately through RoPE
    inside the attention mechanism.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.token_embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Convert token IDs into token embeddings.

        Args:
            token_ids: Integer tensor of shape (batch, sequence_length).

        Returns:
            Token embeddings of shape
            (batch, sequence_length, embedding_dim).
        """

        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape (batch_size, sequence_length)."
            )

        return self.token_embedding(token_ids)
