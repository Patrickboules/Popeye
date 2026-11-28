"""Token and position embeddings, the first layer of POPEYE."""

from __future__ import annotations

import torch
from torch import nn

from Popeye.src.model_config import ModelConfig


class Embeddings(nn.Module):
    """Learned token embeddings and learned absolute position embeddings."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.context_size, config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, token_ids: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        """Maps token ids [batch, seq] to token + position vectors [batch, seq, embedding_dim].

        ``position_offset`` is the number of tokens already in the KV cache, so new tokens
        get positions offset .. offset + seq - 1 instead of starting again at 0.
        """
        seq_len = token_ids.size(1)
        positions = torch.arange(position_offset, position_offset + seq_len, device=token_ids.device)
        try:
            # checked up front: on a GPU an out-of-range lookup fails asynchronously, outside this try
            if position_offset + seq_len > self.position_embedding.num_embeddings:
                raise IndexError("position index out of range")
            position_vectors = self.position_embedding(positions)
        except IndexError as error:
            raise ValueError(
                f"positions {position_offset}..{position_offset + seq_len - 1} exceed the "
                f"{self.position_embedding.num_embeddings} positions of the context"
            ) from error
        return self.dropout(self.token_embedding(token_ids) + position_vectors)
