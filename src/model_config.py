"""POPEYE's model configuration.

One dataclass holds every size that defines the model. The defaults follow GPT-2 small
(12 layers, 768 wide, 12 heads, 1024 context), which with POPEYE's 32,768-token vocab and
tied input/output embeddings comes to about 110M parameters.

Usage:
    config = ModelConfig()                          # defaults
    config = ModelConfig.from_tokenizer(tokenizer)  # vocab size taken from the tokenizer
    config.num_parameters()
    config.save(path); ModelConfig.load(path)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.bilingual_tokenizer import BilingualTokenizer


@dataclass(frozen=True)
class ModelConfig:
    """Sizes of a GPT-style decoder-only transformer."""

    vocab_size: int = 32_768  # rows of the embedding table; must match the tokenizer
    context_size: int = 1_024  # tokens per training window; must match training_shards.py
    embedding_dim: int = 768  # width of every token vector (d_model)
    dropout: float = 0.1
    n_layers: int = 12          # how many Transformer blocks to stack

    n_heads: int = 12
    qkv_bias: bool = False
    pad_id: int = 0

    @property
    def d_k(self):
        """The width of one head's Query, Key and Value vectors."""
        return self.embedding_dim // self.n_heads
