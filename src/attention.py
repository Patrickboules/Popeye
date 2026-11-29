
"""
attention.py -- Multi-Head Causal Self-Attention

Features:
- Multi-head self-attention
- Causal masking
- Scaled dot-product attention
- Autoregressive KV caching
- Configurable attention dropout
- Input and cache validation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-head causal self-attention.

    Input:
        x: (batch_size, seq_len, embedding_dim)

    Output:
        output: (batch_size, seq_len, embedding_dim)
        updated_cache: (key, value) or None
    """

    def __init__(self, config):
        super().__init__()

        self.embedding_dim = config.embedding_dim
        self.d_k = config.d_k
        self.n_heads = config.n_heads
        self.context_size = config.context_size

        # Validate configuration
        if self.n_heads <= 0 or self.d_k <= 0:
            raise ValueError("n_heads and d_k must be positive.")

        if self.embedding_dim != self.n_heads * self.d_k:
            raise ValueError(
                "embedding_dim must equal n_heads * d_k."
            )

        if self.context_size <= 0:
            raise ValueError("context_size must be positive.")

        # Query, Key, Value projections
        self.W_q = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=config.qkv_bias
        )

        self.W_k = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=config.qkv_bias
        )

        self.W_v = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=config.qkv_bias
        )

        # Output projection
        self.W_o = nn.Linear(
            self.embedding_dim,
            self.embedding_dim
        )

        # Attention dropout
        dropout_p = config.dropout

        if not 0.0 <= dropout_p < 1.0:
            raise ValueError(
                "dropout must be between 0 and 1."
            )

        self.attn_dropout = nn.Dropout(dropout_p)

        # Causal mask
        mask = torch.tril(
            torch.ones(
                self.context_size,
                self.context_size,
                dtype=torch.bool
            )
        )

        self.register_buffer(
            "mask",
            mask,
            persistent=False
        )

    def forward(self, x, kv_cache=None, use_cache=False):

        # Validate input
        if x.ndim != 3:
            raise ValueError(
                "Input must have shape (batch, seq_len, embedding_dim)."
            )

        batch_size, seq_len, embedding_dim = x.shape

        if embedding_dim != self.embedding_dim:
            raise ValueError(
                "Input embedding dimension does not match embedding_dim."
            )

        if seq_len == 0:
            raise ValueError("Input sequence cannot be empty.")

        # Project Q, K, V and split into heads
        q = self.W_q(x).reshape(
            batch_size, seq_len,
            self.n_heads, self.d_k
        ).transpose(1, 2)

        k = self.W_k(x).reshape(
            batch_size, seq_len,
            self.n_heads, self.d_k
        ).transpose(1, 2)

        v = self.W_v(x).reshape(
            batch_size, seq_len,
            self.n_heads, self.d_k
        ).transpose(1, 2)

        # Handle KV cache
        past_len = 0

        if kv_cache is not None:

            if (
                not isinstance(kv_cache, (tuple, list))
                or len(kv_cache) != 2
            ):
                raise ValueError(
                    "kv_cache must contain (key, value)."
                )

            past_key, past_value = kv_cache

            if (
                not torch.is_tensor(past_key)
                or not torch.is_tensor(past_value)
            ):
                raise ValueError(
                    "Cached keys and values must be tensors."
                )

            if (
                past_key.ndim != 4
                or past_value.ndim != 4
                or past_key.shape != past_value.shape
            ):
                raise ValueError(
                    "Invalid KV-cache tensor shapes."
                )

            if (
                past_key.shape[0] != batch_size
                or past_key.shape[1] != self.n_heads
                or past_key.shape[3] != self.d_k
            ):
                raise ValueError(
                    "KV-cache dimensions do not match the input."
                )

            if (
                past_key.device != k.device
                or past_value.device != v.device
            ):
                raise ValueError(
                    "KV cache and input must be on the same device."
                )

            if (
                past_key.dtype != k.dtype
                or past_value.dtype != v.dtype
            ):
                raise ValueError(
                    "KV cache and new projections must have matching dtypes."
                )

            past_len = past_key.size(2)

            # Append previous keys and values
            k = torch.cat(
                [past_key, k],
                dim=2
            )

            v = torch.cat(
                [past_value, v],
                dim=2
            )

        total_len = past_len + seq_len

        # Check maximum context length
        if total_len > self.context_size:
            raise ValueError(
                f"Sequence length {total_len} exceeds "
                f"context_size {self.context_size}."
            )

        # Return updated cache only when requested
        updated_cache = (k, v) if use_cache else None

        # Scaled dot-product attention
        scores = q @ k.transpose(-2, -1)

        scores = scores / (self.d_k ** 0.5)

        # Cache-aware causal masking
        causal = self.mask[
            past_len:total_len,
            :total_len
        ]

        scores = scores.masked_fill(
            ~causal,
            float("-inf")
        )

        # Softmax and attention dropout
        weights = F.softmax(
            scores,
            dim=-1
        )

        weights = self.attn_dropout(weights)

        # Weighted sum of values
        out = weights @ v

        # Concatenate attention heads
        out = out.transpose(1, 2).contiguous().view(
            batch_size,
            seq_len,
            self.embedding_dim
        )

        # Final output projection
        out = self.W_o(out)

        return out, updated_cache
