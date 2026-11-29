
"""Grouped Query Attention for the POPEYE LLaMA-style model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_config import ModelConfig
from .rope import RotaryEmbedding


class MultiHeadAttention(nn.Module):
    """
    LLaMA-style Grouped Query Causal Self-Attention.

    Input:
        x: (batch, seq_len, embedding_dim)

    KV cache:
        key:   (batch, n_kv_heads, past_len, head_dim)
        value: (batch, n_kv_heads, past_len, head_dim)

    Output:
        output: (batch, seq_len, embedding_dim)
        updated_cache: (key, value) or None
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.embedding_dim = config.embedding_dim
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.d_k = config.d_k
        self.context_size = config.context_size
        self.dropout_p = config.dropout

        # Query projection: 12 heads.
        self.q_proj = nn.Linear(
            self.embedding_dim,
            self.n_heads * self.d_k,
            bias=config.qkv_bias
        )

        # Key projection: 4 heads.
        self.k_proj = nn.Linear(
            self.embedding_dim,
            self.n_kv_heads * self.d_k,
            bias=config.qkv_bias
        )

        # Value projection: 4 heads.
        self.v_proj = nn.Linear(
            self.embedding_dim,
            self.n_kv_heads * self.d_k,
            bias=config.qkv_bias
        )

        # Output projection.
        self.o_proj = nn.Linear(
            self.embedding_dim,
            self.embedding_dim,
            bias=config.output_bias
        )

        # Rotary positional embeddings.
        self.rope = RotaryEmbedding(config)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None
    ]:

        # Validate input.
        if x.ndim != 3:
            raise ValueError(
                "Input must have shape (batch, seq_len, embedding_dim)."
            )

        batch_size, seq_len, embedding_dim = x.shape

        if embedding_dim != self.embedding_dim:
            raise ValueError(
                "Input embedding dimension does not match configuration."
            )

        if seq_len == 0:
            raise ValueError("Input sequence cannot be empty.")

        # Project Q, K and V.
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape into attention heads.
        q = q.view(
            batch_size,
            seq_len,
            self.n_heads,
            self.d_k
        ).transpose(1, 2)

        k = k.view(
            batch_size,
            seq_len,
            self.n_kv_heads,
            self.d_k
        ).transpose(1, 2)

        v = v.view(
            batch_size,
            seq_len,
            self.n_kv_heads,
            self.d_k
        ).transpose(1, 2)

        # Handle previous KV cache.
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
                raise ValueError("Invalid KV-cache shapes.")

            if (
                past_key.shape[0] != batch_size
                or past_key.shape[1] != self.n_kv_heads
                or past_key.shape[3] != self.d_k
            ):
                raise ValueError(
                    "KV-cache dimensions do not match configuration."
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

            past_len = past_key.shape[2]

        total_len = past_len + seq_len

        if total_len > self.context_size:
            raise ValueError(
                f"Sequence length {total_len} exceeds "
                f"context_size {self.context_size}."
            )

        # Apply RoPE to Q and K.
        # New tokens receive positions starting at past_len.
        q, k = self.rope(
            q,
            k,
            position_offset=past_len
        )

        # Append previous rotated keys and values.
        if kv_cache is not None:
            k = torch.cat([past_key, k], dim=2)
            v = torch.cat([past_value, v], dim=2)

        # Save updated cache when requested.
        updated_cache = (k, v) if use_cache else None

        # Construct causal attention mask.
        if past_len == 0:

            # Initial prompt: standard causal attention.
            attn_mask = None
            is_causal = True

        elif seq_len == 1:

            # Single-token decoding:
            # all cached keys are previous or current tokens.
            attn_mask = None
            is_causal = False

        else:

            # Multi-token cached decoding:
            # prevent tokens from attending to future tokens.
            q_positions = torch.arange(
                past_len,
                total_len,
                device=x.device
            )

            k_positions = torch.arange(
                total_len,
                device=x.device
            )

            attn_mask = (
                k_positions.unsqueeze(0)
                <= q_positions.unsqueeze(1)
            )

            is_causal = False

        # Disable attention dropout during evaluation.
        dropout_p = (
            self.dropout_p if self.training else 0.0
        )

        # Optimized scaled dot-product attention with native GQA.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=True
        )

        # Merge attention heads.
        out = out.transpose(1, 2).contiguous()

        out = out.view(
            batch_size,
            seq_len,
            self.embedding_dim
        )

        # Final output projection.
        out = self.o_proj(out)

        return out, updated_cache
