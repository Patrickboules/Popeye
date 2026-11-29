
"""Rotary Positional Embeddings for the POPEYE LLaMA-style model."""

from __future__ import annotations

import torch
import torch.nn as nn

from .model_config import ModelConfig


class RotaryEmbedding(nn.Module):
    """
    Implements Rotary Positional Embeddings (RoPE).

    Expected input:
        q: (batch, n_heads, seq_len, head_dim)
        k: (batch, n_kv_heads, seq_len, head_dim)

    Returns:
        rotated_q: same shape as q
        rotated_k: same shape as k

    Position information is applied to Q and K, not V.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.dim = config.d_k
        self.max_seq_len = config.context_size
        self.theta = config.rope_theta

        if self.dim % 2 != 0:
            raise ValueError(
                "RoPE requires an even head dimension."
            )

        # Calculate inverse frequencies.
        inv_freq = 1.0 / (
            self.theta ** (
                torch.arange(
                    0,
                    self.dim,
                    2,
                    dtype=torch.float32
                ) / self.dim
            )
        )

        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False
        )

    @staticmethod
    def rotate(x: torch.Tensor,
               cos: torch.Tensor,
               sin: torch.Tensor) -> torch.Tensor:
        """
        Apply pairwise rotary transformation.

        x shape:
            (batch, heads, seq_len, head_dim)

        cos/sin shape:
            (seq_len, head_dim // 2)
        """

        original_dtype = x.dtype

        # Compute rotations in float32 for numerical stability.
        x = x.float()

        # Separate even and odd dimensions into pairs.
        x = x.reshape(*x.shape[:-1], -1, 2)

        x_even = x[..., 0]
        x_odd = x[..., 1]

        # Broadcast across batch and attention heads.
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]

        # Apply 2D rotation.
        rotated = torch.stack(
            (
                x_even * cos - x_odd * sin,
                x_even * sin + x_odd * cos
            ),
            dim=-1
        )

        return rotated.flatten(-2).to(dtype=original_dtype)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE to query and key tensors.

        position_offset is the number of previously cached tokens.
        """

        if q.ndim != 4 or k.ndim != 4:
            raise ValueError(
                "Q and K must have shape (batch, heads, seq_len, head_dim)."
            )

        if q.shape[0] != k.shape[0]:
            raise ValueError("Q and K batch sizes must match.")

        if q.shape[2] != k.shape[2]:
            raise ValueError("Q and K sequence lengths must match.")

        if q.shape[-1] != self.dim or k.shape[-1] != self.dim:
            raise ValueError("Q and K head dimensions must match RoPE.")

        if q.device != k.device or q.dtype != k.dtype:
            raise ValueError("Q and K must have the same device and dtype.")

        if not q.is_floating_point():
            raise TypeError("Q and K must be floating-point tensors.")

        if not isinstance(position_offset, int) or position_offset < 0:
            raise ValueError("position_offset must be a non-negative integer.")

        seq_len = q.shape[2]

        if seq_len == 0:
            raise ValueError("Sequence length cannot be zero.")

        if position_offset + seq_len > self.max_seq_len:
            raise ValueError(
                "Position range exceeds the configured context length."
            )

        # Generate absolute token positions.
        positions = torch.arange(
            position_offset,
            position_offset + seq_len,
            device=q.device,
            dtype=torch.float32
        )

        # Keep frequency calculations in float32.
        inv_freq = self.inv_freq.to(
            device=q.device,
            dtype=torch.float32
        )

        # Position-frequency combinations.
        freqs = torch.outer(positions, inv_freq)

        # Calculate rotation coefficients.
        cos = freqs.cos()
        sin = freqs.sin()

        # Apply identical positional rotations to Q and K.
        q_rot = self.rotate(q, cos, sin)
        k_rot = self.rotate(k, cos, sin)

        return q_rot, k_rot
