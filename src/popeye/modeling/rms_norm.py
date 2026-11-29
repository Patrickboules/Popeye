
"""RMSNorm implementation for the POPEYE LLaMA-style model."""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Input:
        x: (..., embedding_dim)

    Output:
        normalized: (..., embedding_dim)
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

        if dim <= 0:
            raise ValueError("dim must be positive.")

        if eps <= 0:
            raise ValueError("eps must be positive.")

        self.eps = eps

        # Learnable scaling parameter.
        # Initialized to ones.
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if x.ndim == 0 or x.shape[-1] != self.weight.numel():
            raise ValueError(
                "Input's last dimension must match RMSNorm dimension."
            )

        if not x.is_floating_point():
            raise TypeError("RMSNorm input must be a floating-point tensor.")

        input_dtype = x.dtype

        # Use float32 for half-precision inputs
        # to improve numerical stability.
        if input_dtype in (torch.float16, torch.bfloat16):
            x = x.float()

        # Calculate mean squared value.
        variance = x.pow(2).mean(
            dim=-1,
            keepdim=True
        )

        # Normalize.
        x = x * torch.rsqrt(variance + self.eps)

        # Apply learnable scaling parameter.
        x = x * self.weight.to(dtype=x.dtype)

        # Restore original input dtype.
        return x.to(dtype=input_dtype)
