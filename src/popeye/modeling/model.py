
"""Complete LLaMA-style Causal Language Model for POPEYE."""

from __future__ import annotations

from dataclasses import dataclass

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .embeddings import Embeddings
from .model_config import ModelConfig
from .rms_norm import RMSNorm
from .transformer_block import TransformerBlock


@dataclass
class CausalLMOutput:
    """Output returned by the language model."""

    logits: torch.Tensor

    loss: torch.Tensor | None = None

    kv_caches: tuple[
        tuple[torch.Tensor, torch.Tensor], ...
    ] | None = None


class PopeyeForCausalLM(nn.Module):
    """
    Complete decoder-only LLaMA-style language model.

    Input:
        input_ids: (batch, seq_len)

    Output:
        logits: (batch, seq_len, vocab_size)

    Optional:
        labels: (batch, seq_len)
        kv_caches: one KV cache per Transformer block
        use_cache: whether to return updated KV caches
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.config = config

        # 1. Token embeddings.
        self.embeddings = Embeddings(config)

        # 2. Stack Transformer blocks.
        self.layers = nn.ModuleList(
            [
                TransformerBlock(config)
                for _ in range(config.n_layers)
            ]
        )

        # 3. Final normalization.
        self.final_norm = RMSNorm(
            dim=config.embedding_dim,
            eps=config.norm_eps
        )

        # 4. Language Model Head.
        # Separate output weights, not tied to token embeddings.
        self.lm_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Initialize weights.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """
        Initialize Linear and Embedding weights.

        RMSNorm scaling parameters retain their initialization of ones.
        """

        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        kv_caches: Sequence[
            tuple[torch.Tensor, torch.Tensor]
        ] | None = None,
        use_cache: bool = False
    ) -> CausalLMOutput:

        # Validate input shape.
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape (batch, seq_len)."
            )

        if input_ids.shape[1] == 0:
            raise ValueError("Input sequence cannot be empty.")

        if input_ids.dtype == torch.bool or input_ids.is_floating_point():
            raise TypeError("input_ids must contain integer token IDs.")

        # Embedding layers require integer token IDs.
        input_ids = input_ids.long()

        batch_size, seq_len = input_ids.shape

        # Validate KV cache configuration.
        if kv_caches is not None:

            if not use_cache:
                raise ValueError(
                    "Set use_cache=True when providing KV caches."
                )

            if len(kv_caches) != self.config.n_layers:
                raise ValueError(
                    "The number of KV caches must equal n_layers."
                )

            past_lengths = []

            for cache in kv_caches:

                if (
                    not isinstance(cache, (tuple, list))
                    or len(cache) != 2
                ):
                    raise ValueError(
                        "Each layer cache must contain (key, value)."
                    )

                key, value = cache

                if (
                    not torch.is_tensor(key)
                    or not torch.is_tensor(value)
                    or key.ndim != 4
                    or value.ndim != 4
                ):
                    raise ValueError("Invalid KV cache tensors.")

                past_lengths.append(key.shape[2])

            if len(set(past_lengths)) != 1:
                raise ValueError(
                    "All Transformer layers must have equal cache lengths."
                )

            past_len = past_lengths[0]

        else:
            past_len = 0

        # Check context length.
        if past_len + seq_len > self.config.context_size:
            raise ValueError(
                "Input plus cached tokens exceeds context_size."
            )

        if labels is not None:

            if labels.shape != input_ids.shape:
                raise ValueError(
                    "labels must have the same shape as input_ids."
                )

            if labels.device != input_ids.device:
                raise ValueError(
                    "labels and input_ids must be on the same device."
                )

            if labels.dtype == torch.bool or labels.is_floating_point():
                raise TypeError("labels must contain integer token IDs.")

            if self.config.pad_id is None:
                raise ValueError(
                    "Configure pad_id using ModelConfig.from_tokenizer()."
                )

            if kv_caches is not None:
                raise ValueError(
                    "Do not provide KV caches when computing training loss."
                )

            if seq_len < 2:
                raise ValueError(
                    "At least two tokens are required to calculate next-token loss."
                )

        # 1. Token embeddings.
        x = self.embeddings(input_ids)

        # 2. Transformer blocks.
        updated_caches = []

        for i, layer in enumerate(self.layers):

            layer_cache = (
                kv_caches[i]
                if kv_caches is not None
                else None
            )

            x, updated_cache = layer(
                x,
                kv_cache=layer_cache,
                use_cache=use_cache
            )

            if use_cache:
                updated_caches.append(updated_cache)

        # 3. Final normalization.
        x = self.final_norm(x)

        # 4. Generate vocabulary logits.
        logits = self.lm_head(x)

        # 5. Calculate causal language modeling loss.
        loss = None

        if labels is not None:

            # Predict token t+1 using logits at position t.
            shift_logits = logits[:, :-1, :].contiguous().float()

            shift_labels = labels[:, 1:].contiguous().long()

            # Ignore padding and any pre-masked labels.
            shift_labels = shift_labels.masked_fill(
                shift_labels == self.config.pad_id,
                -100
            )

            valid_targets = shift_labels != -100

            if not valid_targets.any():
                raise ValueError(
                    "No valid targets remain after padding is ignored."
                )

            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )

        # 6. Return model output.
        return CausalLMOutput(
            logits=logits,
            loss=loss,
            kv_caches=(
                tuple(updated_caches)
                if use_cache
                else None
            )
        )

    def num_parameters(self) -> int:
        """Return the total number of model parameters."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
        )
