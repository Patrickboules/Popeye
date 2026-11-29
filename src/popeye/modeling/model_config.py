
"""Configuration for the POPEYE LLaMA-style language model."""

from __future__ import annotations

from dataclasses import dataclass

from ..tokenization.bilingual_tokenizer import BilingualTokenizer


@dataclass(frozen=True)
class ModelConfig:
    """Defines the architecture and dimensions of the model."""

    # Vocabulary and sequence
    vocab_size: int = 32_768
    context_size: int = 1_024

    # Transformer dimensions
    embedding_dim: int = 768
    n_layers: int = 12

    # Grouped Query Attention
    n_heads: int = 12
    n_kv_heads: int = 4

    # SwiGLU configuration
    multiple_of: int = 256
    ffn_dim_multiplier: float | None = None

    # Positional encoding
    rope_theta: float = 500_000.0

    # Normalization
    norm_eps: float = 1e-5

    # Regularization
    dropout: float = 0.0

    # Projection biases
    qkv_bias: bool = False
    output_bias: bool = False
    ffn_bias: bool = False

    # Special token IDs
    pad_id: int | None = None
    eos_id: int | None = None

    def __post_init__(self) -> None:
        """Validate configuration dimensions and parameters."""

        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if self.context_size <= 0:
            raise ValueError("context_size must be positive.")

        if self.embedding_dim <= 0 or self.n_layers <= 0:
            raise ValueError("embedding_dim and n_layers must be positive.")

        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("Attention head counts must be positive.")

        if self.embedding_dim % self.n_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by n_heads."
            )

        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                "n_heads must be divisible by n_kv_heads."
            )

        if self.d_k % 2 != 0:
            raise ValueError(
                "Head dimension must be even for standard RoPE."
            )

        if self.multiple_of <= 0:
            raise ValueError("multiple_of must be positive.")

        if self.rope_theta <= 0 or self.norm_eps <= 0:
            raise ValueError("RoPE theta and norm epsilon must be positive.")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        if (
            self.ffn_dim_multiplier is not None
            and self.ffn_dim_multiplier <= 0
        ):
            raise ValueError("ffn_dim_multiplier must be positive.")

        for name, token_id in (
            ("pad_id", self.pad_id),
            ("eos_id", self.eos_id),
        ):
            if token_id is not None and not 0 <= token_id < self.vocab_size:
                raise ValueError(f"{name} is outside the vocabulary.")

        if (
            self.pad_id is not None
            and self.eos_id is not None
            and self.pad_id == self.eos_id
        ):
            raise ValueError("PAD and EOS must have different token IDs.")

    @property
    def d_k(self) -> int:
        """Dimension of each attention head."""

        return self.embedding_dim // self.n_heads

    @property
    def n_rep(self) -> int:
        """Number of query heads sharing each KV head."""

        return self.n_heads // self.n_kv_heads

    @property
    def kv_dim(self) -> int:
        """Combined dimension of the key/value projections."""

        return self.n_kv_heads * self.d_k

    @property
    def d_ff(self) -> int:
        """Calculate the rounded SwiGLU hidden dimension."""

        hidden_dim = int((8 * self.embedding_dim) / 3)

        if self.ffn_dim_multiplier is not None:
            hidden_dim = int(
                hidden_dim * self.ffn_dim_multiplier
            )

        hidden_dim = (
            self.multiple_of
            * (
                (hidden_dim + self.multiple_of - 1)
                // self.multiple_of
            )
        )

        return hidden_dim

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: BilingualTokenizer | None = None,
        **overrides,
    ) -> ModelConfig:
        """Build configuration using the actual tokenizer vocabulary and IDs."""

        tokenizer = tokenizer or BilingualTokenizer()

        values = {
            "vocab_size": tokenizer.vocab_size,
            "pad_id": tokenizer.pad_id,
            "eos_id": tokenizer.eos_id,
        }

        values.update(overrides)

        return cls(**values)
