"""POPEYE's tokenizer: a thin wrapper around ``tokenizer/metaspace/tokenizer.json``.

The saved tokenizer already contains everything (normalization pipeline, Metaspace +
punctuation + digit pre-tokenizer, BPE with byte fallback, decoder), so this class only
gives it a small, stable interface for training and inference code.

Usage:
    tok = PopeyeTokenizer()
    ids = tok.encode("أنا عايز أقولك حاجة", add_eos=True)
    tok.decode(ids)
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer


class BilingualTokenizer:
    """Encodes text to token ids and back with the trained BPE tokenizer."""

    EOS = "[EOS]"
    PAD = "[PAD]"

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path(__file__).resolve().parents[3] / "tokenizer" / "metaspace" / "tokenizer.json"
        self._tokenizer = Tokenizer.from_file(str(self.path))
        self.eos_id = self._tokenizer.token_to_id(self.EOS)
        self.pad_id = self._tokenizer.token_to_id(self.PAD)
        if self.eos_id is None or self.pad_id is None:
            raise ValueError(f"{self.path} is missing {self.EOS} or {self.PAD}")

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def __len__(self) -> int:
        return self.vocab_size

    def normalize(self, text: str) -> str:
        """The text exactly as the tokenizer sees it after the normalization pipeline."""
        return self._tokenizer.normalizer.normalize_str(text)

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = self._tokenizer.encode(
            text,
            add_special_tokens=False
        ).ids

        return ids + [self.eos_id] if add_eos else ids


    def encode_batch(
        self,
        texts: list[str],
        add_eos: bool = False
    ) -> list[list[int]]:

        encodings = self._tokenizer.encode_batch(
            texts,
            add_special_tokens=False
        )

        return [
            e.ids + [self.eos_id] if add_eos else e.ids
            for e in encodings
        ]

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """Turns ids back into text; [EOS] and [PAD] are dropped unless ``skip_special`` is False."""
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special)

    def tokens(self, text: str) -> list[str]:
        """The token strings for a text, for inspection."""
        return self._tokenizer.encode(text).tokens
