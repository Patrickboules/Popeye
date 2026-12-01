"""Read fixed-length next-token examples from a packed corpus binary."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


_TOKEN_DTYPE = np.dtype("<u2")


class PackedDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Return shifted input and target tensors, dropping any incomplete tail.

    Consecutive windows share one token so each complete window provides
    ``sequence_length`` next-token targets, including at window boundaries.
    """

    def __init__(self, path: str | Path, sequence_length: int) -> None:
        if not isinstance(sequence_length, int) or sequence_length < 1:
            raise ValueError("sequence_length must be positive and integral")

        self.path = Path(path)
        self.sequence_length = sequence_length
        token_count, extra_bytes = divmod(self.path.stat().st_size, _TOKEN_DTYPE.itemsize)
        if extra_bytes:
            raise ValueError(f"{self.path} must have a byte size that is a multiple of 2")
        if token_count <= sequence_length:
            raise ValueError(f"{self.path} must contain at least {sequence_length + 1} tokens")

        self._window_count = (token_count - 1) // sequence_length
        self._tokens: np.memmap | None = None

    def __len__(self) -> int:
        return self._window_count

    def __getstate__(self) -> dict[str, object]:
        # Spawned DataLoader workers reopen the file instead of receiving a copy.
        return {**self.__dict__, "_tokens": None}

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(index)

        if self._tokens is None:
            self._tokens = np.memmap(self.path, dtype=_TOKEN_DTYPE, mode="r")

        start = index * self.sequence_length
        stop = start + self.sequence_length + 1
        window = torch.from_numpy(self._tokens[start:stop].astype(np.int64))
        return window[:-1], window[1:]
