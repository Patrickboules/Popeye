"""Deterministic order of training windows, resumable from the step number alone."""

from __future__ import annotations

import numpy as np


class StepSampler:
    """Stream of window indices: epoch e is a permutation seeded by (seed, e).

    The batch for optimizer step ``s`` depends only on ``s``, so a resumed run sees exactly
    the data an uninterrupted run would have seen.
    """

    def __init__(self, num_windows: int, batch_windows: int, seed: int) -> None:
        if num_windows < 1:
            raise ValueError("Dataset is empty.")
        self.n = num_windows
        self.batch = batch_windows
        self.seed = seed
        self._perm_epoch = -1
        self._perm: np.ndarray | None = None

    def _permutation(self, epoch: int) -> np.ndarray:
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
            self._perm_epoch = epoch
        return self._perm

    def indices(self, step: int) -> np.ndarray:
        positions = np.arange(step * self.batch, (step + 1) * self.batch)
        epochs = positions // self.n
        out = np.empty(self.batch, dtype=np.int64)
        for e in np.unique(epochs):
            mask = epochs == e
            out[mask] = self._permutation(int(e))[positions[mask] % self.n]
        return out

    def epoch_of(self, step: int) -> float:
        return step * self.batch / self.n
