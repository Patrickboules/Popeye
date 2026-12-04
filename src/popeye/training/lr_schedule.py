"""Learning-rate schedule: linear warm-up, then cosine decay to a floor."""

from __future__ import annotations

import math


class CosineSchedule:
    """lr(step) for the optimizer update number ``step`` (0-based)."""

    def __init__(self, lr: float, min_lr_ratio: float, warmup_steps: int, max_steps: int) -> None:
        self.lr = lr
        self.min_lr = lr * min_lr_ratio
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.lr * (step + 1) / self.warmup_steps
        if step >= self.max_steps:
            return self.min_lr
        progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        return self.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (self.lr - self.min_lr)
