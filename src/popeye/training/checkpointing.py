"""Atomic checkpoints, safe against Colab disconnects mid-write."""

from __future__ import annotations

import os
import re
from pathlib import Path

import torch

_PATTERN = re.compile(r"^ckpt_(\d{7})\.pt$")


class Checkpointer:
    """Writes ``ckpt_<step>.pt`` files, keeps the newest few, and finds the latest."""

    def __init__(self, out_dir: str | Path, keep_last: int) -> None:
        self.dir = Path(out_dir)
        self.keep_last = keep_last
        self.dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, step: int) -> Path:
        return self.dir / f"ckpt_{step:07d}.pt"

    def save(self, state: dict, step: int) -> Path:
        path = self.path_for(step)
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)  # a half-written file is never named ckpt_*.pt
        self._prune()
        return path

    def save_best(self, state: dict) -> Path:
        path = self.dir / "best.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)
        return path

    def steps(self) -> list[int]:
        found = [int(m.group(1)) for p in self.dir.iterdir() if (m := _PATTERN.match(p.name))]
        return sorted(found)

    def latest(self) -> Path | None:
        steps = self.steps()
        return self.path_for(steps[-1]) if steps else None

    def load(self, path: str | Path, map_location: str | torch.device = "cpu") -> dict:
        return torch.load(path, map_location=map_location, weights_only=True)

    def _prune(self) -> None:
        for step in self.steps()[: -self.keep_last]:
            self.path_for(step).unlink(missing_ok=True)
        for tmp in self.dir.glob("*.tmp"):
            tmp.unlink(missing_ok=True)
