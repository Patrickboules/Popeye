"""Hyper-parameters for pre-training POPEYE."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    """Everything the trainer needs, apart from the model itself."""

    # Data: the folder written by `popeye.data.pack_corpus` (train.bin, eval.bin, meta.json).
    data_dir: str = "data/processed/pretraining"
    out_dir: str = "runs/popeye"

    # Batch: batch_windows windows per optimizer step (x 1024 tokens each).
    batch_windows: int = 512  # 512 windows x 1,024 tokens = ~0.5M tokens per step
    micro_batch_windows: int = 4  # what fits on the GPU (4 fits a 16 GB T4); accumulation fills the rest

    # Length of the run.
    max_steps: int = 4_000

    # Optimizer.
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Housekeeping.
    eval_every: int = 250
    eval_windows: int = 512
    save_every: int = 250
    keep_last: int = 3
    log_every: int = 10
    seed: int = 1337

    # Hardware: "auto" picks bf16, else fp16 + GradScaler on CUDA, else fp32 on CPU.
    device: str = "auto"
    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    compile: bool = False

    def __post_init__(self) -> None:
        if self.batch_windows <= 0 or self.micro_batch_windows <= 0:
            raise ValueError("Batch sizes must be positive.")
        if self.batch_windows % self.micro_batch_windows != 0:
            raise ValueError("batch_windows must be a multiple of micro_batch_windows.")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps).")
        if self.lr <= 0 or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("lr must be positive and min_lr_ratio in [0, 1].")
        if self.precision not in ("auto", "bf16", "fp16", "fp32"):
            raise ValueError("precision must be auto, bf16, fp16 or fp32.")
        for name in ("eval_every", "save_every", "log_every", "keep_last", "eval_windows"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")

    @property
    def grad_accum_steps(self) -> int:
        return self.batch_windows // self.micro_batch_windows

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrainConfig:
        return cls(**data)
