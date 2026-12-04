"""Pre-training loop for POPEYE: gradient accumulation, mixed precision, resume, eval."""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data.packed_dataset import PackedDataset
from ..modeling.model import PopeyeForCausalLM
from ..modeling.model_config import ModelConfig
from .checkpointing import Checkpointer
from .lr_schedule import CosineSchedule
from .train_config import TrainConfig
from .step_sampler import StepSampler


class Trainer:
    """Trains a ``PopeyeForCausalLM`` on the packed token windows.

    Call ``train()``. If ``out_dir`` already holds checkpoints, training resumes from the
    newest one and continues exactly as an uninterrupted run would have.
    """

    def __init__(self, model_config: ModelConfig, config: TrainConfig) -> None:
        self.model_config = model_config
        self.config = config
        torch.manual_seed(config.seed)

        self.device = self._pick_device(config.device)
        self.autocast_dtype, self.use_scaler = self._pick_precision(config.precision)

        data_dir = Path(config.data_dir)
        window = model_config.context_size
        self.train_data = PackedDataset(data_dir / "train.bin", window)
        eval_path = data_dir / "eval.bin"
        self.val_data: PackedDataset | None = (
            PackedDataset(eval_path, window) if eval_path.exists() else None
        )
        self.sampler = StepSampler(len(self.train_data), config.batch_windows, config.seed)

        self.model = PopeyeForCausalLM(model_config).to(self.device)
        self.optimizer = self._build_optimizer()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)
        self.schedule = CosineSchedule(
            config.lr, config.min_lr_ratio, config.warmup_steps, config.max_steps
        )
        self.checkpointer = Checkpointer(config.out_dir, config.keep_last)
        self.run_model = torch.compile(self.model) if config.compile else self.model

        self.step = 0
        self.best_val = math.inf
        self.skipped_steps = 0
        self.log_path = Path(config.out_dir) / "metrics.jsonl"

    # ---- setup -----------------------------------------------------------------------

    @staticmethod
    def _pick_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _pick_precision(self, precision: str) -> tuple[torch.dtype | None, bool]:
        """Returns (autocast dtype or None, whether to use a GradScaler)."""
        on_cuda = self.device.type == "cuda"
        if precision == "auto":
            if not on_cuda:
                return None, False
            # T4 (compute capability 7.5) has no bf16 tensor cores: PyTorch may still report
            # bf16 as "supported" there, but it is emulated and several times slower than fp16.
            native_bf16 = torch.cuda.get_device_capability(self.device)[0] >= 8
            precision = "bf16" if native_bf16 and torch.cuda.is_bf16_supported() else "fp16"
        if precision == "fp32":
            return None, False
        if not on_cuda:
            raise ValueError(f"{precision} needs a CUDA device; use precision='fp32' on CPU.")
        if precision == "bf16":
            return torch.bfloat16, False
        return torch.float16, True  # T4 and older GPUs: fp16 needs loss scaling

    def _build_optimizer(self) -> torch.optim.AdamW:
        decay, no_decay = [], []
        for p in self.model.parameters():
            if p.requires_grad:
                (decay if p.ndim >= 2 else no_decay).append(p)  # norms are not decayed
        groups = [
            {"params": decay, "weight_decay": self.config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            groups,
            lr=self.config.lr,
            betas=(self.config.beta1, self.config.beta2),
            fused=self.device.type == "cuda",
        )

    # ---- checkpoints -----------------------------------------------------------------

    def state(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "best_val": self.best_val,
            "model_config": asdict(self.model_config),
            "train_config": self.config.to_dict(),
        }

    def save(self) -> Path:
        return self.checkpointer.save(self.state(), self.step)

    def resume(self, path: str | Path | None = None) -> bool:
        """Load ``path`` (default: newest checkpoint in out_dir). Returns False if none."""
        path = path or self.checkpointer.latest()
        if path is None:
            return False
        state = self.checkpointer.load(path, map_location=self.device)
        if state["model_config"] != asdict(self.model_config):
            raise ValueError("Checkpoint was made with a different ModelConfig.")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if state["scaler"]:  # empty when the checkpoint came from a run without loss scaling (bf16/fp32)
            self.scaler.load_state_dict(state["scaler"])  # an enabled scaler raises on an empty state
        self.step = state["step"]
        self.best_val = state["best_val"]
        return True

    # ---- one optimizer step ----------------------------------------------------------

    @staticmethod
    def _collate(dataset: PackedDataset, indices) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack windows into (inputs, targets), each [len(indices), context_size]."""
        pairs = [dataset[int(i)] for i in indices]
        return torch.stack([x for x, _ in pairs]), torch.stack([y for _, y in pairs])

    def _loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Mean next-token cross-entropy. Packed windows hold no padding, so every
        position is a real target (including the first token after a window boundary)."""
        with self._autocast():
            logits = self.run_model(x).logits
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))

    def _autocast(self):
        if self.autocast_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)

    def train_step(self) -> dict:
        """One update over ``batch_windows`` windows, accumulated in micro-batches."""
        cfg = self.config
        self.model.train()
        x, y = self._collate(self.train_data, self.sampler.indices(self.step))
        x, y = x.to(self.device), y.to(self.device)

        lr = self.schedule(self.step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        # Every micro-batch has the same number of target tokens, so scaling each mean by
        # 1/accumulation-steps gives exactly the mean over the whole batch.
        accum = cfg.grad_accum_steps
        loss_sum = 0.0
        for mx, my in zip(x.split(cfg.micro_batch_windows), y.split(cfg.micro_batch_windows)):
            loss = self._loss(mx, my) / accum
            self.scaler.scale(loss).backward()
            loss_sum += loss.item()

        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        if self.use_scaler:
            self.scaler.step(self.optimizer)  # skips itself on inf/nan gradients
            self.scaler.update()
        elif torch.isfinite(grad_norm):
            self.optimizer.step()
        else:
            self.skipped_steps += 1
        self.optimizer.zero_grad(set_to_none=True)

        self.step += 1
        return {
            "loss": loss_sum,
            "lr": lr,
            "grad_norm": float(grad_norm),
            "tokens": y.numel(),
        }

    # ---- evaluation ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict | None:
        """Mean next-token loss over a fixed, evenly spaced subset of the validation split."""
        if self.val_data is None:
            return None
        n = len(self.val_data)
        count = min(self.config.eval_windows, n)
        indices = (torch.arange(count) * n // count).numpy()  # same windows every time
        self.model.eval()
        total_loss, total_tokens = 0.0, 0
        for start in range(0, count, self.config.micro_batch_windows):
            x, y = self._collate(self.val_data, indices[start : start + self.config.micro_batch_windows])
            x, y = x.to(self.device), y.to(self.device)
            total_loss += self._loss(x, y).item() * y.numel()
            total_tokens += y.numel()
        self.model.train()
        loss = total_loss / total_tokens
        return {"val_loss": loss, "val_ppl": math.exp(min(loss, 20.0)), "val_tokens": total_tokens}

    # ---- main loop -------------------------------------------------------------------

    def _log(self, record: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def train(self) -> dict:
        """Run until ``max_steps``. Returns the last metrics."""
        cfg = self.config
        resumed = self.resume()
        print(
            f"device={self.device} precision={self.autocast_dtype or 'fp32'} "
            f"params={self.model.num_parameters() / 1e6:.1f}M "
            f"train_windows={len(self.train_data):,} "
            f"{'resumed at step ' + str(self.step) if resumed else 'fresh run'}"
        )
        last: dict = {}
        window_start, window_tokens = time.time(), 0
        while self.step < cfg.max_steps:
            last = self.train_step()
            window_tokens += last["tokens"]

            if self.step % cfg.log_every == 0 or self.step == cfg.max_steps:
                elapsed = time.time() - window_start
                record = {
                    "step": self.step,
                    "epoch": round(self.sampler.epoch_of(self.step), 4),
                    "loss": round(last["loss"], 4),
                    "lr": last["lr"],
                    "grad_norm": round(last["grad_norm"], 3),
                    "tok_per_s": int(window_tokens / max(elapsed, 1e-9)),
                }
                print(record)
                self._log(record)
                window_start, window_tokens = time.time(), 0

            if self.step % cfg.eval_every == 0 or self.step == cfg.max_steps:
                result = self.evaluate()
                if result is not None:
                    record = {"step": self.step, **{k: round(v, 4) for k, v in result.items()}}
                    print(record)
                    self._log(record)
                    last.update(result)
                    if result["val_loss"] < self.best_val:
                        self.best_val = result["val_loss"]
                        self.checkpointer.save_best({"model": self.model.state_dict(), "step": self.step})

            if self.step % cfg.save_every == 0 or self.step == cfg.max_steps:
                self.save()
        return last
