import numpy as np
import pytest

from popeye.training.checkpointing import Checkpointer
from popeye.training.lr_schedule import CosineSchedule
from popeye.training.step_sampler import StepSampler
from popeye.training.train import TrainCLI
from popeye.training.train_config import TrainConfig


def test_lr_schedule_warmup_peak_and_floor():
    s = CosineSchedule(lr=1.0, min_lr_ratio=0.1, warmup_steps=4, max_steps=14)
    assert s(0) == pytest.approx(0.25)
    assert s(3) == pytest.approx(1.0)
    assert s(4) == pytest.approx(1.0)  # cosine starts at the peak
    assert s(9) == pytest.approx(0.55)  # halfway
    assert s(14) == pytest.approx(0.1)
    assert s(100) == pytest.approx(0.1)
    values = [s(i) for i in range(4, 15)]
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_config_rejects_bad_batching_and_warmup():
    with pytest.raises(ValueError):
        TrainConfig(batch_windows=10, micro_batch_windows=4)
    with pytest.raises(ValueError):
        TrainConfig(warmup_steps=5000, max_steps=100)
    assert TrainConfig(batch_windows=512, micro_batch_windows=8).grad_accum_steps == 64


def test_config_dict_roundtrip():
    cfg = TrainConfig(lr=1e-3, device="cpu")
    assert TrainConfig.from_dict(cfg.to_dict()) == cfg


def test_cli_parses_flags():
    cfg = TrainCLI().parse(["--lr", "1e-3", "--compile", "--max-steps", "50", "--warmup-steps", "5"])
    assert cfg.lr == 1e-3 and cfg.compile and cfg.max_steps == 50


def test_sampler_covers_every_window_once_per_epoch_and_is_deterministic():
    s = StepSampler(num_windows=20, batch_windows=5, seed=7)
    epoch = np.concatenate([s.indices(i) for i in range(4)])
    assert sorted(epoch.tolist()) == list(range(20))
    next_epoch = np.concatenate([s.indices(i) for i in range(4, 8)])
    assert sorted(next_epoch.tolist()) == list(range(20))
    assert epoch.tolist() != next_epoch.tolist()  # reshuffled
    assert StepSampler(20, 5, 7).indices(6).tolist() == s.indices(6).tolist()
    assert StepSampler(20, 5, 8).indices(0).tolist() != s.indices(0).tolist()


def test_sampler_batch_straddling_epoch_boundary():
    idx = StepSampler(num_windows=7, batch_windows=5, seed=1).indices(1)  # positions 5..9
    assert len(idx) == 5 and all(0 <= i < 7 for i in idx)


def test_checkpointer_keeps_last_and_finds_latest(tmp_path):
    c = Checkpointer(tmp_path, keep_last=2)
    for step in (10, 20, 30):
        c.save({"step": step}, step)
    assert c.steps() == [20, 30]
    assert c.latest().name == "ckpt_0000030.pt"
    assert c.load(c.latest())["step"] == 30
    (tmp_path / "ckpt_0000040.tmp").write_bytes(b"partial")  # a crashed write is ignored
    assert c.latest().name == "ckpt_0000030.pt"


def test_checkpointer_empty_dir(tmp_path):
    assert Checkpointer(tmp_path, 2).latest() is None
