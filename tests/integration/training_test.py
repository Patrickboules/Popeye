"""Pre-training loop on a tiny model and a tiny packed corpus (CPU)."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from popeye.modeling.model_config import ModelConfig
from popeye.training.checkpointing import Checkpointer
from popeye.training.train_config import TrainConfig
from popeye.training.trainer import Trainer

PAD, EOS, VOCAB, WINDOW = 1, 0, 64, 16


def tiny_model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=VOCAB, context_size=WINDOW, embedding_dim=32, n_layers=2,
        n_heads=4, n_kv_heads=2, multiple_of=16, pad_id=PAD, eos_id=EOS,
    )


def write_split(path, windows: int, seed: int) -> None:
    """Packed stream of 'count upward' documents, each followed by EOS (never PAD)."""
    rng = np.random.default_rng(seed)
    tokens: list[int] = []
    while len(tokens) < windows * WINDOW + 1:
        start = int(rng.integers(2, VOCAB - 12))
        tokens += list(range(start, start + int(rng.integers(4, 12)))) + [EOS]
    np.asarray(tokens[: windows * WINDOW + 1], dtype="<u2").tofile(path)


def make_data(root, with_eval=True):
    root.mkdir(parents=True, exist_ok=True)
    write_split(root / "train.bin", 64, seed=0)
    if with_eval:
        write_split(root / "eval.bin", 8, seed=1)
    return root


def make_config(tmp_path, data_dir=None, **kw) -> TrainConfig:
    base = dict(
        data_dir=str(data_dir or tmp_path / "data"), out_dir=str(tmp_path / "run"),
        batch_windows=8, micro_batch_windows=4, max_steps=6, warmup_steps=2, lr=3e-3,
        eval_every=3, eval_windows=8, save_every=3, keep_last=2, log_every=1,
        device="cpu", precision="fp32",
    )
    base.update(kw)
    return TrainConfig(**base)


@pytest.fixture
def data(tmp_path):
    return make_data(tmp_path / "data")


def test_loss_starts_near_log_vocab_and_decreases(tmp_path, data):
    cfg = make_config(tmp_path, max_steps=60, warmup_steps=5, eval_every=60, save_every=60)
    trainer = Trainer(tiny_model_config(), cfg)
    first = trainer.train_step()["loss"]
    assert first == pytest.approx(np.log(VOCAB), abs=0.7)
    last = first
    while trainer.step < cfg.max_steps:
        last = trainer.train_step()["loss"]
    assert last < first - 1.0


def test_loss_uses_every_position_of_the_window(tmp_path, data):
    trainer = Trainer(tiny_model_config(), make_config(tmp_path))
    x, y = trainer._collate(trainer.train_data, np.arange(4))
    assert x.shape == y.shape == (4, WINDOW)
    expected = F.cross_entropy(trainer.model(x).logits.reshape(-1, VOCAB), y.reshape(-1))
    assert trainer._loss(x, y).item() == pytest.approx(expected.item(), rel=1e-6)


def test_gradient_accumulation_matches_single_big_batch(tmp_path, data):
    def one_step(micro):
        cfg = make_config(tmp_path, micro_batch_windows=micro, out_dir=str(tmp_path / f"run{micro}"))
        torch.manual_seed(0)
        t = Trainer(tiny_model_config(), cfg)
        loss = t.train_step()["loss"]
        return loss, {k: v.clone() for k, v in t.model.state_dict().items()}

    loss_a, params_a = one_step(2)  # 4 accumulation steps
    loss_b, params_b = one_step(8)  # 1 big micro-batch
    assert loss_a == pytest.approx(loss_b, rel=1e-5)
    for name in params_a:
        torch.testing.assert_close(params_a[name], params_b[name], rtol=1e-4, atol=1e-6)


def test_weight_decay_skips_norms_and_biases(tmp_path, data):
    decayed, plain = Trainer(tiny_model_config(), make_config(tmp_path)).optimizer.param_groups
    assert decayed["weight_decay"] > 0 and plain["weight_decay"] == 0
    assert all(p.ndim >= 2 for p in decayed["params"])
    assert all(p.ndim < 2 for p in plain["params"])


def test_non_finite_gradients_skip_the_update(tmp_path, data, monkeypatch):
    trainer = Trainer(tiny_model_config(), make_config(tmp_path))
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **k: torch.tensor(float("inf")))
    trainer.train_step()
    assert trainer.skipped_steps == 1 and trainer.step == 1
    for k, v in trainer.model.state_dict().items():
        assert torch.equal(v, before[k])


def test_grad_norm_is_reported_before_clipping(tmp_path, data):
    stats = Trainer(tiny_model_config(), make_config(tmp_path, grad_clip=1e-6)).train_step()
    assert stats["grad_norm"] > 1e-3


def test_resume_matches_uninterrupted_run(tmp_path, data):
    torch.manual_seed(0)
    full = Trainer(tiny_model_config(), make_config(tmp_path, out_dir=str(tmp_path / "full")))
    full.train()

    torch.manual_seed(0)
    Trainer(tiny_model_config(), make_config(tmp_path, out_dir=str(tmp_path / "part"), max_steps=3)).train()
    torch.manual_seed(123)  # different init: must be overwritten by the checkpoint
    resumed = Trainer(tiny_model_config(), make_config(tmp_path, out_dir=str(tmp_path / "part")))
    resumed.train()

    assert resumed.step == full.step == 6
    for (name, a), (_, b) in zip(full.model.state_dict().items(), resumed.model.state_dict().items()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6, msg=name)


def test_resume_rejects_different_model_config(tmp_path, data):
    Trainer(tiny_model_config(), make_config(tmp_path, max_steps=3)).train()
    other = ModelConfig(**{**asdict(tiny_model_config()), "n_layers": 3})
    with pytest.raises(ValueError):
        Trainer(other, make_config(tmp_path)).resume()


def test_train_writes_metrics_eval_best_and_checkpoints(tmp_path, data):
    trainer = Trainer(tiny_model_config(), make_config(tmp_path))
    trainer.train()
    lines = [json.loads(l) for l in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    assert any("val_loss" in l for l in lines) and any("tok_per_s" in l for l in lines)
    assert (tmp_path / "run" / "best.pt").exists()
    assert Checkpointer(tmp_path / "run", 2).steps() == [3, 6]
    assert trainer.best_val < np.log(VOCAB) + 0.7


def test_evaluate_is_deterministic_and_optional(tmp_path, data):
    trainer = Trainer(tiny_model_config(), make_config(tmp_path))
    assert trainer.evaluate() == trainer.evaluate()
    no_eval = make_data(tmp_path / "noeval", with_eval=False)
    assert Trainer(tiny_model_config(), make_config(tmp_path, data_dir=no_eval)).evaluate() is None


def test_missing_training_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        Trainer(tiny_model_config(), make_config(tmp_path, data_dir=tmp_path / "nothing"))


def test_fp16_without_cuda_is_rejected(tmp_path, data):
    with pytest.raises(ValueError):
        Trainer(tiny_model_config(), make_config(tmp_path, precision="fp16"))


@pytest.mark.parametrize(("capability", "expected", "scaler"), [((7, 5), torch.float16, True), ((8, 0), torch.bfloat16, False)])
def test_auto_precision_uses_fp16_on_t4_and_bf16_on_ampere(tmp_path, data, monkeypatch, capability, expected, scaler):
    trainer = Trainer(tiny_model_config(), make_config(tmp_path))
    trainer.device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)  # T4 claims this too
    assert trainer._pick_precision("auto") == (expected, scaler)


def test_resume_from_checkpoint_saved_without_a_grad_scaler(tmp_path, data):
    """A bf16 session (A100/L4) saves an empty scaler state; resuming it on an fp16 session (T4) must work."""
    Trainer(tiny_model_config(), make_config(tmp_path, max_steps=3)).train()

    class StrictScaler:  # behaves like an enabled GradScaler: raises when given an empty state
        loaded = None

        def state_dict(self):
            return {"scale": 1.0}

        def load_state_dict(self, state):
            if not state:
                raise RuntimeError("The source state dict is empty")
            StrictScaler.loaded = state

    path = Checkpointer(tmp_path / "run", 2).latest()
    state = torch.load(path, weights_only=True)
    state["scaler"] = {}  # what a disabled scaler saves
    torch.save(state, path)

    trainer = Trainer(tiny_model_config(), make_config(tmp_path))
    trainer.scaler = StrictScaler()
    assert trainer.resume() is True and trainer.step == 3
    assert StrictScaler.loaded is None  # empty state is skipped, not loaded
