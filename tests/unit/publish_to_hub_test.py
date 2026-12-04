import json

import pytest
import torch

from popeye.inference.publish_to_hub import HubPublisher, PublishCLI
from popeye.modeling.model import PopeyeForCausalLM
from popeye.modeling.model_config import ModelConfig
from dataclasses import asdict


def tiny_checkpoint(path):
    cfg = ModelConfig(vocab_size=64, context_size=16, embedding_dim=32, n_layers=2, n_heads=4,
                      n_kv_heads=2, multiple_of=16, pad_id=1, eos_id=0)
    model = PopeyeForCausalLM(cfg)
    torch.save({"model": model.state_dict(), "optimizer": {"big": torch.zeros(1000)},
                "model_config": asdict(cfg), "step": 7}, path)
    return cfg, model


def test_stage_writes_clean_loadable_folder(tmp_path):
    cfg, model = tiny_checkpoint(tmp_path / "c.pt")
    tok = tmp_path / "tokenizer.json"
    tok.write_text("{}")
    folder = HubPublisher(tmp_path / "c.pt", tok, "3.61", "37.0").stage(tmp_path / "out")
    assert sorted(p.name for p in folder.iterdir()) == ["README.md", "config.json", "model.pt", "tokenizer.json"]
    saved = torch.load(folder / "model.pt", weights_only=True)
    assert set(saved) == {"model", "model_config", "step"}  # no optimizer state
    assert saved["step"] == 7
    restored = PopeyeForCausalLM(ModelConfig(**saved["model_config"]))
    restored.load_state_dict(saved["model"])
    x = torch.randint(2, 64, (1, 8))
    assert torch.allclose(model.eval()(x).logits, restored.eval()(x).logits)
    assert json.loads((folder / "config.json").read_text())["vocab_size"] == 64
    assert "base model" in (folder / "README.md").read_text()


def test_rejects_a_file_with_no_weights(tmp_path):
    torch.save({"weights": 1}, tmp_path / "bad.pt")
    (tmp_path / "t.json").write_text("{}")
    with pytest.raises(ValueError):
        HubPublisher(tmp_path / "bad.pt", tmp_path / "t.json").stage(tmp_path / "o")


def test_upload_needs_a_token(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        HubPublisher(tmp_path / "x", tmp_path / "y").upload(tmp_path, "a/b")


def test_cli_is_private_by_default():
    args = PublishCLI().parse(["--checkpoint", "c.pt", "--repo-id", "a/b"])
    assert args.public is False and args.dry_run is False


def test_weights_only_checkpoint_uses_the_fallback_config(tmp_path):
    cfg, model = tiny_checkpoint(tmp_path / "full.pt")
    torch.save({"model": model.state_dict(), "step": 7}, tmp_path / "best.pt")  # like best.pt
    (tmp_path / "t.json").write_text("{}")
    with pytest.raises(ValueError):
        HubPublisher(tmp_path / "best.pt", tmp_path / "t.json").stage(tmp_path / "no")
    folder = HubPublisher(tmp_path / "best.pt", tmp_path / "t.json", fallback_config=asdict(cfg)).stage(tmp_path / "ok")
    saved = torch.load(folder / "model.pt", weights_only=True)
    restored = PopeyeForCausalLM(ModelConfig(**saved["model_config"]))
    restored.load_state_dict(saved["model"])
