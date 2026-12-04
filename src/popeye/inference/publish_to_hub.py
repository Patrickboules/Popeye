"""Package a trained POPEYE checkpoint and upload it to a Hugging Face model repo.

The upload folder holds only what is needed to use the model: the weights (no optimizer
state), the model configuration, the tokenizer and a model card. The repo is PRIVATE unless
``--public`` is passed.

    python -m popeye.inference.publish_to_hub --checkpoint best.pt --repo-id user/popeye-125m
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch

MODEL_CARD = """---
language:
- en
- ar
library_name: pytorch
tags:
- popeye
- causal-lm
- base-model
---

# POPEYE 125M (base model, English + Arabic)

POPEYE is a {params}M-parameter GPT-style language model (RoPE, grouped-query attention,
RMSNorm, SwiGLU) trained from scratch on English, Standard Arabic and Egyptian Arabic text.

- Training: {step} steps, about 2B tokens (one pass), context 1,024, vocabulary 32,768.
- Data: `PatrickBLB/2B_Arabic_english` (revision `d5b7ac761714001d57df217b8a2266a969e1285a`).
- Validation loss {val_loss} (perplexity {val_ppl}) on a small held-out set.

## Limitations

This is a **base model**: it continues text and does not follow instructions or answer
questions. It repeats itself and states false facts. Do not use it for medical, nutrition or
safety advice without fine-tuning, retrieval over vetted sources and human review.

## Files

- `model.pt`: `{{"model": state_dict, "model_config": dict, "step": int}}`
- `config.json`: the model configuration
- `tokenizer.json`: the BPE tokenizer (special tokens `[EOS]` and `[PAD]`)

## Load

```python
import torch
from popeye.modeling.model import PopeyeForCausalLM
from popeye.modeling.model_config import ModelConfig
state = torch.load("model.pt", map_location="cpu", weights_only=True)
model = PopeyeForCausalLM(ModelConfig(**state["model_config"]))
model.load_state_dict(state["model"])
```

Code: https://github.com/Patrickboules/Popeye
"""


class HubPublisher:
    """Stage a clean folder from a checkpoint, then upload it."""

    def __init__(
        self,
        checkpoint: Path,
        tokenizer_json: Path,
        val_loss: str = "n/a",
        val_ppl: str = "n/a",
        fallback_config: dict | None = None,
    ) -> None:
        # best.pt holds only {"model", "step"}; the config then comes from ``fallback_config``.
        self.fallback_config = fallback_config
        self.checkpoint = Path(checkpoint)
        self.tokenizer_json = Path(tokenizer_json)
        self.val_loss = val_loss
        self.val_ppl = val_ppl

    def stage(self, folder: Path) -> Path:
        """Write model.pt, config.json, tokenizer.json and README.md into ``folder``."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        config = state.get("model_config") or self.fallback_config
        if "model" not in state or config is None:
            raise ValueError(f"{self.checkpoint} has no 'model' weights or model configuration")
        weights = {"model": state["model"], "model_config": config, "step": int(state.get("step", 0))}
        torch.save(weights, folder / "model.pt")
        (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        shutil.copyfile(self.tokenizer_json, folder / "tokenizer.json")
        params = sum(t.numel() for t in state["model"].values()) / 1e6
        (folder / "README.md").write_text(
            MODEL_CARD.format(params=f"{params:.1f}", step=weights["step"], val_loss=self.val_loss, val_ppl=self.val_ppl),
            encoding="utf-8",
        )
        return folder

    def upload(self, folder: Path, repo_id: str, private: bool = True) -> str:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN")
        if not token:
            raise RuntimeError("Set the HF_TOKEN environment variable (a token with write access).")
        api = HfApi(token=token)
        api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model")
        return f"https://huggingface.co/{repo_id}"


class PublishCLI:
    def parse(self, argv: list[str] | None = None) -> argparse.Namespace:
        p = argparse.ArgumentParser(description="Upload a POPEYE checkpoint to Hugging Face.")
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--repo-id", required=True, help="owner/name on Hugging Face")
        p.add_argument("--tokenizer", type=Path, default=Path(__file__).resolve().parents[3] / "tokenizer" / "metaspace" / "tokenizer.json")
        p.add_argument("--stage-dir", type=Path, default=Path("hub_upload"))
        p.add_argument("--val-loss", default="3.61")
        p.add_argument("--val-ppl", default="37.0")
        p.add_argument("--public", action="store_true", help="Create a public repo (default: private).")
        p.add_argument("--dry-run", action="store_true", help="Only stage the folder, do not upload.")
        return p.parse_args(argv)

    def run(self, argv: list[str] | None = None) -> str:
        args = self.parse(argv)
        from dataclasses import asdict

        from ..modeling.model_config import ModelConfig
        from ..tokenization.bilingual_tokenizer import BilingualTokenizer

        config = asdict(ModelConfig.from_tokenizer(BilingualTokenizer(args.tokenizer)))
        publisher = HubPublisher(args.checkpoint, args.tokenizer, args.val_loss, args.val_ppl, config)
        folder = publisher.stage(args.stage_dir)
        print("staged", folder, [f.name for f in sorted(folder.iterdir())])
        if args.dry_run:
            return str(folder)
        url = publisher.upload(folder, args.repo_id, private=not args.public)
        print("uploaded", url, "(public)" if args.public else "(private)")
        return url


if __name__ == "__main__":
    PublishCLI().run()
