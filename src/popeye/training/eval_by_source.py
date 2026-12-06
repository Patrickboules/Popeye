"""Held-out loss per data source (Egyptian Arabic, Standard Arabic, English).

``eval.bin`` mixes the three sources, so it gives one number. This module recomputes the
loss separately for each source on the same held-out documents: a document is held out when
its encoded-content hash falls in the eval bucket, exactly as in ``data/pack_corpus.py``.

Perplexity per token is not comparable across languages (the tokenizer splits them
differently), so bits per character is reported as well.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class HeldOutDocuments:
    """Yield the held-out documents of one source until a token budget is reached."""

    def __init__(self, tokenizer, eval_percent: int = 2, batch_size: int = 128) -> None:
        self.tokenizer = tokenizer
        self.eval_percent = eval_percent
        self.batch_size = batch_size

    def is_held_out(self, ids: list[int]) -> bool:
        fingerprint = hashlib.blake2b(np.asarray(ids, dtype="<u2").tobytes(), digest_size=16).digest()
        return int.from_bytes(fingerprint, "big") % 100 < self.eval_percent

    def select(self, texts: Iterable[str], token_budget: int) -> Iterator[tuple[str, list[int]]]:
        """Yield ``(text, token_ids)`` for held-out documents, stopping after ``token_budget`` tokens."""
        batch: list[str] = []
        used = 0
        for text in texts:
            if isinstance(text, str) and text.strip():
                batch.append(text)
            if len(batch) < self.batch_size:
                continue
            for pair in self._held_out(batch):
                yield pair
                used += len(pair[1])
            batch = []
            if used >= token_budget:
                return
        for pair in self._held_out(batch):
            yield pair

    def _held_out(self, texts: list[str]) -> Iterator[tuple[str, list[int]]]:
        if not texts:
            return
        for text, ids in zip(texts, self.tokenizer.encode_batch(texts), strict=True):
            if ids and self.is_held_out(ids):
                yield text, ids


class SourceEvaluator:
    """Mean next-token loss of ``model`` over packed documents (one EOS after each)."""

    def __init__(self, model, eos_id: int, window: int, device, autocast_dtype=None, micro_batch: int = 16) -> None:
        self.model = model
        self.eos_id = eos_id
        self.window = window
        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype
        self.micro_batch = micro_batch

    def _autocast(self):
        if self.autocast_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)

    def evaluate(self, documents: Iterable[tuple[str, list[int]]]) -> dict:
        stream: list[int] = []
        characters = 0
        for text, ids in documents:
            stream += ids + [self.eos_id]
            characters += len(text)
        count = (len(stream) - 1) // self.window
        if count < 1:
            raise ValueError("not enough held-out tokens for a single window")
        tokens = np.asarray(stream[: count * self.window + 1], dtype=np.int64)
        self.model.eval()
        total, seen = 0.0, 0
        with torch.no_grad():
            for first in range(0, count, self.micro_batch):
                rows = range(first, min(first + self.micro_batch, count))
                x = torch.stack([torch.from_numpy(tokens[r * self.window : (r + 1) * self.window]) for r in rows])
                y = torch.stack([torch.from_numpy(tokens[r * self.window + 1 : (r + 1) * self.window + 1]) for r in rows])
                x, y = x.to(self.device), y.to(self.device)
                with self._autocast():
                    logits = self.model(x).logits
                total += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
                seen += y.numel()
        loss = total / seen
        # Characters of the documents covered by the scored tokens (scaled to the scored share).
        chars_per_token = characters / max(len(stream), 1)
        return {
            "tokens": seen,
            "val_loss": loss,
            "val_ppl": math.exp(min(loss, 20.0)),
            "bits_per_char": loss / math.log(2) / chars_per_token,
            "chars_per_token": chars_per_token,
        }


class EvalBySourceCLI:
    """``python -m popeye.training.eval_by_source --checkpoint ckpt.pt``"""

    def parse(self, argv: list[str] | None = None) -> argparse.Namespace:
        p = argparse.ArgumentParser(description="Held-out loss per data source.")
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--tokens-per-source", type=int, default=1_000_000)
        p.add_argument("--eval-percent", type=int, default=2)
        p.add_argument("--micro-batch-windows", type=int, default=16)
        p.add_argument("--out", type=Path, default=None, help="Write the results as JSON.")
        return p.parse_args(argv)

    def run(self, argv: list[str] | None = None) -> dict:
        from datasets import load_dataset

        from ..data.pack_corpus import CONFIGS, DATASET_ID, DATASET_REVISION
        from ..modeling.model import PopeyeForCausalLM
        from ..modeling.model_config import ModelConfig
        from ..tokenization.bilingual_tokenizer import BilingualTokenizer

        args = self.parse(argv)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = None
        if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
            dtype = torch.bfloat16
        tokenizer = BilingualTokenizer()
        model = PopeyeForCausalLM(ModelConfig.from_tokenizer(tokenizer))
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        model.to(device)
        evaluator = SourceEvaluator(model, tokenizer.eos_id, model.config.context_size, device, dtype, args.micro_batch_windows)
        selector = HeldOutDocuments(tokenizer, args.eval_percent)
        results = {"checkpoint": str(args.checkpoint), "step": state.get("step"), "sources": {}}
        for config in CONFIGS:
            stream = load_dataset(
                DATASET_ID, config, revision=DATASET_REVISION, split="train", streaming=True,
                token=os.getenv("HF_TOKEN"), columns=["text"],
            ).shuffle(seed=1234, buffer_size=10_000)
            docs = list(selector.select((row["text"] for row in stream), args.tokens_per_source))
            result = evaluator.evaluate(docs)
            result["documents"] = len(docs)
            results["sources"][config] = result
            print(config, json.dumps(result, ensure_ascii=False), flush=True)
        if args.out:
            args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return results


if __name__ == "__main__":
    EvalBySourceCLI().run()
