"""Train POPEYE's byte-level BPE tokenizer on the prepared corpus.

The normalization pipeline (Type B) is attached to the tokenizer before training, so it is
saved inside ``tokenizer.json`` and runs on every encode: the training text
here, and a user's prompt at inference.

Training text is a sample of ``data/clean/`` mixed like the prepared corpus
(each source's share of its tokens, from ``data/clean/report.json``), with a
held-out sample per source for evaluation. The
evaluation reports characters per token and tokens per word for each source,
checks that decoding returns the normalised text, and re-estimates the corpus
token counts with the real tokenizer.

Two variants can be trained and compared (``TokenizerConfig.kind``):
    bytelevel   GPT-2 style: bytes as base units, "\u0120" marks a leading space
    metaspace   SentencePiece / LLaMA style: Unicode characters as base units,
                "\u2581" marks a leading space, punctuation is split off, unseen
                characters fall back to 256 byte tokens <0x00>..<0xFF>

Outputs, in ``tokenizer/<kind>/`` (``tokenizer/<kind>_<N>k/`` for a vocab other than 32,768):
    tokenizer.json          the tokenizer, normaliser included

Usage:
    uv run python Popeye/src/tokenizer_trainer.py [metaspace|bytelevel] [vocab_size]
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from ..data.dataset_downloader import DatasetDownloader
from ..data.normalization_pipeline import NormalizationPipeline


@dataclass(frozen=True)
class TokenizerConfig:
    kind: str = "metaspace"
    vocab_size: int = 32_768
    limit_alphabet: int = 1_000
    min_frequency: int = 2
    train_chars: int = 1_200_000_000
    eval_docs_per_source: int = 5_000
    seed: int = 0
    special_tokens: tuple[str, ...] = ("[EOS]", "[PAD]")


class CorpusSampler:
    """Splits each source's prepared shards into a training sample and a held-out sample."""

    def __init__(self, clean_root: Path, config: TokenizerConfig) -> None:
        self.clean_root = clean_root
        self.config = config
        prepared = json.loads((clean_root / "report.json").read_text())["sources"]
        tokens = {name: s["tokens_out"] for name, s in prepared.items()}
        total = sum(tokens.values())
        self.shares = {name: count / total for name, count in tokens.items()}

    def _shards(self, source: str) -> list[Path]:
        shards = sorted((self.clean_root / source).glob("shard_*.parquet"))
        if not shards:
            raise FileNotFoundError(f"no prepared shards for {source}; run corpus_cleaner.py first")
        return shards

    def held_out(self, source: str) -> list[str]:
        """Documents from the last shard, which training never reads."""
        texts = pq.read_table(self._shards(source)[-1], columns=["text"])["text"].to_pylist()
        return random.Random(self.config.seed).sample(texts, min(self.config.eval_docs_per_source, len(texts)))

    def training_texts(self) -> Iterator[list[str]]:
        """Yields batches of documents until each source reaches its share of ``train_chars``."""
        rng = random.Random(self.config.seed)
        for source, share in self.shares.items():
            budget = int(self.config.train_chars * share)
            shards = self._shards(source)[:-1]
            rng.shuffle(shards)
            used = 0
            for shard in shards:
                texts = pq.read_table(shard, columns=["text"])["text"].to_pylist()
                rng.shuffle(texts)
                batch: list[str] = []
                for text in texts:
                    batch.append(text)
                    used += len(text)
                    if len(batch) == 1_000:
                        yield batch
                        batch = []
                    if used >= budget:
                        break
                if batch:
                    yield batch
                if used >= budget:
                    break
            print(f"  {source}: {used / 1e6:,.0f}M chars for training", flush=True)


class TokenizerEvaluator:
    """Measures compression per source and checks that encode/decode round-trips."""

    def __init__(self, tokenizer: Tokenizer, normalizer: NormalizationPipeline) -> None:
        self.tokenizer = tokenizer
        self.normalizer = normalizer

    def evaluate(self, source: str, texts: list[str]) -> dict:
        encodings = self.tokenizer.encode_batch(texts)
        tokens = sum(len(e.ids) for e in encodings)
        normalized = [self.normalizer.normalize_text(t) for t in texts]
        chars = sum(map(len, normalized))
        words = sum(len(t.split()) for t in normalized)
        decoded = self.tokenizer.decode_batch([e.ids for e in encodings])
        round_trip = sum(d == n for d, n in zip(decoded, normalized))
        return {
            "source": source,
            "docs": len(texts),
            "chars_per_token": round(chars / tokens, 3),
            "tokens_per_word": round(tokens / words, 3),
            "round_trip_exact_pct": round(round_trip / len(texts) * 100, 2),
        }


class TokenizerTrainer:
    """Builds, trains, evaluates and saves the tokenizer."""

    def __init__(self, config: TokenizerConfig | None = None, root: Path | None = None) -> None:
        self.config = config or TokenizerConfig()
        self.root = root or Path(__file__).resolve().parents[3]
        if self.config.kind not in {"bytelevel", "metaspace"}:
            raise ValueError(f"kind must be 'bytelevel' or 'metaspace', got {self.config.kind!r}")
        suffix = "" if self.config.vocab_size == 32_768 else f"_{self.config.vocab_size // 1024}k"
        self.out_dir = self.root / "tokenizer" / f"{self.config.kind}{suffix}"
        self.normalizer = NormalizationPipeline()
        self.sampler = CorpusSampler(self.root / "data" / "clean", self.config)

    BYTE_TOKENS = [f"<0x{i:02X}>" for i in range(256)]

    def build(self) -> Tokenizer:
        if self.config.kind == "bytelevel":
            tokenizer = Tokenizer(models.BPE())
            tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Digits(individual_digits=True),
                    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
                ]
            )
            tokenizer.decoder = decoders.ByteLevel()
        else:
            tokenizer = Tokenizer(models.BPE(byte_fallback=True))
            tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
                [
                    pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="first"),
                    # punctuation (including Arabic ، ؟ ؛) becomes its own piece, so the vocab is not spent
                    # on "word." / "word،" variants and "notice" and "notice." share one token
                    pre_tokenizers.Punctuation(behavior="isolated"),
                    pre_tokenizers.Digits(individual_digits=True),
                ]
            )
            # ByteFallback first turns <0xNN> runs back into characters; no Fuse, so Metaspace still sees
            # separate tokens and turns each leading "\u2581" into a space.
            tokenizer.decoder = decoders.Sequence(
                [decoders.ByteFallback(), decoders.Metaspace(replacement="\u2581", prepend_scheme="first")]
            )
        tokenizer.normalizer = self.normalizer.build_normalizer()
        return tokenizer

    def train(self) -> Tokenizer:
        tokenizer = self.build()
        trainer = trainers.BpeTrainer(
                vocab_size=self.config.vocab_size - len(self.BYTE_TOKENS),
                min_frequency=self.config.min_frequency,
                special_tokens=list(self.config.special_tokens),
                limit_alphabet=self.config.limit_alphabet,
                show_progress=True,
            )
        print(f"training {self.config.kind} tokenizer, vocab {self.config.vocab_size:,}, on:", flush=True)
        tokenizer.train_from_iterator(self.sampler.training_texts(), trainer=trainer)
        if self.config.kind == "metaspace":
            tokenizer = self.add_byte_tokens(tokenizer)
        return tokenizer

    def add_byte_tokens(self, tokenizer: Tokenizer) -> Tokenizer:
        """Appends <0x00>..<0xFF> to the BPE vocab as regular tokens, so byte fallback can encode any character."""
        state = json.loads(tokenizer.to_str())
        vocab = state["model"]["vocab"]
        for token in self.BYTE_TOKENS:
            if token not in vocab:
                vocab[token] = len(vocab)
        state["model"]["byte_fallback"] = True
        return Tokenizer.from_str(json.dumps(state))

    def save(self, tokenizer: Tokenizer) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(self.out_dir / "tokenizer.json"))

    def report(self, tokenizer: Tokenizer) -> dict:
        evaluator = TokenizerEvaluator(tokenizer, self.normalizer)
        clean_report = json.loads((self.root / "data" / "clean" / "report.json").read_text())["sources"]
        estimated_ratio = {s.name: s.chars_per_token for s in DatasetDownloader.SOURCES}
        sources = []
        for name in self.sampler.shares:
            row = evaluator.evaluate(name, self.sampler.held_out(name))
            estimated_tokens = clean_report[name]["tokens_out"]
            row["corpus_tokens_estimated"] = estimated_tokens
            row["corpus_tokens_with_tokenizer"] = int(estimated_tokens * estimated_ratio[name] / row["chars_per_token"])
            row["token_budget"] = clean_report[name]["token_budget"]
            sources.append(row)
        reloaded = Tokenizer.from_file(str(self.out_dir / "tokenizer.json"))
        report = {
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.config.__dict__.items()},
            "kind": self.config.kind,
            "vocab_size": tokenizer.get_vocab_size(),
            "normalizer_saved_in_tokenizer_json": reloaded.normalizer is not None,
            "sources": sources,
        }
        return report

    @staticmethod
    def print_report(report: dict) -> None:
        print(f"\n{report['kind']} | vocab {report['vocab_size']:,} | normaliser inside tokenizer.json: {report['normalizer_saved_in_tokenizer_json']}")
        header = f"{'source':<14}{'chars/tok':>10}{'tok/word':>10}{'round-trip':>12}{'corpus tokens':>16}{'budget':>15}"
        print(header + "\n" + "-" * len(header))
        for r in report["sources"]:
            print(
                f"{r['source']:<14}{r['chars_per_token']:>10.3f}{r['tokens_per_word']:>10.3f}{r['round_trip_exact_pct']:>11.1f}%"
                f"{r['corpus_tokens_with_tokenizer']:>16,}{r['token_budget']:>15,}"
            )
        print(f"{'total':<14}{'':>10}{'':>10}{'':>12}{sum(r['corpus_tokens_with_tokenizer'] for r in report['sources']):>16,}", flush=True)

    def run(self) -> dict:
        tokenizer = self.train()
        self.save(tokenizer)
        report = self.report(tokenizer)
        self.print_report(report)
        return report


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "metaspace"
    vocab_size = int(sys.argv[2]) if len(sys.argv) > 2 else 32_768
    TokenizerTrainer(TokenizerConfig(kind=kind, vocab_size=vocab_size)).run()
