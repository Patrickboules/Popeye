"""Tokenize the prepared corpus into fixed 1024-token training windows without cutting sentences.

Pipeline, per prepared shard:
    1. encode every document with the final tokenizer (normalization pipeline included)
    2. BoundarySplitter: a document longer than one window is split into pieces at the
       best natural boundary near the limit: paragraph break, then sentence end, then
       clause punctuation, then a word start; shorter documents stay whole
    3. WindowPacker: whole pieces (each followed by [EOS]) are packed best-fit into
       1024-token windows, never split across two windows; leftover space is [PAD]
    4. documents are assigned to train or val by a hash of their id (val ~0.5%)

Windows never mix languages, so loss can be tracked per source. [PAD] marks positions
the loss must ignore; there is no separate mask file.

Outputs, in ``data/tokens/<source>/``:
    train_<shard>.npy, val_<shard>.npy   uint16 arrays of shape [windows, 1024]
    stats_<shard>.json                    counts for that shard
and ``data/tokens/report.json`` for the whole corpus. Existing shard outputs are skipped.

Usage:
    uv run python Popeye/src/training_shards.py
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tqdm import tqdm


@dataclass(frozen=True)
class ShardConfig:
    window: int = 1024
    val_fraction: float = 0.005
    min_piece_fraction: float = 0.5  # a boundary is only accepted in the last half of the window
    encode_batch: int = 2_000


class BoundarySplitter:
    """Splits a token sequence into pieces of at most ``max_len`` tokens at natural boundaries."""

    SENTENCE_END = {".", "!", "?", "\u061F", "\u2026"}
    CLAUSE = {"\u060C", ",", "\u061B", ";", ":"}

    def __init__(self, tokenizer: Tokenizer, max_len: int, min_fraction: float) -> None:
        self.max_len = max_len
        self.min_len = int(max_len * min_fraction)
        vocab = tokenizer.get_vocab()
        size = tokenizer.get_vocab_size()
        # Boundary strength of a cut next to each token: 3 paragraph, 2 sentence, 1 clause, 0 none.
        # A newline is often merged into the NEXT word ("\nعلى"), so such tokens mark a cut BEFORE them;
        # a token ending in a newline, or a sentence / clause mark, marks a cut AFTER it.
        self.after = np.zeros(size, dtype=np.int8)
        self.before = np.zeros(size, dtype=np.int8)
        self.word_start = np.zeros(size, dtype=bool)
        for token, idx in vocab.items():
            if token.endswith("\n"):
                self.after[idx] = 3
            elif "\n" in token:
                self.before[idx] = 3
            elif token in self.SENTENCE_END:
                self.after[idx] = 2
            elif token in self.CLAUSE:
                self.after[idx] = 1
            if token.startswith("\u2581"):
                self.word_start[idx] = True

    def split(self, ids: list[int], counts: Counter) -> list[list[int]]:
        if len(ids) <= self.max_len:
            counts["whole"] += 1
            return [ids]
        arr = np.asarray(ids)
        # strength[c] = how good a cut is at position c, i.e. between token c-1 and token c
        strength = np.zeros(len(arr) + 1, dtype=np.int8)
        strength[1:] = self.after[arr]
        strength[:-1] = np.maximum(strength[:-1], self.before[arr])
        word = np.zeros(len(arr) + 1, dtype=bool)
        word[:-1] = self.word_start[arr]
        pieces, start = [], 0
        while len(arr) - start > self.max_len:
            lo, hi = start + self.min_len, start + self.max_len  # cut position lies in (lo, hi]
            cut, kind = None, None
            for level, name in ((3, "paragraph"), (2, "sentence"), (1, "clause")):
                hits = np.nonzero(strength[lo + 1 : hi + 1] == level)[0]
                if hits.size:
                    cut, kind = lo + 1 + hits[-1], name
                    break
            if cut is None:
                hits = np.nonzero(word[lo + 1 : hi + 1])[0]
                cut, kind = (lo + 1 + hits[-1], "word") if hits.size else (hi, "hard")
            counts[kind] += 1
            pieces.append(ids[start:cut])
            start = cut
        pieces.append(ids[start:])
        return pieces


class WindowPacker:
    """Best-fit-decreasing packing of pieces into fixed windows, padding what is left."""

    def __init__(self, window: int, eos_id: int, pad_id: int) -> None:
        self.window = window
        self.eos_id = eos_id
        self.pad_id = pad_id

    def pack(self, pieces: list[list[int]]) -> np.ndarray:
        items = sorted((p + [self.eos_id] for p in pieces), key=len, reverse=True)
        bins: list[list[int]] = []
        by_room: list[list[int]] = [[] for _ in range(self.window + 1)]  # room -> bin indices
        for item in items:
            size = len(item)
            room = next((r for r in range(size, self.window + 1) if by_room[r]), None)
            if room is None:
                bins.append(list(item))
                b = len(bins) - 1
            else:
                b = by_room[room].pop()
                bins[b].extend(item)
            by_room[self.window - len(bins[b])].append(b)
        out = np.full((len(bins), self.window), self.pad_id, dtype=np.uint16)
        for i, b in enumerate(bins):
            out[i, : len(b)] = b
        return out


class ShardTokenizer:
    """Turns one prepared shard into train/val window arrays."""

    def __init__(self, tokenizer: Tokenizer, config: ShardConfig) -> None:
        self.tokenizer = tokenizer
        self.config = config
        self.eos_id = tokenizer.token_to_id("[EOS]")
        self.pad_id = tokenizer.token_to_id("[PAD]")
        # each piece needs room for its [EOS]
        self.splitter = BoundarySplitter(tokenizer, config.window - 1, config.min_piece_fraction)
        self.packer = WindowPacker(config.window, self.eos_id, self.pad_id)

    def is_val(self, doc_id: str) -> bool:
        return int(hashlib.md5(doc_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < self.config.val_fraction

    def run(self, clean_path: Path, out_dir: Path) -> dict:
        table = pq.read_table(clean_path, columns=["id", "text"])
        ids, texts = table["id"].to_pylist(), table["text"].to_pylist()
        pieces = {"train": [], "val": []}
        counts: Counter = Counter()
        tokens = {"train": 0, "val": 0}
        step = self.config.encode_batch
        for i in range(0, len(texts), step):
            for doc_id, enc in zip(ids[i : i + step], self.tokenizer.encode_batch(texts[i : i + step])):
                split = "val" if self.is_val(doc_id) else "train"
                tokens[split] += len(enc.ids) + 1
                pieces[split] += self.splitter.split(enc.ids, counts)
        stats = {"shard": clean_path.name, "docs": len(texts), "boundaries": dict(counts)}
        for split, items in pieces.items():
            windows = self.packer.pack(items) if items else np.zeros((0, self.config.window), np.uint16)
            np.save(out_dir / f"{split}_{clean_path.stem}.npy", windows)
            stats[split] = {"pieces": len(items), "windows": int(windows.shape[0]), "tokens": tokens[split],
                            "pad": int((windows == self.pad_id).sum())}
        (out_dir / f"stats_{clean_path.stem}.json").write_text(json.dumps(stats, indent=2))
        return stats


class TrainingShardBuilder:
    """Builds training windows for every source and writes a report."""

    SOURCES = ["arz_egyptian", "arb_standard", "en_fineweb"]

    def __init__(self, config: ShardConfig | None = None, root: Path | None = None) -> None:
        self.config = config or ShardConfig()
        self.root = root or Path(__file__).resolve().parents[1]
        self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer" / "metaspace" / "tokenizer.json"))
        self.out_root = self.root / "data" / "tokens"
        self.shard_tokenizer = ShardTokenizer(self.tokenizer, self.config)

    def run(self) -> dict:
        for source in self.SOURCES:
            out_dir = self.out_root / source
            out_dir.mkdir(parents=True, exist_ok=True)
            shards = sorted((self.root / "data" / "clean" / source).glob("shard_*.parquet"))
            todo = [s for s in shards if not (out_dir / f"stats_{s.stem}.json").exists()]
            for shard in tqdm(todo, desc=source, unit="shard"):
                self.shard_tokenizer.run(shard, out_dir)
        report = self.report()
        (self.out_root / "report.json").write_text(json.dumps(report, indent=2))
        self.print_report(report)
        return report

    def report(self) -> dict:
        sources = {}
        for source in self.SOURCES:
            stats = [json.loads(p.read_text()) for p in sorted((self.out_root / source).glob("stats_*.json"))]
            row = {"docs": sum(s["docs"] for s in stats), "boundaries": dict(sum((Counter(s["boundaries"]) for s in stats), Counter()))}
            for split in ("train", "val"):
                windows = sum(s[split]["windows"] for s in stats)
                pad = sum(s[split]["pad"] for s in stats)
                row[split] = {"windows": windows, "tokens": sum(s[split]["tokens"] for s in stats),
                              "pad_pct": round(pad / max(1, windows * self.config.window) * 100, 2)}
            sources[source] = row
        return {"window": self.config.window, "sources": sources}

    @staticmethod
    def print_report(report: dict) -> None:
        header = f"{'source':<14}{'train windows':>14}{'train tokens':>15}{'pad %':>7}{'val windows':>12}{'val tokens':>13}  boundaries used for splits"
        print("\n" + header + "\n" + "-" * len(header))
        for name, r in report["sources"].items():
            b = {k: v for k, v in r["boundaries"].items() if k != "whole"}
            print(f"{name:<14}{r['train']['windows']:>14,}{r['train']['tokens']:>15,}{r['train']['pad_pct']:>7.2f}"
                  f"{r['val']['windows']:>12,}{r['val']['tokens']:>13,}  whole docs {r['boundaries'].get('whole', 0):,}, cuts {b}")


if __name__ == "__main__":
    TrainingShardBuilder().run()
