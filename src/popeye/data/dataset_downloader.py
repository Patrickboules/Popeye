"""Download raw POPEYE pretraining text up to a per-source token budget.

Source parquet files are streamed from the Hugging Face Hub, parsed row group
by row group as bytes arrive, and written to zstd parquet shards under ``data/raw/<source>/``. Tokens are
not counted with a tokenizer (POPEYE's own does not exist yet); they are
estimated per document as ``ceil(chars / chars_per_token)``, using a fixed
ratio per language. Characters, bytes and words are stored alongside, so the
estimate can be redone once the real tokenizer is trained.

Only the bytes up to the last needed row group are downloaded. Progress is
checkpointed after every shard as a (file, row group) position, so an
interrupted run resumes exactly where it stopped. A per-source
``stats.json`` and a global ``report.json`` summarise what was collected.

Usage:
    uv run python Popeye/src/dataset_downloader.py
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, get_session, hf_hub_url
from huggingface_hub.utils import build_hf_headers
from tqdm import tqdm

logger = logging.getLogger("popeye.downloader")


@dataclass(frozen=True)
class SourceConfig:
    """One pretraining source, its token budget and its chars-per-token ratio.

    ``chars_per_token`` is POPEYE's own ratio: measured by encoding the whole
    prepared corpus with the trained BPE + Metaspace tokenizer
    (counts recorded in CLAUDE.md). Raw text loses a few
    percent in Type A preparation, which the 5% margin covers.
    """

    name: str
    repo: str
    data_dir: str
    token_budget: int
    chars_per_token: float
    margin: float = 0.05

    @property
    def target_tokens(self) -> int:
        return int(self.token_budget * (1 + self.margin))


class TokenEstimator:
    """Estimates per-document token counts from character length."""

    def __init__(self, chars_per_token: float) -> None:
        self.chars_per_token = chars_per_token

    def estimate(self, texts: pa.ChunkedArray | pa.Array) -> pa.Array:
        chars = pc.cast(pc.utf8_length(texts), pa.float64())
        return pc.cast(pc.ceil(pc.divide(chars, self.chars_per_token)), pa.int64())


class ParquetStreamReader:
    """Yields parquet row groups of a Hub dataset in order, downloading only what is read.

    Each source file is streamed with one HTTP range request into a sparse
    local file that already holds the parquet footer. A row group is parsed
    as soon as its bytes have arrived, and when the caller stops iterating
    the connection is closed, so nothing past the last needed row group is
    downloaded. The sparse file is deleted afterwards.
    """

    COLUMNS = ["id", "url", "text"]
    CHUNK = 4 * 2**20

    def __init__(self, repo: str, data_dir: str, scratch_dir: Path, max_retries: int = 8) -> None:
        self.repo = repo
        self.scratch_dir = scratch_dir
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.session = get_session()
        tree = HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo=data_dir, recursive=True)
        self.files = sorted(((f.path, f.size) for f in tree if f.path.endswith(".parquet")))
        if not self.files:
            raise FileNotFoundError(f"no parquet files under {repo}/{data_dir}")

    def _get(self, url: str, first: int, last: int | None = None):
        rng = f"bytes={first}-" if last is None else f"bytes={first}-{last}"
        return self.session.stream("GET", url, headers=build_hf_headers() | {"Range": rng}, follow_redirects=True)

    def _fetch(self, url: str, first: int, last: int) -> bytes:
        with self._get(url, first, last) as r:
            r.raise_for_status()
            return r.read()

    def _prepare(self, url: str, size: int, local: Path) -> pq.FileMetaData:
        """Creates a sparse file of the full size holding only the footer."""
        tail = self._fetch(url, size - 8, size - 1)
        footer_len = int.from_bytes(tail[:4], "little") + 8
        footer = self._fetch(url, size - footer_len, size - 1)
        with open(local, "wb") as f:
            f.truncate(size)
            f.seek(size - footer_len)
            f.write(footer)
        return pq.read_metadata(local)

    @staticmethod
    def _extent(meta: pq.FileMetaData, rg: int) -> tuple[int, int]:
        group = meta.row_group(rg)
        starts, ends = [], []
        for c in range(group.num_columns):
            col = group.column(c)
            first = col.dictionary_page_offset if col.has_dictionary_page and col.dictionary_page_offset else col.data_page_offset
            starts.append(first)
            ends.append(first + col.total_compressed_size)
        return min(starts), max(ends)

    def _stream_into(self, url: str, local: Path, offset: int) -> Iterator[int]:
        """Streams bytes from ``offset`` into the sparse file, yielding the new high-water mark."""
        for attempt in range(1, self.max_retries + 1):
            try:
                with self._get(url, offset) as r, open(local, "r+b") as f:
                    r.raise_for_status()
                    f.seek(offset)
                    for chunk in r.iter_bytes(self.CHUNK):
                        f.write(chunk)
                        offset += len(chunk)
                        f.flush()
                        yield offset
                return
            except Exception:
                if attempt == self.max_retries:
                    raise
                logger.warning("stream interrupted at byte %d, retrying (attempt %d)", offset, attempt)
                time.sleep(min(60, 2**attempt))

    def iter_from(self, file_idx: int = 0, row_group: int = 0) -> Iterator[tuple[int, int, pa.Table]]:
        """Yields (file_idx, row_group, table) in order, starting at the given position."""
        for fi in range(file_idx, len(self.files)):
            name, size = self.files[fi]
            url = hf_hub_url(self.repo, name, repo_type="dataset")
            local = self.scratch_dir / Path(name).name
            try:
                meta = self._prepare(url, size, local)
                rg = row_group if fi == file_idx else 0
                if rg >= meta.num_row_groups:
                    continue
                logger.info("streaming %s from row group %d/%d", name, rg, meta.num_row_groups)
                parquet = pq.ParquetFile(local, metadata=meta)
                _, rg_end = self._extent(meta, rg)
                for received in self._stream_into(url, local, self._extent(meta, rg)[0]):
                    while rg < meta.num_row_groups and received >= rg_end:
                        yield fi, rg, parquet.read_row_group(rg, columns=self.COLUMNS)
                        rg += 1
                        if rg < meta.num_row_groups:
                            _, rg_end = self._extent(meta, rg)
                    if rg >= meta.num_row_groups:
                        break
            finally:
                local.unlink(missing_ok=True)


class ShardWriter:
    """Buffers row-group tables and writes them to numbered parquet shards."""

    def __init__(self, out_dir: Path, start_index: int = 0, docs_per_shard: int = 50_000) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.index = start_index
        self.docs_per_shard = docs_per_shard
        self._tables: list[pa.Table] = []
        self._rows = 0

    @property
    def is_full(self) -> bool:
        return self._rows >= self.docs_per_shard

    def add(self, table: pa.Table) -> None:
        self._tables.append(table)
        self._rows += table.num_rows

    def flush(self) -> None:
        if not self._rows:
            return
        table = pa.concat_tables(self._tables).combine_chunks()
        path = self.out_dir / f"shard_{self.index:05d}.parquet"
        tmp = path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
        self.index += 1
        self._tables, self._rows = [], 0


class DownloadState:
    """Checkpoint of a source's progress, saved atomically next to its shards."""

    FIELDS = {
        "tokens": 0,
        "docs": 0,
        "next_shard": 0,
        "file_idx": 0,
        "row_group": 0,
        "done": False,
        "exhausted": False,
        "chars_per_token": None,
    }

    def __init__(self, path: Path) -> None:
        self.path = path
        data = json.loads(path.read_text()) if path.exists() else {}
        for key, default in self.FIELDS.items():
            setattr(self, key, data.get(key, default))

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: getattr(self, k) for k in self.FIELDS}))
        os.replace(tmp, self.path)


class SourceStats:
    """Computes summary statistics for a source from its written shards."""

    COLUMNS = ["n_tokens", "n_chars", "n_bytes", "n_words"]

    def __init__(self, source: SourceConfig, out_dir: Path) -> None:
        self.source = source
        self.out_dir = out_dir

    def compute(self, state: DownloadState, elapsed_s: float) -> dict:
        shards = sorted(self.out_dir.glob("shard_*.parquet"))
        table = pa.concat_tables(pq.read_table(s, columns=self.COLUMNS) for s in shards)
        totals = {c: int(pc.sum(table[c]).as_py()) for c in self.COLUMNS}
        doc_tokens = sorted(table["n_tokens"].to_pylist())
        q = statistics.quantiles(doc_tokens, n=100)
        return {
            "source": asdict(self.source),
            "target_tokens": self.source.target_tokens,
            "token_count_method": f"ceil(chars / {self.source.chars_per_token})",
            "reached_target": totals["n_tokens"] >= self.source.target_tokens,
            "source_exhausted": state.exhausted,
            "docs": table.num_rows,
            "tokens_est": totals["n_tokens"],
            "chars": totals["n_chars"],
            "bytes": totals["n_bytes"],
            "words": totals["n_words"],
            "bytes_per_char": totals["n_bytes"] / totals["n_chars"],
            "chars_per_word": totals["n_chars"] / totals["n_words"],
            "tokens_per_doc": {
                "mean": totals["n_tokens"] / table.num_rows,
                "min": doc_tokens[0],
                "p5": q[4],
                "median": q[49],
                "p95": q[94],
                "max": doc_tokens[-1],
            },
            "shards": len(shards),
            "disk_bytes": sum(s.stat().st_size for s in shards),
            "elapsed_s_this_run": round(elapsed_s, 1),
        }


class SourceDownloader:
    """Reads one source until its token target is reached, checkpointing after every shard."""

    def __init__(self, source: SourceConfig, out_root: Path, docs_per_shard: int = 50_000) -> None:
        self.source = source
        self.out_dir = out_root / source.name
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.docs_per_shard = docs_per_shard
        self.estimator = TokenEstimator(source.chars_per_token)
        self.state = DownloadState(self.out_dir / "state.json")

    def run(self) -> dict:
        start = time.time()
        self._recount_if_ratio_changed()
        if self.state.done and not self.state.exhausted and self.state.tokens < self.source.target_tokens:
            logger.info("%s target raised to %s tokens, resuming", self.source.name, f"{self.source.target_tokens:,}")
            self.state.done = False
        if self.state.done:
            logger.info("%s already complete, skipping download", self.source.name)
        else:
            self._download()
        stats = SourceStats(self.source, self.out_dir).compute(self.state, time.time() - start)
        (self.out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
        return stats

    def _recount_if_ratio_changed(self) -> None:
        """Rewrites n_tokens in existing shards and the state's token total when ``chars_per_token`` changed."""
        if self.state.chars_per_token == self.source.chars_per_token:
            return
        shards = sorted(self.out_dir.glob("shard_*.parquet"))
        if shards:
            logger.info("%s: recounting %d shards at %s chars/token", self.source.name, len(shards), self.source.chars_per_token)
        total = 0
        for shard in shards:
            table = pq.read_table(shard)
            n_tokens = pc.cast(pc.ceil(pc.divide(pc.cast(table["n_chars"], pa.float64()), self.source.chars_per_token)), pa.int64())
            table = table.set_column(table.schema.get_field_index("n_tokens"), "n_tokens", n_tokens)
            tmp = shard.with_suffix(".parquet.tmp")
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, shard)
            total += int(pc.sum(n_tokens).as_py())
        self.state.tokens = total
        self.state.chars_per_token = self.source.chars_per_token
        self.state.save()

    def _annotate(self, table: pa.Table) -> pa.Table:
        text = table["text"]
        words = pc.list_value_length(pc.utf8_split_whitespace(text))
        return (
            table.append_column("n_tokens", self.estimator.estimate(text))
            .append_column("n_chars", pc.cast(pc.utf8_length(text), pa.int64()))
            .append_column("n_bytes", pc.cast(pc.binary_length(text), pa.int64()))
            .append_column("n_words", pc.cast(words, pa.int64()))
        )

    def _download(self) -> None:
        reader = ParquetStreamReader(self.source.repo, self.source.data_dir, self.out_dir / "_scratch")
        writer = ShardWriter(self.out_dir, self.state.next_shard, self.docs_per_shard)
        target = self.source.target_tokens
        bar = tqdm(total=target, initial=self.state.tokens, unit="tok", unit_scale=True, desc=self.source.name)
        reached = False

        for fi, rg, table in reader.iter_from(self.state.file_idx, self.state.row_group):
            table = self._annotate(table)
            cumulative = pc.cumulative_sum(table["n_tokens"])
            remaining = target - self.state.tokens
            if cumulative[-1].as_py() >= remaining:
                keep = pc.index(pc.greater_equal(cumulative, remaining), True).as_py() + 1
                table = table.slice(0, keep)
                reached = True
            tokens = int(pc.sum(table["n_tokens"]).as_py())
            writer.add(table)
            self.state.tokens += tokens
            self.state.docs += table.num_rows
            self.state.file_idx, self.state.row_group = fi, rg + 1
            bar.update(tokens)
            if writer.is_full or reached:
                self._checkpoint(writer)
            if reached:
                break

        bar.close()
        self.state.exhausted = not reached
        self._checkpoint(writer)
        self.state.done = True
        self.state.save()

    def _checkpoint(self, writer: ShardWriter) -> None:
        writer.flush()
        self.state.next_shard = writer.index
        self.state.chars_per_token = self.source.chars_per_token
        self.state.save()


class DatasetDownloader:
    """Downloads every POPEYE source and writes a combined report."""

    SOURCES = [
        # Ratios are exact counts of the prepared corpus with the final tokenizer (BPE + Metaspace + punctuation split).
        # Egyptian Arabic is its whole single file (~485M prepared tokens); Standard Arabic was downloaded to fill
        # Arabic to ~1B and lands at ~558M, so Arabic totals ~1.04B. English is capped at 1B in corpus_cleaner.py.
        SourceConfig("arz_egyptian", "HuggingFaceFW/fineweb-2", "data/arz_Arab/train", 600_000_000, chars_per_token=3.481),
        SourceConfig("arb_standard", "HuggingFaceFW/fineweb-2", "data/arb_Arab/train", 538_000_000, chars_per_token=3.759, margin=0.025),
        SourceConfig("en_fineweb", "HuggingFaceFW/fineweb", "sample/10BT", 1_000_000_000, chars_per_token=3.915),
    ]

    def __init__(self, out_root: Path | None = None, sources: list[SourceConfig] | None = None) -> None:
        self.out_root = out_root or Path(__file__).resolve().parents[1] / "data" / "raw"
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.sources = sources or self.SOURCES

    def run(self) -> dict:
        results = [SourceDownloader(s, self.out_root).run() for s in self.sources]
        report = {
            "total_tokens_est": sum(r["tokens_est"] for r in results),
            "total_target_tokens": sum(r["target_tokens"] for r in results),
            "total_disk_bytes": sum(r["disk_bytes"] for r in results),
            "sources": results,
        }
        (self.out_root / "report.json").write_text(json.dumps(report, indent=2))
        self.print_report(report)
        return report

    @staticmethod
    def print_report(report: dict) -> None:
        header = f"{'source':<14}{'docs':>11}{'tokens (est)':>15}{'target':>15}{'words':>15}{'tok/doc':>9}{'disk GB':>9}  status"
        print("\n" + header + "\n" + "-" * len(header))
        for r in report["sources"]:
            status = "ok" if r["reached_target"] else "EXHAUSTED (short of target)"
            print(
                f"{r['source']['name']:<14}{r['docs']:>11,}{r['tokens_est']:>15,}{r['target_tokens']:>15,}"
                f"{r['words']:>15,}{r['tokens_per_doc']['median']:>9.0f}{r['disk_bytes'] / 1e9:>9.2f}  {status}"
            )
        print("-" * len(header))
        print(f"{'total':<14}{'':>11}{report['total_tokens_est']:>15,}{report['total_target_tokens']:>15,}")
        print("tokens estimated as ceil(chars / chars_per_token) per document", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    DatasetDownloader().run()
