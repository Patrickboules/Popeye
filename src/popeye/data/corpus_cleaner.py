"""Type A: heavy, destructive preparation, run ONCE offline on the raw corpus.

FineWeb is already extracted to plain text, so there are no wiki templates or
reference sections to cut. The web equivalent is removing content a model
should not learn from and dropping documents that are not worth keeping:

    remove   URLs, emails and @mentions, with any brackets they leave empty
    remove   Franco-Arabic words, and whole lines made mostly of them (Arabic only)
    remove   boilerplate lines such as "اقرأ أيضا" or "Share this:"
    collapse repeated emoji (HF normalizers cannot express this, so it is not in the normalization pipeline)
    fold     rare compatibility characters the normalization pipeline leaves alone
             (Arabic Presentation Forms-A ligatures, fullwidth ASCII)
    drop     documents with mojibake, documents left empty, and Arabic
             documents whose letters are at least 20% Latin

Running this file applies it to the whole corpus: every ``data/raw/<source>/shard_*.parquet``
is prepared in parallel into ``data/clean/<source>/`` (existing outputs are skipped), sources in
``CorpusCleaner.TOKEN_CAPS`` are cut to that many tokens (``cap.json`` records the cut; raw shards
are never touched), and ``data/clean/report.json`` summarises what each source kept.

The normalization pipeline (Type B) is NOT applied here: it travels inside the tokenizer,
so the prepared corpus stays readable.

Classes:
    TypeAPreparation   one document or DataFrame: prepare_document(), clean_dataframe()
    ShardCleaner       one raw shard -> one prepared shard
    CorpusCleaner      every source, the token caps and the report

Usage:
    uv run python Popeye/src/corpus_cleaner.py
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from ftfy.badness import is_bad
from tqdm import tqdm

from .dataset_downloader import DatasetDownloader, TokenEstimator


class TypeAPreparation:
    """Removes unwanted content from raw documents and drops the ones not worth keeping."""

    # web: links, addresses and handles, each with the horizontal space before it
    URL_RE = re.compile(r"[^\S\n]*\b(?:https?://|www\.)[^\s<>\"']*[^\s<>\"'.,;:!?)\]]")
    EMAIL_RE = re.compile(r"[^\S\n]*\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
    MENTION_RE = re.compile(r"[^\S\n]*(?<![\w@])@\w{2,}")
    EMPTY_BRACKETS_RE = re.compile(r"[^\S\n]*(?:\([^\S\n]*\)|\[[^\S\n]*\]|\{[^\S\n]*\}|<[^\S\n]*>)")

    # franco: Arabic written in Latin letters with digits for missing sounds (3ayez, 7abibi, al3ab)
    FRANCO_WORD_RE = re.compile(
        r"(?<![\w@])"  # word start, not inside a handle
        r"(?=[A-Za-z235789']{4,}(?!\w))"  # whole word is letters + Franco digits, 4+ long
        r"(?=[A-Za-z235789']*[aeiouyAEIOUY])"  # has a vowel, so codes like B2B are not Franco
        r"[A-Za-z']*[235789][A-Za-z][A-Za-z235789']*"  # a Franco digit followed by a letter
    )

    # boilerplate: whole lines that are site furniture, matched case-insensitively
    BOILERPLATE_LINE_RE = re.compile(
        r"(?im)^[^\S\n]*(?:"
        r"اقرأ أيضا|اقرأ أيضا\u064B|إقرأ أيضا|إقرأ أيضا\u064B|اقرأ المزيد|شارك|شارك هذا|شارك المقال|تابعونا|تابعنا"
        r"|جميع الحقوق محفوظة[^\n]{0,60}|اضغط هنا|إعلان"
        r"|share|share this:?|tweet|click to share[^\n]{0,60}|read more|related posts:?|advertisement"
        r"|all rights reserved\.?|copyright ©[^\n]{0,60}"
        r")[^\S\n]*[:.!]?[^\S\n]*$\n?"
    )

    # emoji: one emoji (with optional variation selector) repeated
    EMOJI_REPEAT_RE = re.compile("([\U0001F300-\U0001FAFF\u2600-\u27BF]\uFE0F?)\\1+")

    # compatibility characters Type B does not fold
    RARE_COMPAT_RE = re.compile("[\uFB50-\uFDFF\uFF01-\uFF5E]")

    # mojibake: ftfy's detector, plus runs of the replacement character left by failed decoding
    REPLACEMENT_RUN_RE = re.compile("\uFFFD{3,}")

    # script share: Arabic letters include presentation forms, since Type B has not run yet
    ARABIC_LETTER_RE = re.compile("[\u0621-\u064A\u0671-\u06D3\uFB50-\uFDFF\uFE70-\uFEFE]")
    LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

    def __init__(
        self,
        language: str = "ar",
        remove_mentions: bool = True,
        max_latin_share: float = 0.2,
        franco_line_share: float = 0.3,
    ) -> None:
        if language not in {"ar", "en"}:
            raise ValueError(f"language must be 'ar' or 'en', got {language!r}")
        self.language = language
        self.remove_mentions = remove_mentions
        self.max_latin_share = max_latin_share
        self.franco_line_share = franco_line_share

    def prepare_document(self, text: str) -> str | None:
        """Cleans one document, or returns None if it should be dropped."""
        if self.has_mojibake(text):
            return None
        text = self.remove_web(text)
        if self.language == "ar":
            text = self.remove_franco(text)
        text = self.remove_boilerplate(text)
        text = self.collapse_emoji(text)
        text = self.fold_rare_compat(text).strip()
        if not text:
            return None
        if self.language == "ar" and self.latin_share(text) >= self.max_latin_share:
            return None
        return text

    def clean_dataframe(self, df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
        """Runs ``prepare_document`` on every row and removes the dropped ones."""
        out = df.copy()
        out[text_column] = [self.prepare_document(t) for t in out[text_column]]
        return out[out[text_column].notna()].reset_index(drop=True)

    def has_mojibake(self, text: str) -> bool:
        return bool(self.REPLACEMENT_RUN_RE.search(text)) or is_bad(text)

    def remove_web(self, text: str) -> str:
        """Removes URLs, emails and @mentions, and brackets left empty. Emails go first so their domain is not read as a URL."""
        text = self.EMAIL_RE.sub("", text)
        text = self.URL_RE.sub("", text)
        if self.remove_mentions:
            text = self.MENTION_RE.sub("", text)
        return self.EMPTY_BRACKETS_RE.sub("", text)

    def remove_franco(self, text: str) -> str:
        """Removes Franco-Arabic words. A line where they make up ``franco_line_share`` of all words is dropped whole."""
        lines = []
        for line in text.split("\n"):
            franco = len(self.FRANCO_WORD_RE.findall(line))
            if not franco:
                lines.append(line)
            elif franco / len(line.split()) < self.franco_line_share:
                lines.append(self.FRANCO_WORD_RE.sub("", line))
        return "\n".join(lines)

    def remove_boilerplate(self, text: str) -> str:
        return self.BOILERPLATE_LINE_RE.sub("", text)

    def collapse_emoji(self, text: str) -> str:
        return self.EMOJI_REPEAT_RE.sub(r"\1", text)

    def fold_rare_compat(self, text: str) -> str:
        return self.RARE_COMPAT_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)

    def latin_share(self, text: str) -> float:
        """Fraction of Arabic + Latin letters that are Latin."""
        latin = len(self.LATIN_LETTER_RE.findall(text))
        arabic = len(self.ARABIC_LETTER_RE.findall(text))
        return latin / (latin + arabic) if latin + arabic else 0.0


@dataclass(frozen=True)
class CleanJob:
    """One raw shard to prepare."""

    source: str
    language: str
    chars_per_token: float
    raw_path: Path
    clean_path: Path


class ShardCleaner:
    """Prepares one raw shard and writes it."""

    def __init__(self, job: CleanJob) -> None:
        self.job = job
        self.preparation = TypeAPreparation(language=job.language)
        self.estimator = TokenEstimator(job.chars_per_token)

    def run(self) -> None:
        df = pq.read_table(self.job.raw_path, columns=["id", "url", "text"]).to_pandas()
        kept = pa.Table.from_pandas(self.preparation.clean_dataframe(df), preserve_index=False)
        text = kept["text"]
        kept = (
            kept.append_column("n_tokens", self.estimator.estimate(text))
            .append_column("n_chars", pc.cast(pc.utf8_length(text), pa.int64()))
            .append_column("n_words", pc.cast(pc.list_value_length(pc.utf8_split_whitespace(text)), pa.int64()))
        )
        self.job.clean_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.job.clean_path.with_suffix(".parquet.tmp")
        pq.write_table(kept, tmp, compression="zstd")
        os.replace(tmp, self.job.clean_path)

    @staticmethod
    def run_job(job: CleanJob) -> None:
        ShardCleaner(job).run()


class CorpusCleaner:
    """Prepares every source in parallel and writes a report."""

    LANGUAGES = {"arz_egyptian": "ar", "arb_standard": "ar", "en_fineweb": "en"}
    TOKEN_CAPS = {"en_fineweb": 1_000_000_000}

    def __init__(self, root: Path | None = None, workers: int | None = None) -> None:
        self.root = root or Path(__file__).resolve().parents[1]
        self.raw_root = self.root / "data" / "raw"
        self.clean_root = self.root / "data" / "clean"
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.sources = {s.name: s for s in DatasetDownloader.SOURCES}

    def jobs(self) -> list[CleanJob]:
        jobs = []
        for name, language in self.LANGUAGES.items():
            cap = self._cap_marker(name)
            for raw in sorted((self.raw_root / name).glob("shard_*.parquet")):
                if cap and raw.name > cap["last_shard"]:
                    continue  # cut by the token cap on an earlier run
                jobs.append(CleanJob(name, language, self.sources[name].chars_per_token, raw, self.clean_root / name / raw.name))
        return jobs

    def run(self) -> dict:
        todo = [j for j in self.jobs() if not j.clean_path.exists()]
        with ProcessPoolExecutor(self.workers) as pool:
            futures = [pool.submit(ShardCleaner.run_job, j) for j in todo]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="preparing shards", unit="shard"):
                fut.result()
        for name, cap in self.TOKEN_CAPS.items():
            if not self._cap_marker(name):
                self.apply_cap(name, cap)
        report = self.report()
        (self.clean_root / "report.json").write_text(json.dumps(report, indent=2))
        self.print_report(report)
        return report

    def _cap_marker(self, name: str) -> dict | None:
        path = self.clean_root / name / "cap.json"
        return json.loads(path.read_text()) if path.exists() else None

    def _doc_tokens(self, name: str, n_chars: pa.ChunkedArray) -> pa.Array:
        """Per-document tokens from characters at the source's current ratio."""
        ratio = self.sources[name].chars_per_token
        return pc.cast(pc.ceil(pc.divide(pc.cast(n_chars, pa.float64()), ratio)), pa.int64())

    def apply_cap(self, name: str, cap: int) -> None:
        """Keeps prepared shards in order until ``cap`` tokens, truncating the crossing shard and removing the rest."""
        shards = sorted((self.clean_root / name).glob("shard_*.parquet"))
        total = 0
        for i, shard in enumerate(shards):
            table = pq.read_table(shard)
            tokens = self._doc_tokens(name, table["n_chars"])
            shard_total = int(pc.sum(tokens).as_py())
            if total + shard_total < cap:
                total += shard_total
                continue
            keep = pc.index(pc.greater_equal(pc.cumulative_sum(tokens), cap - total), True).as_py() + 1
            table = table.slice(0, keep).set_column(table.schema.get_field_index("n_tokens"), "n_tokens", tokens[:keep])
            tmp = shard.with_suffix(".parquet.tmp")
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, shard)
            total += int(pc.sum(tokens[:keep]).as_py())
            for later in shards[i + 1 :]:
                later.unlink()
            marker = {"cap_tokens": cap, "kept_tokens": total, "last_shard": shard.name, "kept_docs_in_last_shard": keep}
            (self.clean_root / name / "cap.json").write_text(json.dumps(marker, indent=2))
            print(f"{name}: capped at {total:,} tokens, cut inside {shard.name}, removed {len(shards) - i - 1} later shards")
            return
        print(f"{name}: {total:,} tokens, under the {cap:,} cap")

    def _totals(self, name: str, paths: list[Path]) -> dict:
        tables = [pq.read_table(p, columns=["n_chars"]) for p in paths]
        return {
            "docs": sum(t.num_rows for t in tables),
            "n_chars": sum(int(pc.sum(t["n_chars"]).as_py() or 0) for t in tables),
            "n_tokens": sum(int(pc.sum(self._doc_tokens(name, t["n_chars"])).as_py() or 0) for t in tables),
        }

    def report(self) -> dict:
        sources = {}
        for name, language in self.LANGUAGES.items():
            raw = self._totals(name, sorted((self.raw_root / name).glob("shard_*.parquet")))
            clean = self._totals(name, sorted((self.clean_root / name).glob("shard_*.parquet")))
            budget = self.sources[name].token_budget
            sources[name] = {
                "language": language,
                "docs_in": raw["docs"],
                "docs_out": clean["docs"],
                "docs_kept_pct": round(clean["docs"] / raw["docs"] * 100, 2),
                "chars_kept_pct": round(clean["n_chars"] / raw["n_chars"] * 100, 2),
                "tokens_out": clean["n_tokens"],
                "token_budget": self.TOKEN_CAPS.get(name, budget),
                "tokens_vs_budget_pct": round(clean["n_tokens"] / budget * 100, 2),
            }
        return {"sources": sources, "total_tokens_out": sum(s["tokens_out"] for s in sources.values())}

    @staticmethod
    def print_report(report: dict) -> None:
        header = f"{'source':<14}{'docs in':>12}{'docs out':>12}{'kept %':>8}{'chars %':>9}{'tokens out':>15}{'budget':>15}{'vs budget':>10}"
        print("\n" + header + "\n" + "-" * len(header))
        for name, s in report["sources"].items():
            print(
                f"{name:<14}{s['docs_in']:>12,}{s['docs_out']:>12,}{s['docs_kept_pct']:>8.2f}{s['chars_kept_pct']:>9.2f}"
                f"{s['tokens_out']:>15,}{s['token_budget']:>15,}{s['tokens_vs_budget_pct']:>9.1f}%"
            )
        print("-" * len(header))
        print(f"{'total':<14}{'':>12}{'':>12}{'':>8}{'':>9}{report['total_tokens_out']:>15,}", flush=True)


if __name__ == "__main__":
    CorpusCleaner().run()
