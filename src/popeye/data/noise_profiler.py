"""Measure noise in the downloaded raw shards and what Type A + Type B do to it.

For each source a random sample of documents is drawn from its shards, and:
  1. pattern counts: share of documents matching each noise regex, with one example,
  2. script share: how much of each document's lettering is Latin vs Arabic,
  3. cleaner impact: documents kept and characters left after Type A, then Type B.

Results are written to ``reports/noise_profile.json`` and ``reports/noise_profile.md``.

Usage:
    uv run python Popeye/src/noise_profiler.py
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from .corpus_cleaner import TypeAPreparation
from .normalization_pipeline import NormalizationPipeline


@dataclass(frozen=True)
class NoisePattern:
    """One kind of noise, found by a regex."""

    name: str
    regex: str
    note: str

    def compile(self) -> re.Pattern:
        return re.compile(self.regex)


class NoisePatterns:
    """The noise regexes used in the EDA, grouped like the cleaner's steps."""

    ALL = [
        # unicode
        NoisePattern("invisible_bidi", "[​-‏‪-‮⁦-⁩﻿]", "zero-width and bidi control marks"),
        NoisePattern("control_chars", r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "ASCII control characters"),
        NoisePattern("presentation_forms", "[ﭐ-﷿ﹰ-﻿]", "Arabic ligature code points such as ﻻ"),
        NoisePattern("mojibake", r"Ã.|Ø[\u0080-¿]|Ù[\u0080-¿]|Ш[ЄЃ]", "UTF-8 decoded with the wrong codec"),
        # arabic
        NoisePattern("tatweel", "ـ", "kashida stretch character"),
        NoisePattern("diacritics", "[ً-ْ]", "harakat, shadda, sukun"),
        NoisePattern("quran_marks", "[ۖ-ۭ]", "Quranic annotation marks"),
        NoisePattern("persian_letters", "[کی]", "Persian kaf and ya"),
        NoisePattern("arabic_indic_digits", "[٠-٩]", "٠-٩ digits"),
        # web
        NoisePattern("url", r"https?://|www\.", "links"),
        NoisePattern("email", r"[\w.+-]+@[\w-]+\.[\w.]+", "email addresses"),
        NoisePattern("mention_hashtag", r"(?<!\w)[@#][\w؀-ۿ]+", "@handles and #hashtags"),
        NoisePattern("html_tag", r"</?[a-zA-Z][^>]{0,40}>", "leftover HTML tags"),
        NoisePattern("html_entity", r"&[a-z]+;|&#\d+;", "HTML entities such as &nbsp;"),
        # franco
        NoisePattern("franco_arabic", TypeAPreparation.FRANCO_WORD_RE.pattern, "Arabic in Latin letters (3ayez, 7abibi)"),
        # repetition
        NoisePattern("letter_repeat_3plus", r"([ء-غف-ي])\1{2,}", "stretched Arabic letters (كتيييير)"),
        NoisePattern("punct_repeat_2plus", r"([!?.؟،])\1+", "repeated punctuation (؟؟؟)"),
        NoisePattern("emoji", "[\U0001F300-\U0001FAFF☀-➿]", "emoji"),
        # whitespace
        NoisePattern("multi_space", r"[ \t]{2,}", "runs of spaces or tabs"),
        NoisePattern("blank_lines_3plus", r"\n{3,}", "more than one blank line"),
        # boilerplate
        NoisePattern(
            "boilerplate_line",
            r"(?m)^(?:اقرأ أيضا|اقرأ أيضاً|شارك|تابعونا|جميع الحقوق محفوظة|Share|Tweet)\b",
            "repeated site furniture lines",
        ),
    ]


class ShardSampler:
    """Draws a reproducible random sample of documents from a source's shards."""

    def __init__(self, source_dir: Path, sample_size: int, seed: int) -> None:
        self.source_dir = source_dir
        self.sample_size = sample_size
        self.seed = seed

    def sample(self) -> list[str]:
        shards = sorted(self.source_dir.glob("shard_*.parquet"))
        if not shards:
            raise FileNotFoundError(f"no shards in {self.source_dir}")
        rng = random.Random(self.seed)
        per_shard = max(1, self.sample_size // len(shards))
        texts: list[str] = []
        for shard in shards:
            column = pq.read_table(shard, columns=["text"])["text"].to_pylist()
            texts += rng.sample(column, min(per_shard, len(column)))
        rng.shuffle(texts)
        return texts[: self.sample_size]


class SourceProfiler:
    """Profiles one source: pattern counts, Latin share and cleaner impact."""

    LATIN_BUCKETS = [(0.0, 0.0), (0.0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0)]
    ARABIC_RE = re.compile("[؀-ۿ]")
    LATIN_RE = re.compile(r"[A-Za-z]")

    def __init__(self, name: str, texts: list[str], preparation: TypeAPreparation, normalizer: NormalizationPipeline) -> None:
        self.name = name
        self.texts = texts
        self.preparation = preparation
        self.normalizer = normalizer

    def run(self) -> dict:
        return {
            "source": self.name,
            "docs_sampled": len(self.texts),
            "patterns": self.pattern_counts(),
            "latin_share": self.latin_share(),
            "cleaner": self.cleaner_impact(),
        }

    def pattern_counts(self) -> list[dict]:
        rows = []
        for pattern in NoisePatterns.ALL:
            regex = pattern.compile()
            hits = [m for m in (regex.search(t) for t in self.texts) if m]
            example = ""
            if hits:
                m = hits[0]
                example = m.string[max(0, m.start() - 30) : m.end() + 30]
            rows.append(
                {
                    "pattern": pattern.name,
                    "note": pattern.note,
                    "docs_pct": round(len(hits) / len(self.texts) * 100, 2),
                    "example": example,
                }
            )
        return rows

    def latin_share(self) -> dict:
        shares = []
        latin_total = arabic_total = 0
        for text in self.texts:
            latin, arabic = len(self.LATIN_RE.findall(text)), len(self.ARABIC_RE.findall(text))
            latin_total += latin
            arabic_total += arabic
            shares.append(latin / (latin + arabic) if latin + arabic else 0.0)
        buckets = {}
        for lo, hi in self.LATIN_BUCKETS:
            if lo == hi:
                count = sum(s == 0 for s in shares)
                label = "none"
            else:
                count = sum(lo < s <= hi for s in shares) if lo else sum(0 < s <= hi for s in shares)
                label = f"{lo:.0%}-{hi:.0%}"
            buckets[label] = round(count / len(shares) * 100, 2)
        return {
            "docs_pct_by_latin_share": buckets,
            "latin_letters_pct": round(latin_total / max(1, latin_total + arabic_total) * 100, 2),
        }

    def cleaner_impact(self) -> dict:
        prep = self.preparation
        prepared = [prep.prepare_document(t) for t in self.texts]
        kept = [self.normalizer.normalize_text(t) for t in prepared if t is not None]
        mojibake = [t for t in self.texts if prep.has_mojibake(t)]
        latin = [t for t, p in zip(self.texts, prepared) if p is None and not prep.has_mojibake(t) and prep.latin_share(t) >= prep.max_latin_share]
        n = len(self.texts)
        return {
            "docs_kept_pct": round(len(kept) / n * 100, 2),
            "docs_dropped_mojibake_pct": round(len(mojibake) / n * 100, 2),
            "docs_dropped_latin_share_pct": round(len(latin) / n * 100, 2),
            "docs_dropped_empty_pct": round((n - len(kept) - len(mojibake) - len(latin)) / n * 100, 2),
            "chars_kept_pct": round(sum(map(len, kept)) / sum(map(len, self.texts)) * 100, 2),
            "dropped_examples": [{"latin_share": round(prep.latin_share(t), 2), "text": t[:150]} for t in latin[:5]],
        }


class NoiseReport:
    """Writes profiling results as JSON and as a Markdown summary."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def write(self, results: list[dict], settings: dict) -> None:
        payload = {"settings": settings, "sources": results}
        (self.out_dir / "noise_profile.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        (self.out_dir / "noise_profile.md").write_text(self.markdown(results, settings))

    @staticmethod
    def markdown(results: list[dict], settings: dict) -> str:
        names = [r["source"] for r in results]
        lines = [
            "# Noise profile",
            "",
            f"Generated by `src/noise_profiler.py`: {settings['sample_size']:,} random documents per source, seed {settings['seed']}.",
            "Pattern rows give the share of documents with at least one match.",
            "",
            "## Pattern counts (% of documents)",
            "",
            "| pattern | " + " | ".join(names) + " | what it is |",
            "|---|" + "---|" * len(names) + "---|",
        ]
        for i, pattern in enumerate(NoisePatterns.ALL):
            cells = " | ".join(f"{r['patterns'][i]['docs_pct']:.2f}" for r in results)
            lines.append(f"| {pattern.name} | {cells} | {pattern.note} |")
        lines += ["", "## Latin share (% of documents)", "", "| Latin letters | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for label in results[0]["latin_share"]["docs_pct_by_latin_share"]:
            cells = " | ".join(f"{r['latin_share']['docs_pct_by_latin_share'][label]:.2f}" for r in results)
            lines.append(f"| {label} | {cells} |")
        cells = " | ".join(f"{r['latin_share']['latin_letters_pct']:.2f}" for r in results)
        lines.append(f"| **all letters that are Latin** | {cells} |")
        lines += ["", "## Type A + Type B impact", "", "| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for key in ["docs_kept_pct", "docs_dropped_mojibake_pct", "docs_dropped_latin_share_pct", "docs_dropped_empty_pct", "chars_kept_pct"]:
            cells = " | ".join(f"{r['cleaner'][key]:.2f}" for r in results)
            lines.append(f"| {key} | {cells} |")
        return "\n".join(lines) + "\n"


class NoiseProfiler:
    """Profiles every downloaded Arabic source and saves the report."""

    SOURCES = {"arz_egyptian": "ar", "arb_standard": "ar"}

    def __init__(self, sample_size: int = 30_000, seed: int = 0, root: Path | None = None) -> None:
        self.root = root or Path(__file__).resolve().parents[1]
        self.sample_size = sample_size
        self.seed = seed

    def run(self) -> list[dict]:
        results = []
        for name, language in self.SOURCES.items():
            texts = ShardSampler(self.root / "data" / "raw" / name, self.sample_size, self.seed).sample()
            print(f"profiling {name}: {len(texts):,} docs", flush=True)
            results.append(SourceProfiler(name, texts, TypeAPreparation(language=language), NormalizationPipeline()).run())
        settings = {"sample_size": self.sample_size, "seed": self.seed}
        NoiseReport(self.root / "reports").write(results, settings)
        print(f"wrote {self.root / 'reports'}/noise_profile.{{json,md}}")
        return results


if __name__ == "__main__":
    NoiseProfiler().run()
