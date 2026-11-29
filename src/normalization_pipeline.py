"""Normalization pipeline (Type B): lightweight character normalisation, run in training AND at inference.

The rules are expressed once as a Hugging Face ``normalizers.Sequence``. The
same object is attached to the tokenizer, so it is saved inside
``tokenizer.json`` and runs automatically on every encode: corpus text while
training the tokenizer, and a user's prompt at inference. That is what keeps
the tokens identical in both places.

Rules, in order:
    1. NFC, then fold Latin ligatures and Arabic presentation forms
       (but not ½, ², ™ or …, which full NFKC would change)
    2. remove control and invisible characters, unify line breaks
    3. Arabic: remove tatweel, map Persian letters to Arabic, optionally strip
       diacritics and unify alef forms and digits
    4. collapse stretched emphasis: an Arabic letter 3+ times, punctuation 2+
       times, dots 4+ to "...", dashes 3+ to "--"
    5. collapse horizontal whitespace, trim around line breaks, at most one blank line

HF ``Replace`` has no back-references, so a rule like "any letter repeated"
becomes one rule per character.

Usage:
    pipeline = NormalizationPipeline()
    tokenizer.normalizer = pipeline.build_normalizer()
    pipeline.normalize_text("كتيييير جدا؟؟؟؟")
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from tokenizers import Regex, normalizers


class NormalizationPipeline:
    """Builds the shared normaliser as a Hugging Face ``normalizers.Sequence``."""

    # 1. compatibility folding: only these ranges get NFKC
    # Latin ligatures (ﬁ) and Arabic Presentation Forms-B (ﻻ and letter shapes), 88% of compatibility characters in
    # the data. Rare Presentation Forms-A ligatures and fullwidth ASCII are folded once in Type A instead, since each
    # needs its own rule and 470 rules made the sequence 4x slower.
    COMPAT_RANGES = [(0xFB00, 0xFB06), (0xFE70, 0xFEFE)]

    # 2. invisible formatting and control characters
    CONTROL = r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]"
    INVISIBLE = "[\u00AD\u200B-\u200F\u202A-\u202E\u2060-\u2064\u2066-\u2069\uFEFF]"

    # 3. Arabic script variants
    TATWEEL = "\u0640+"
    DIACRITICS = "[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
    PERSIAN_TO_ARABIC = {"\u06A9": "\u0643", "\u06CC": "\u064A", "\u06C0": "\u0629"}
    ALEF_VARIANTS = "[\u0622\u0623\u0625\u0671]"
    DIGITS = {**{chr(0x0660 + i): str(i) for i in range(10)}, **{chr(0x06F0 + i): str(i) for i in range(10)}}

    # 4. repetition: Arabic letters only, since in Latin script three in a row is often real (XIII, CCC, WWW)
    ARABIC_LETTERS = [chr(cp) for cp in [*range(0x0621, 0x063B), *range(0x0641, 0x064B)]]
    PUNCTUATION = list("!?,:_=*~") + ["؟", "،", "؛"]

    def __init__(self, remove_diacritics: bool = True, normalize_alef: bool = False, normalize_digits: bool = False) -> None:
        self.remove_diacritics = remove_diacritics
        self.normalize_alef = normalize_alef
        self.normalize_digits = normalize_digits
        self._normalizer = self.build_normalizer()

    def build_normalizer(self) -> normalizers.Sequence:
        """Returns the full rule list as one ``normalizers.Sequence``, ready to attach to a tokenizer."""
        return normalizers.Sequence(
            [
                *self.unicode_rules(),
                *self.arabic_rules(),
                *self.repetition_rules(),
                *self.whitespace_rules(),
            ]
        )

    def normalize_text(self, text: str) -> str:
        """Normalises one string with exactly the rules the tokenizer uses."""
        return self._normalizer.normalize_str(text)

    def unicode_rules(self) -> list[normalizers.Normalizer]:
        rules: list[normalizers.Normalizer] = [normalizers.NFC()]
        rules += [self._replace_chars(chars, target) for target, chars in self._compat_groups().items()]
        rules += [
            normalizers.Replace(Regex(self.CONTROL), ""),
            normalizers.Replace(Regex(self.INVISIBLE), ""),
            normalizers.Replace(Regex(r"\r\n?"), "\n"),
        ]
        return rules

    def arabic_rules(self) -> list[normalizers.Normalizer]:
        rules: list[normalizers.Normalizer] = [normalizers.Replace(Regex(self.TATWEEL), "")]
        rules += [normalizers.Replace(src, dst) for src, dst in self.PERSIAN_TO_ARABIC.items()]
        if self.remove_diacritics:
            rules.append(normalizers.Replace(Regex(self.DIACRITICS), ""))
        if self.normalize_alef:
            rules.append(normalizers.Replace(Regex(self.ALEF_VARIANTS), "\u0627"))
        if self.normalize_digits:
            rules += [normalizers.Replace(src, dst) for src, dst in self.DIGITS.items()]
        return rules

    def repetition_rules(self) -> list[normalizers.Normalizer]:
        rules = [normalizers.Replace(Regex(f"{ch}{{3,}}"), ch) for ch in self.ARABIC_LETTERS]
        rules += [normalizers.Replace(Regex(f"{re.escape(ch)}{{2,}}"), ch) for ch in self.PUNCTUATION]
        rules += [
            normalizers.Replace(Regex(r"\.{4,}"), "..."),
            normalizers.Replace(Regex(r"-{3,}"), "--"),
        ]
        return rules

    def whitespace_rules(self) -> list[normalizers.Normalizer]:
        return [
            normalizers.Replace(Regex(r"[^\S\n]+"), " "),
            normalizers.Replace(Regex(r" *\n *"), "\n"),
            normalizers.Replace(Regex(r"\n{3,}"), "\n\n"),
            normalizers.Strip(),
        ]

    def _compat_groups(self) -> dict[str, list[str]]:
        """Maps each NFKC result to the characters in COMPAT_RANGES that fold to it."""
        groups: dict[str, list[str]] = defaultdict(list)
        for start, end in self.COMPAT_RANGES:
            for cp in range(start, end + 1):
                ch = chr(cp)
                folded = unicodedata.normalize("NFKC", ch)
                if folded != ch:
                    groups[folded].append(ch)
        return groups

    @staticmethod
    def _replace_chars(chars: list[str], target: str) -> normalizers.Normalizer:
        if len(chars) == 1:
            return normalizers.Replace(chars[0], target)
        return normalizers.Replace(Regex("[" + "".join(re.escape(c) for c in chars) + "]"), target)
