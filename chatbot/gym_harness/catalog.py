"""POPEYE v2's context: retrieved exercises written as the catalog lines it was fine-tuned on.

The model learned from free-exercise-db entries (``- Barbell Squat: quadriceps + glutes (barbell)``) and,
for Arabic-only questions, the same entries in Egyptian Arabic from our glossary. ``knowledge/popeye_catalog.json``
holds that entry for each of our exercises it covers; the format is copied from ``SFTContextAdder`` and
``ArabicContextBuilder`` in ``src/popeye/data/sft_dataset_builder.py``.
"""
from __future__ import annotations

import re

from .arabic import is_arabic
from .retrieval import Doc, KnowledgeBase

_LATIN = re.compile(r"[A-Za-z]")


class CatalogContext:
    def __init__(self, kb: KnowledgeBase):
        self.kb = kb

    def lines(self, user: str, docs: list[Doc]) -> list[str]:
        """One line per retrieved exercise. An exercise the user names comes first, with its level, mechanic and steps."""
        named = self.kb.match_exercise_in(user)
        named = named["id"] if named and named["id"] in self.kb.catalog else None
        found = [d.id for d in docs if d.kind == "exercise" and d.id in self.kb.catalog and d.id != named]
        # Training wrote Arabic context only for questions with no Latin letters; code-switched ones got English.
        arabic = is_arabic(user) and not _LATIN.search(user)
        short, full = (self.short_ar, self.full_ar) if arabic else (self.short_en, self.full_en)
        return ([full(self.kb.catalog[named])] if named else []) + [short(self.kb.catalog[i]) for i in found]

    @staticmethod
    def short_en(e: dict) -> str:
        helpers = f" + {', '.join(e['secondaryMuscles'])}" if e["secondaryMuscles"] else ""
        return f"- {e['name']}: {', '.join(e['primaryMuscles'])}{helpers} ({e['equipment']})"

    @classmethod
    def full_en(cls, e: dict) -> str:
        line = f"{cls.short_en(e)[:-1]}, {e['level']}, {e['mechanic']})"
        if e.get("instructions"):
            line += "\n  Steps: " + " ".join(f"{i}. {s}" for i, s in enumerate(e["instructions"], 1))
        return line

    @staticmethod
    def short_ar(e: dict) -> str:
        primary = [e["muscles_ar"][m] for m in e["primaryMuscles"]]
        helpers = [e["muscles_ar"][m] for m in e["secondaryMuscles"]]
        suffix = f" + {', '.join(helpers)}" if helpers else ""
        return f"- {e['name_ar']}: {', '.join(primary)}{suffix} ({e['equipment_ar']})"

    @classmethod
    def full_ar(cls, e: dict) -> str:
        line = cls.short_ar(e)
        if e.get("steps_ar"):
            line += "\n  الخطوات: " + " ".join(f"{i}. {s}" for i, s in enumerate(e["steps_ar"], 1))
        return line
