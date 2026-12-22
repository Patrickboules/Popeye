"""Rule-based intent router.

A small from-scratch model is unlikely to emit reliable function calls, so the
harness spots clear intents itself and runs the tool before the model answers.
The model can still call tools with ``<tool>{...}</tool>`` when it is able to.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retrieval import KnowledgeBase

NUM = r"(\d+(?:\.\d+)?)"
UNIT = r"(kg|kgs|kilos?|lb|lbs|pounds?)"


@dataclass
class Intent:
    name: str
    args: dict = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)


def _unit(u: str | None) -> str | None:
    if not u:
        return None
    return "lb" if u.lower().startswith(("lb", "pound")) else "kg"


def route(text: str, kb: KnowledgeBase) -> list[Intent]:
    t = text.lower()
    ex = kb.match_exercise_in(t)
    intents: list[Intent] = []

    sets_reps = re.search(rf"\b{NUM}\s*[x×]\s*{NUM}\b", t) or re.search(rf"\b{NUM}\s*sets? of\s*{NUM}\b", t)
    weight = re.search(rf"{NUM}\s*{UNIT}\b", t)

    # Logging: "log squat 3x5 100kg", "I did 3 sets of 8 bench at 80 kg"
    if re.search(r"\b(log|logged|record|track|i did|just did|did|hit|finished)\b", t) and sets_reps and ex:
        args = {"exercise": ex["id"], "sets": int(float(sets_reps.group(1))), "reps": int(float(sets_reps.group(2)))}
        if weight:
            args.update(weight=float(weight.group(1)), unit=_unit(weight.group(2)))
        intents.append(Intent("log_workout", args))
        return intents

    # 1RM estimate: "what's my 1rm if I did 100kg for 5", "estimate max 225 x 3"
    if re.search(r"\b(1\s?rm|one[- ]rep max|max)\b", t):
        m = re.search(rf"{NUM}\s*{UNIT}?\s*(?:for|x|×)\s*{NUM}\s*(?:reps?)?", t)
        if m:
            intents.append(Intent("one_rep_max", {"weight": float(m.group(1)), "reps": int(float(m.group(3))),
                                                  "unit": _unit(m.group(2))}))
            return intents

    if re.search(r"\b(pr|prs|personal (best|record)|best lift)\b", t) and ex:
        intents.append(Intent("personal_best", {"exercise": ex["id"]}))
        return intents

    if re.search(r"\b(history|what did i (do|lift|train)|show (me )?my (log|workouts?)|last workout|my progress)\b", t):
        days = re.search(r"\b(\d+)\s*days?\b", t)
        args = {"days": int(days.group(1)) if days else (7 if "week" in t else 30)}
        if ex:
            args["exercise"] = ex["id"]
        intents.append(Intent("workout_history", args))
        return intents

    if re.search(r"\b(maintenance|tdee|bmr|how many calories)\b", t):
        args, missing = {}, []
        w = re.search(rf"{NUM}\s*(kg|lb|lbs)\b", t)
        h = re.search(rf"{NUM}\s*cm\b", t)
        a = re.search(r"\b(\d{2})\s*(?:y/?o|years?(?: old)?|yrs?)\b", t) or re.search(r"\bage\s*(\d{2})\b", t)
        s = re.search(r"\b(male|female|man|woman|guy|girl)\b", t)
        if w:
            kg = float(w.group(1)) / 2.20462 if w.group(2).startswith("lb") else float(w.group(1))
            args["weight_kg"] = round(kg, 1)
        else:
            missing.append("weight")
        if h:
            args["height_cm"] = float(h.group(1))
        else:
            missing.append("height in cm")
        if a:
            args["age"] = int(a.group(1))
        else:
            missing.append("age")
        if s:
            args["sex"] = "female" if s.group(1) in ("female", "woman", "girl") else "male"
        else:
            missing.append("sex")
        for lvl, words in [("sedentary", "sedentary|desk job|no exercise"), ("light", "lightly active|1-2 days"),
                           ("active", "very active|6 days|twice a day"), ("moderate", "moderate|3-5 days")]:
            if re.search(words, t):
                args["activity"] = "very_active" if lvl == "active" and "twice" in t else lvl
                break
        intents.append(Intent("maintenance_calories", args, missing))
        return intents

    if ex and re.search(r"\b(how (do|to|should)|form|technique|cues?|tips?|what (does|muscles?)|works?|alternative|instead of|replace)\b", t):
        intents.append(Intent("exercise_info", {"name": ex["id"]}))

    return intents
