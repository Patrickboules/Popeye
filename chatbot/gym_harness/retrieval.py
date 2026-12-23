"""Small BM25 retriever over the exercise and guide knowledge base (no dependencies)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .arabic import normalize

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
_TOKEN = re.compile(r"[a-z0-9]+|[\u0621-\u064A]+")
_STOP = set("a an the and or of to for in on with is are do does how what my i me it be can should much many need needs want get good best".split())
_STOP |= set("في من علي عن كم كام قد ايه ما هي هو هل كيف ازاي انا يوم كل بعد قبل مع او عايز محتاج احتاج اريد افضل احسن".split())


_GENERIC = {"exercise", "تمرين", "تمارين", "workout"}


# Arabic prefixes written as part of the word: and-with-the, with-the, for-the, and, with, for...
_PREFIXES = ("وبال", "ولل", "وال", "بال", "فال", "كال", "لل", "و", "ب", "ل", "ف")


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(normalize(text.lower())):
        if t in _STOP:
            continue
        if len(t) > 4 and t.startswith("ال"):
            t = t[2:]
        if t in _STOP:
            continue
        if len(t) > 4 and t.endswith("s"):
            t = t[:-1]
        out.append(t)
    return out


LIFTING = {"strength", "powerlifting"}
_KINDS = [  # (words in normalised text, categories)
    (r"stretch|flexib|mobility|foam roll|اطال[هة]|مرونه|تمدد", {"stretching"}), (r"cardio|كارديو|\baerobic", {"cardio"}),
    (r"plyo|jump(ing)? (exercise|training|drill)|تمارين (ال)?نط|explosive", {"plyometrics"}),
    (r"olympic|رفعات اوليمبيه", {"olympic weightlifting"}), (r"strongman|سترونج ?مان", {"strongman"}),
]


def kinds_in(text: str) -> set[str]:
    """Which exercise categories a request is about. Lifting, unless it names another kind."""
    t = normalize(text.lower())
    return next((kinds for rx, kinds in _KINDS if re.search(rx, t)), LIFTING)


def steps_of(e: dict, arabic: bool = False, limit: int = 1800) -> list[str]:
    """The exercise's steps, as many whole ones as fit in ``limit`` characters."""
    out, size = [], 0
    for s in (e["cues_ar"] if arabic else e["cues"]).split("\n"):
        size += len(s)
        if out and size > limit:
            break
        out.append(s)
    return out


# library muscle -> (name in Popeye's training data, group used by the checks)
_MUSCLES = {"front delts": "shoulders", "side delts": "shoulders", "rear delts": "shoulders", "upper back": "middle back",
            "upper chest": "chest", "abs": "abdominals", "core": "abdominals", "obliques": "abdominals", "brachialis": "biceps"}


def short_entry(e: dict, name: str = "") -> str:
    """One line in the format POPEYE was trained on: name, main muscle + helpers, equipment."""
    muscles = list(dict.fromkeys(_MUSCLES.get(m, m) for m in e["muscles"]))
    helpers = f" + {', '.join(muscles[1:])}" if muscles[1:] else ""
    kit = " or ".join(dict.fromkeys(s[0].replace(" machine", "") for s in e["setups"]))
    return f"- {name or e['name']}: {muscles[0]}{helpers} ({kit})"


@dataclass
class Doc:
    id: str
    title: str
    text: str
    kind: str
    data: dict


class KnowledgeBase:
    def __init__(self, directory: Path | str = KNOWLEDGE_DIR, k1: float = 1.5, b: float = 0.75):
        directory = Path(directory)
        self.exercises: dict[str, dict] = {}
        self.docs: list[Doc] = []
        ex_file = directory / "exercises.json"
        if ex_file.exists():
            for e in json.loads(ex_file.read_text(encoding="utf-8")):
                self.exercises[e["id"]] = e
                text = (f"{e['name']}. Works: {', '.join(e['muscles'])}. Equipment: {', '.join(e['equipment'])}. "
                        f"Level: {e['level']}. Cues: {' '.join(steps_of(e, limit=500))}"
                        + (f" Common mistakes: {e['mistakes']}" if e["mistakes"] else ""))
                self.docs.append(Doc(e["id"], e["name"], text, "exercise", e))
        g_file = directory / "guides.json"
        if g_file.exists():
            for g in json.loads(g_file.read_text(encoding="utf-8")):
                self.docs.append(Doc(g["id"], g["title"], g["text"], "guide", g))
        self._names: dict[str, dict] = {}
        self._exact: dict[str, dict] = {}
        for e in self.exercises.values():
            for n in (e["name"], e["id"], *e["aliases"]):
                self._exact.setdefault(n.lower(), e)
                self._names.setdefault(" ".join(tokenize(n.replace("-", " "))), e)
        self._aliases = [(n, e) for n, e in self._exact.items() if n != e["id"] or "-" not in n]
        p_file = directory / "plans.json"
        self.plans: list[dict] = json.loads(p_file.read_text(encoding="utf-8")) if p_file.exists() else []
        self.k1, self.b = k1, b
        texts = []
        for d in self.docs:
            extra = " ".join(d.data.get("aliases", [])) + " " + d.title
            # Exercises are found by name, muscle and equipment. Their long steps would hide the training notes.
            body = f"{' '.join(d.data['muscles'])} {' '.join(d.data['equipment'])} {d.data['level']}" if d.kind == "exercise" else d.text
            texts.append(tokenize(body + " " + extra + " " + extra))
        self._vocab = {t for text in texts for t in text}
        self._tf = [Counter(self._whole(t) for t in text) for text in texts]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / max(len(self._len), 1)
        df = Counter(t for tf in self._tf for t in tf)
        n = len(self.docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _whole(self, t: str) -> str:
        """Remove an Arabic prefix, but only when that leaves a word the notes use."""
        for p in _PREFIXES:
            rest = tokenize(t[len(p):]) if t.startswith(p) else []
            if rest and len(rest[0]) > 2 and rest[0] in self._vocab:
                return rest[0]
        return t

    def tokens(self, text: str) -> list[str]:
        return [self._whole(t) for t in tokenize(text)]

    def names_match(self, query: str, doc: Doc) -> bool:
        """Whether the query shares a word with the note's title or aliases, not only its text."""
        names = self.tokens(doc.title + " " + " ".join(doc.data.get("aliases", [])))
        return bool(set(self.tokens(query)) & set(names))

    def search(self, query: str, k: int = 3, min_score: float = 1.0) -> list[tuple[Doc, float]]:
        q = self.tokens(query)
        named = self._named_in(q)
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg))
            if self.docs[i].kind == "exercise":
                words = [t for t in dict.fromkeys(q) if t not in _GENERIC]
                if sum(t in tf for t in words) < min(2, len(words)) and self.docs[i].id not in named:
                    continue  # with this many names, one shared word means little ("skipping the gym")
                s *= 1.3 if self.docs[i].data["common"] else 1
            if s >= min_score:
                scored.append((self.docs[i], s))
        scored.sort(key=lambda x: (named.get(x[0].id, len(named)), -x[1]))
        return scored[:k]

    def _named_in(self, words: list[str]) -> dict[str, int]:
        """Exercises whose full name is in the query, longest name first, with their rank."""
        found = {}
        for n in range(min(8, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                e = self._names.get(" ".join(words[i:i + n]))
                if e:
                    found.setdefault(e["id"], len(found))
        return found

    def find_exact(self, name: str) -> dict | None:
        """The exercise with this id, name or alias, in either language. Never guesses."""
        key = " ".join(tokenize(name.replace("-", " ")))
        return self._exact.get(name.lower().strip()) or (self._names.get(key) if key else None)

    def find_exercise(self, name: str) -> dict | None:
        """Exact-ish lookup by id, name or alias, then fall back to search."""
        exact = self.find_exact(name)
        if exact:
            return exact
        hits = [d for d, _ in self.search(name, k=1) if d.kind == "exercise"]
        return hits[0].data if hits else None

    def match_exercise_in(self, text: str) -> dict | None:
        """Find the longest exercise alias that appears in free text."""
        low = f" {text.lower()} "
        best, best_len = None, 0
        for a, e in self._aliases:
            if len(a) > best_len and a in low and re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", low):
                best, best_len = e, len(a)
        return best
