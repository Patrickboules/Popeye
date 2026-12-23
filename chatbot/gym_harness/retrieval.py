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
                        f"Level: {e['level']}. Cues: {e['cues']} Common mistakes: {e['mistakes']}")
                self.docs.append(Doc(e["id"], e["name"], text, "exercise", e))
        g_file = directory / "guides.json"
        if g_file.exists():
            for g in json.loads(g_file.read_text(encoding="utf-8")):
                self.docs.append(Doc(g["id"], g["title"], g["text"], "guide", g))
        self._names = {" ".join(tokenize(n.replace("-", " "))): e for e in self.exercises.values()
                       for n in (e["id"], e["name"], *e["aliases"])}
        p_file = directory / "plans.json"
        self.plans: list[dict] = json.loads(p_file.read_text(encoding="utf-8")) if p_file.exists() else []
        # The same exercises as POPEYE v2's training catalog knows them (free-exercise-db + Arabic glossary), by our id.
        c_file = directory / "popeye_catalog.json"
        self.catalog: dict[str, dict] = ({c["id"]: c for c in json.loads(c_file.read_text(encoding="utf-8"))}
                                         if c_file.exists() else {})
        self.k1, self.b = k1, b
        texts = []
        for d in self.docs:
            extra = " ".join(d.data.get("aliases", [])) + " " + d.title
            texts.append(tokenize(d.text + " " + extra + " " + extra))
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
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg))
            if s >= min_score:
                scored.append((self.docs[i], s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def find_exact(self, name: str) -> dict | None:
        """The exercise with this id, name or alias, in either language. Never guesses."""
        key = " ".join(tokenize(name.replace("-", " ")))
        return self._names.get(key) if key else None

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
        for e in self.exercises.values():
            for a in [e["name"].lower(), *[x.lower() for x in e["aliases"]]]:
                if re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", low) and len(a) > best_len:
                    best, best_len = e, len(a)
        return best
