"""Small BM25 retriever over the exercise and guide knowledge base (no dependencies)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the and or of to for in on with is are do does how what my i me it be can should much many need needs want get good best".split())


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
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
        self.k1, self.b = k1, b
        self._tf = []
        for d in self.docs:
            extra = " ".join(d.data.get("aliases", [])) + " " + d.title
            self._tf.append(Counter(tokenize(d.text + " " + extra + " " + extra)))
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / max(len(self._len), 1)
        df = Counter(t for tf in self._tf for t in tf)
        n = len(self.docs)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 3, min_score: float = 1.0) -> list[tuple[Doc, float]]:
        q = tokenize(query)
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

    def find_exercise(self, name: str) -> dict | None:
        """Exact-ish lookup by id, name or alias, then fall back to search."""
        key = name.lower().strip()
        for e in self.exercises.values():
            if key in (e["id"], e["name"].lower(), *[a.lower() for a in e["aliases"]]):
                return e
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
