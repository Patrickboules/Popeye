"""Builds ``knowledge/exercises.json`` from the free-exercise-db data.

Sources, all in ``knowledge/``:

- ``free_exercise_db.json``: the 897 English exercises (public domain, github.com/yuhonas/free-exercise-db).
- ``free_exercise_db_ar.json``: their Egyptian Arabic names and steps.
- ``common_exercises.json``: the popular ones in the order lists should show them, with everyday names and common mistakes.

Run it after changing one of them: ``python -m gym_harness.library_builder``
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .retrieval import KNOWLEDGE_DIR, tokenize


class LibraryBuilder:
    LEVELS = {"expert": "advanced"}
    MUSCLES = {"abdominals": "abs", "middle back": "upper back"}
    KIT = {"body only": "bodyweight", "cable": "cable machine", "kettlebells": "kettlebell", "e-z curl bar": "ez bar", "foam roll": "foam roller"}
    CATEGORY_PATTERN = {"stretching": "stretch", "cardio": "cardio", "plyometrics": "jump", "olympic weightlifting": "olympic", "strongman": "carry"}

    # The source leaves these without steps.
    MISSING_STEPS = {
        "Iron_Cross": ["Stand holding a light dumbbell in each hand with your arms straight out to your sides at shoulder height.",
                       "Squat down while you bring your straight arms together in front of you.",
                       "Stand back up as you open your arms out to the sides again."],
        "Side_Jackknife": ["Lie on your side with your legs straight and stacked, and put your top hand behind your head.",
                           "Lift your top leg and your torso together so your elbow and leg move toward each other, and squeeze your side.",
                           "Lower slowly, finish the reps, then switch sides."],
    }

    PATTERNS = [  # the first one that fits the name decides
        ("vertical pull", r"upright"), ("squat", r"front squat"), ("lunge", r"step-up"), ("olympic", r"get-up"), ("vertical push", r"handstand"),
        ("isolation", r"calf|wrist|finger|neck (exercise|resistance)|face pull|scapular|battling|pirate|backward walk|pinch|squeeze|pronation|supination|shrug|leg curls?|leg extension|hip adduction|thigh|hamstring curl"),
        ("isolation", r"(?<!leg )(?<!ball leg )\bcurls?$|curls? |\bcurl_|flye?s?\b|flyes|crossover|cross over|butterfly|lateral|raise|deltoid|pull apart|scaption|kickback|"
                      r"(tricep|triceps) (extension|pushdown|press to chin)|skull|pullover|straight-arm|iron cross|rotation|halo|around the worlds|power partials|"
                      r"tate press|car drivers|incline pushdown|hip flexion|hamstring slides|leg lift|towel|internal|external"),
        ("vertical pull", r"pulldown|pull-?ups?\b|chins?\b|chin-up|muscle up|rope climb|upright row|high pull$|gironda|london"),
        ("horizontal pull", r"\brows?\b|bench pull"),
        ("lunge", r"lunge|split squat|step[- ]ups?|single-leg|one leg|pistol"),
        ("olympic", r"clean|snatch|jerk|thruster|get-up"),
        ("hinge", r"deadlift|good morning|swing|rack pull|pull[- ]through|hip thrust|bridge|glute|hyperextension|hip extension|hip lift"),
        ("squat", r"squat|leg press|hack"),
        ("horizontal push", r"bench press|floor press|chest press|push-?ups?|pushups|svend|chain press|board press|pin press|jm press|decline press|smith press"),
    ]
    PATTERN_OF_MUSCLE = {"chest": "horizontal push", "triceps": "horizontal push", "shoulders": "vertical push", "lats": "vertical pull",
                         "middle back": "horizontal pull", "quadriceps": "squat", "hamstrings": "hinge", "glutes": "hinge", "lower back": "hinge"}

    REAR = r"rear|reverse fl|reverse machine fl|face pull|pull apart|back flyes|bent-over raise|external rotation"
    SIDE = r"lateral|side lat|upright|single dumbbell raise|deltoid raise|power partials|scaption|crucifix|iron cross|^dumbbell raise$"
    OBLIQUES = r"oblique|side bend|side bridge|twist|wood chop|windmill|heel touch|pallof|landmine 180|judo|side jackknife"
    PUSH = {"chest", "upper chest", "triceps", "front delts", "side delts"}
    LEGS = {"quadriceps", "hamstrings", "glutes", "calves", "abductors", "adductors", "lower back"}
    CORE = {"abs", "obliques", "neck"}
    ANTERIOR = {"quadriceps", "adductors"} | PUSH

    OTHER_KIT = [  # what "other" means, from the name and then the steps
        ("rings", r"\brings?\b"), ("bench", r"bench dip"), ("special equipment", r"harness neck|wrist roller"), ("sled", r"\bsled\b|prowler|drag"), ("trap bar", r"trap bar"), ("pull-up bar", r"pull-?ups?\b|chins?\b|chin-up|muscle up|london"),
        ("dip bars", r"\bdips?\b|parallel bar"), ("suspension straps", r"suspended|straps"), ("bands", r"\bbands?\b"),
        ("ab wheel", r"ab roller"), ("ropes", r"ropes?\b"), ("weight plate", r"\bplates?\b|svend"), ("box", r"\bbox|depth jump"), ("cones", r"cones?|hurdle|hop"),
        ("chains", r"chain"), ("machine", r"hyperextension"),
    ]
    STRENGTH = {"strength", "powerlifting"}

    def __init__(self, directory: Path | str = KNOWLEDGE_DIR):
        self.dir = Path(directory)
        self.source = self._read("free_exercise_db.json")
        self.arabic = self._read("free_exercise_db_ar.json")
        self.common = {c["id"]: c for c in self._read("common_exercises.json")}

    def _read(self, name: str):
        return json.loads((self.dir / name).read_text(encoding="utf-8"))

    @staticmethod
    def slug(source_id: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", source_id.lower()).strip("-")

    # ---- one exercise ----
    def _pattern(self, e: dict, name: str) -> str:
        if e["category"] in self.CATEGORY_PATTERN:
            return self.CATEGORY_PATTERN[e["category"]]
        muscle = e["primaryMuscles"][0]
        if muscle == "abdominals":
            return "core"
        for pattern, rx in self.PATTERNS:
            if re.search(rx, name):
                return pattern
        return "isolation" if e["mechanic"] == "isolation" else self.PATTERN_OF_MUSCLE.get(muscle, "isolation")

    def _shoulder(self, name: str) -> str:
        return "rear delts" if re.search(self.REAR, name) else "side delts" if re.search(self.SIDE, name) else "front delts"

    def _muscles(self, e: dict, name: str) -> list[str]:
        main = e["primaryMuscles"][0]
        out = []
        for m in e["primaryMuscles"] + e["secondaryMuscles"]:
            if m == "shoulders":
                m = self._shoulder(name) if main == "shoulders" else "rear delts" if main in ("middle back", "lats") else \
                    "side delts" if main == "traps" else "front delts"
            elif m == main == "chest" and "incline" in name and "push-up" not in name:
                out.append("upper chest")
            elif m == main == "abdominals" and re.search(self.OBLIQUES, name):
                out.append("obliques")
            out.append(self.MUSCLES.get(m, m))
        return list(dict.fromkeys(out))

    def _setup(self, e: dict, name: str, steps: str) -> list[str]:
        kit = self.KIT.get(e["equipment"], e["equipment"])
        if kit in ("other", None):
            texts = (name, steps) if e["category"] in self.STRENGTH else (name,)
            kit = next((k for text in texts for k, rx in self.OTHER_KIT if re.search(rx, text)), "special equipment")
        if kit == "bodyweight" and e["category"] != "stretching":
            if re.search(r"pull-?ups?\b|chins?\b(?! crunch)|chin-up|hanging|wind sprints", name):
                return ["pull-up bar"]
            if re.search(r"^dips", name):
                return ["dip bars"]
            if re.search(r"manual|glute[- ]ham", name):
                return ["bodyweight", "partner"]
            if name == "crunches":
                return ["bodyweight"]  # the bench in its steps is optional
            if name.startswith("incline push-up"):
                return ["bodyweight", "bench"]
        out = [kit]
        lifting = e["category"] in self.STRENGTH
        if lifting and kit in ("dumbbell", "barbell", "kettlebell", "ez bar", "bodyweight", "weight plate") and \
                re.search(r"(?<!floor )\bbench\b(?! press)(?!-press)|bench press|bench-press|preacher", name + " " + steps) and not re.search(r"floor press", name):
            out.append("bench")
        if kit == "barbell" and lifting and (re.search(r"\brack\b", steps) or "bench press" in name) and "floor press" not in name:
            out.append("rack")
        return out

    def _entry(self, e: dict) -> dict:
        name = re.sub(r"[_ ]+", " ", e["name"]).lower()
        steps = [re.sub(r"\s+", " ", s).strip() for s in e["instructions"] or self.MISSING_STEPS[e["id"]] if s.strip()]
        common, arabic = self.common.get(e["id"], {}), self.arabic[e["id"]]
        muscles = self._muscles(e, name)
        setups = common.get("setups") or [self._setup(e, name, " ".join(steps).lower())]
        main = muscles[0]
        ppl = "legs" if main in self.LEGS else "core" if main in self.CORE else "push" if main in self.PUSH else "pull"
        side = "core" if ppl == "core" else "anterior" if main in self.ANTERIOR else "posterior"
        return {"id": self.slug(e["id"]), "name": e["name"], "aliases": [*common.get("aliases", []), arabic["name"]], "muscles": muscles,
                "equipment": list(dict.fromkeys(x for s in setups for x in s)), "level": self.LEVELS.get(e["level"], e["level"]),
                "cues": "\n".join(steps), "cues_ar": "\n".join(arabic["steps"]), "mistakes": common.get("mistakes", ""),
                "alternatives": [], "pattern": self._pattern(e, name), "ppl": ppl, "side": side, "setups": setups, "category": e["category"],
                "common": e["id"] in self.common}

    # ---- the whole library ----
    def _alternatives(self, e: dict, library: list[dict]) -> list[str]:
        """Three exercises for the same muscle: the same movement first, then other equipment, then the common ones."""
        near = [x for x in library if x is not e and x["muscles"][0] == e["muscles"][0]
                and (x["category"] in self.STRENGTH if e["category"] in self.STRENGTH else x["category"] == e["category"])]
        near = near or [x for x in library if x is not e and x["muscles"][0] == e["muscles"][0]] or \
            [x for x in library if x is not e and x["category"] == e["category"]]
        near.sort(key=lambda x: (x["pattern"] != e["pattern"], x["equipment"][0] == e["equipment"][0], x["_rank"]))
        return [x["id"] for x in near[:3]]

    def build(self) -> list[dict]:
        order = {c: i for i, c in enumerate(self.common)}
        kinds = ["strength", "powerlifting", "plyometrics", "olympic weightlifting", "strongman", "cardio", "stretching"]
        ranked = sorted(self.source, key=lambda e: (order.get(e["id"], len(order)), kinds.index(e["category"]),
                                                    self.LEVELS.get(e["level"], e["level"]) == "advanced", e["name"].lower()))
        library = [self._entry(e) for e in ranked]
        taken: dict[str, str] = {}
        for e in library:  # names and ids belong to their own exercise first
            for n in (e["name"], e["id"].replace("-", " ")):
                taken.setdefault(" ".join(tokenize(n)), e["id"])
        for i, e in enumerate(library):
            e["_rank"] = i
            seen, kept = {e["name"].lower()}, []
            for a in e["aliases"]:
                if taken.setdefault(" ".join(tokenize(a)), e["id"]) == e["id"] and a.lower() not in seen:
                    kept.append(a)
                    seen.add(a.lower())
            e["aliases"] = kept
        for e in library:
            e["alternatives"] = self._alternatives(e, library)
        for e in library:
            del e["_rank"]
        return library

    def save(self) -> Path:
        path = self.dir / "exercises.json"
        rows = ",\n".join(" " + json.dumps(e, ensure_ascii=False) for e in self.build())
        path.write_text(f"[\n{rows}\n]\n", encoding="utf-8")
        return path


if __name__ == "__main__":
    print("Wrote", LibraryBuilder().save())
