"""SFT dataset: gym and exercise conversations in English and Egyptian Arabic (code-switched).

Two sources feed it:
    free-exercise-db        github.com/yuhonas/free-exercise-db (Unlicense), 873 structured exercises,
                            of which only the ~250 popular, effective ones (ExerciseCatalog.POPULAR) are used
    fitness-question-answers huggingface.co/datasets/its-myrto/fitness-question-answers, 965 Q&A rows

The set is built in three steps. Steps 1 and 3 are this file; step 2 is done by an LLM
following ``sft_generation_guide.md`` (one generated file per seed batch):

    1. prepare   download + clean both sources, plan ~5K seeds, write them in batches
                 to ``data/sft/seeds/batch_XXX.jsonl``
    2. generate  for every seed write {"seed_id", "user", "assistant"} lines to
                 ``data/sft/generated/batch_XXX.jsonl``
    3. assemble  validate the generated lines (language, dialect, length, duplicates),
                 split 90/10 by group and write ``data/sft/{train,val}.jsonl`` + ``stats.json``
    4. context   add the facts each answer was written from to the published train/validation/test split,
                 for training the model to answer from retrieved context (``data/sft/context/``)

Each seed is in exactly one language (en / arz). Egyptian Arabic seeds are split between two
styles: ``arabic_only`` (no Latin letters, gym terms written in Arabic script) and
``code_switched`` (gym terms such as exercise names, sets and reps kept in English).

Tasks and their share of the ~4,600 seeds (SeedPlanner.TASK_SHARES):
    30%  core   how_to           one popular exercise: how to do it (every exercise), fixing its form, its variations
    17%  core   target_muscle    how to target a specific muscle (finer than the database's 17 groups)
    17%  core   pairing          supersets, pre-exhaust, muscle days, weekly splits, exercise order
    16%  core   muscles_worked   what one exercise works / needs / suits / can be swapped for
    20%  small  general_qa       training questions from fitness-qa, rewritten (gym first, little cardio, no nutrition)

Classes:
    SFTSourceDownloader   fetches the two raw sources into data/raw/sft/
    ExerciseCatalog       loads and cleans free-exercise-db
    FitnessQACleaner      loads, filters and topic-tags fitness-qa
    SeedPlanner           turns both into seeds with their context
    SFTDatasetAssembler   validates generated lines and writes the final splits
    SFTContextAdder       adds each example's source facts as a ``context`` field
    SFTDatasetBuilder     runs prepare / assemble / context

Usage (from Popeye/):
    uv run --project .. python -m src.popeye.data.sft_dataset_builder prepare
    uv run --project .. python -m src.popeye.data.sft_dataset_builder assemble
    uv run --project .. python -m src.popeye.data.sft_dataset_builder context
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from ..tokenization.bilingual_tokenizer import BilingualTokenizer


class SFTSourceDownloader:
    """Downloads free-exercise-db's combined JSON and the fitness-qa CSV once."""

    EXERCISES_URL = "https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/dist/exercises.json"
    QA_REPO = "its-myrto/fitness-question-answers"
    QA_FILE = "conversational_dataset.csv"

    def __init__(self, raw_dir: Path) -> None:
        self.raw_dir = raw_dir
        self.exercises_path = raw_dir / "exercises.json"
        self.qa_path = raw_dir / self.QA_FILE

    def run(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        if not self.exercises_path.exists():
            urllib.request.urlretrieve(self.EXERCISES_URL, self.exercises_path)
        if not self.qa_path.exists():
            hf_hub_download(self.QA_REPO, self.QA_FILE, repo_type="dataset", local_dir=self.raw_dir)


class ExerciseCatalog:
    """The popular exercises of free-exercise-db, with the defects found in the dataset review fixed."""

    TYPOS = {
        "acclerate": "accelerate", "kettlebll": "kettlebell", "ketttlebells": "kettlebells",
        "postion": "position", "foward": "forward", "initate": "initiate", "throught": "throughout",
        "througout": "throughout", "exerise": "exercise", "parner": "partner", "dumbell": "dumbbell",
        "guage": "gauge", "medine": "medicine", "yourshoulder": "your shoulder",
    }
    # the well-known, effective exercises people actually do in a gym or at home; everything else is left out
    POPULAR = {
        # abs / core
        "Ab Roller", "Barbell Ab Rollout - On Knees", "Cable Crunch", "Crunches", "Dead Bug", "Decline Crunch",
        "Hanging Leg Raise", "Plank", "Reverse Crunch", "Russian Twist", "Sit-Up", "Oblique Crunches - On The Floor",
        "Pallof Press", "Standing Cable Wood Chop", "Flat Bench Lying Leg Raise", "Ab Crunch Machine",
        "Dumbbell Side Bend", "Bent-Knee Hip Raise", "Knee/Hip Raise On Parallel Bars", "Weighted Crunches",
        "Mountain Climbers",
        # inner / outer thigh
        "Thigh Abductor", "Thigh Adductor", "Monster Walk", "Band Hip Adductions",
        # biceps
        "Barbell Curl", "Dumbbell Bicep Curl", "Dumbbell Alternate Bicep Curl", "Hammer Curls", "Alternate Hammer Curl",
        "Cable Hammer Curls - Rope Attachment", "Concentration Curls", "EZ-Bar Curl", "Incline Dumbbell Curl",
        "Preacher Curl", "Machine Preacher Curls", "Cable Preacher Curl", "Spider Curl", "Standing Biceps Cable Curl",
        "Reverse Barbell Curl", "Zottman Curl", "Overhead Cable Curl", "Drag Curl", "Machine Bicep Curl",
        # calves
        "Standing Calf Raises", "Seated Calf Raise", "Calf Press On The Leg Press Machine", "Smith Machine Calf Raise",
        "Standing Dumbbell Calf Raise", "Donkey Calf Raises", "Calf Raises - With Bands", "Dumbbell Seated One-Leg Calf Raise",
        # chest
        "Barbell Bench Press - Medium Grip", "Barbell Incline Bench Press - Medium Grip", "Decline Barbell Bench Press",
        "Dumbbell Bench Press", "Incline Dumbbell Press", "Decline Dumbbell Bench Press", "Dumbbell Flyes",
        "Incline Dumbbell Flyes", "Cable Crossover", "Low Cable Crossover", "Butterfly", "Machine Bench Press",
        "Leverage Chest Press", "Leverage Incline Chest Press", "Smith Machine Bench Press", "Smith Machine Incline Bench Press",
        "Dips - Chest Version", "Pushups", "Push-Up Wide", "Push-Ups With Feet Elevated", "Incline Push-Up", "Decline Push-Up",
        "Bench Press - With Bands", "Cross Over - With Bands", "Incline Cable Flye", "Flat Bench Cable Flyes",
        "Straight-Arm Dumbbell Pullover", "Svend Press", "Cable Chest Press", "Standing Cable Chest Press",
        # forearms / grip
        "Palms-Up Barbell Wrist Curl Over A Bench", "Palms-Down Wrist Curl Over A Bench", "Seated Dumbbell Palms-Up Wrist Curl",
        "Wrist Roller", "Plate Pinch", "Farmer's Walk",
        # glutes
        "Barbell Hip Thrust", "Barbell Glute Bridge", "Butt Lift (Bridge)", "Single Leg Glute Bridge", "Glute Kickback",
        "One-Legged Cable Kickback", "Pull Through", "Hip Lift with Band", "Step-up with Knee Raise",
        # hamstrings
        "Romanian Deadlift", "Stiff-Legged Barbell Deadlift", "Stiff-Legged Dumbbell Deadlift", "Lying Leg Curls",
        "Seated Leg Curl", "Standing Leg Curl", "Good Morning", "Glute Ham Raise", "Natural Glute Ham Raise", "Sumo Deadlift",
        "Kettlebell One-Legged Deadlift", "Ball Leg Curl", "Seated Band Hamstring Curl", "Power Clean", "Front Box Jump",
        "Reverse Hyperextension", "Band Good Morning",
        # lats
        "Pullups", "Chin-Up", "Wide-Grip Lat Pulldown", "Close-Grip Front Lat Pulldown", "V-Bar Pulldown",
        "Underhand Cable Pulldowns", "One Arm Lat Pulldown", "Straight-Arm Pulldown", "Rope Straight-Arm Pulldown",
        "Band Assisted Pull-Up", "Weighted Pull Ups", "Bent-Arm Barbell Pullover", "Muscle Up",
        # lower back
        "Barbell Deadlift", "Hyperextensions (Back Extensions)", "Rack Pulls", "Deficit Deadlift",
        "Hyperextensions With No Hyperextension Bench", "Superman",
        # middle back
        "Bent Over Barbell Row", "Bent Over Two-Dumbbell Row", "One-Arm Dumbbell Row", "Seated Cable Rows",
        "T-Bar Row with Handle", "Lying T-Bar Row", "Inverted Row", "Dumbbell Incline Row", "Reverse Grip Bent-Over Rows",
        "Seated One-arm Cable Pulley Rows", "Leverage High Row", "Smith Machine Bent Over Row", "Alternating Renegade Row",
        "One-Arm Kettlebell Row", "Suspended Row",
        # neck
        "Isometric Neck Exercise - Front And Back", "Isometric Neck Exercise - Sides",
        "Lying Face Down Plate Neck Resistance", "Lying Face Up Plate Neck Resistance",
        # quads / legs
        "Barbell Squat", "Barbell Full Squat", "Front Barbell Squat", "Goblet Squat", "Bodyweight Squat", "Dumbbell Squat",
        "Leg Press", "Hack Squat", "Barbell Hack Squat", "Leg Extensions", "Barbell Lunge", "Dumbbell Lunges",
        "Barbell Walking Lunge", "Bodyweight Walking Lunge", "Dumbbell Rear Lunge", "Split Squat with Dumbbells",
        "Dumbbell Step Ups", "Barbell Step Ups", "Smith Machine Squat", "Box Squat", "Trap Bar Deadlift",
        "Freehand Jump Squat", "Squats - With Bands", "Weighted Sissy Squat", "Kettlebell Pistol Squat",
        "Front Squats With Two Kettlebells", "Wide Stance Barbell Squat", "Zercher Squats", "Narrow Stance Leg Press",
        "Chair Squat",
        # shoulders
        "Barbell Shoulder Press", "Standing Military Press", "Seated Barbell Military Press", "Dumbbell Shoulder Press",
        "Seated Dumbbell Press", "Standing Dumbbell Press", "Arnold Dumbbell Press", "Machine Shoulder (Military) Press",
        "Smith Machine Overhead Shoulder Press", "Side Lateral Raise", "Seated Side Lateral Raise", "Cable Seated Lateral Raise",
        "One-Arm Side Laterals", "Lateral Raise - With Bands", "Front Dumbbell Raise", "Front Plate Raise", "Front Cable Raise",
        "Reverse Flyes", "Reverse Machine Flyes", "Seated Bent-Over Rear Delt Raise", "Cable Rear Delt Fly", "Face Pull",
        "Band Pull Apart", "Back Flyes - With Bands", "Upright Barbell Row", "Shoulder Press - With Bands",
        "Handstand Push-Ups", "External Rotation with Band", "External Rotation with Cable",
        "Kettlebell Turkish Get-Up (Squat style)", "Clean and Press", "Battling Ropes", "Kettlebell Thruster",
        "Two-Arm Kettlebell Military Press", "Leverage Shoulder Press",
        # traps
        "Barbell Shrug", "Dumbbell Shrug", "Cable Shrugs", "Standing Dumbbell Upright Row", "Upright Cable Row",
        "Upright Row - With Bands", "Kettlebell Sumo High Pull", "Scapular Pull-Up",
        # triceps
        "Triceps Pushdown", "Triceps Pushdown - Rope Attachment", "Triceps Pushdown - V-Bar Attachment",
        "Reverse Grip Triceps Pushdown", "Cable Rope Overhead Triceps Extension", "Triceps Overhead Extension with Rope",
        "EZ-Bar Skullcrusher", "Lying Triceps Press", "Close-Grip Barbell Bench Press", "Dips - Triceps Version",
        "Bench Dips", "Weighted Bench Dip", "Dip Machine", "Tricep Dumbbell Kickback", "Standing Dumbbell Triceps Extension",
        "Seated Triceps Press", "Push-Ups - Close Triceps Position", "Machine Triceps Extension",
        "Cable One Arm Tricep Extension", "Band Skull Crusher", "Close-Grip Dumbbell Press", "JM Press", "Parallel Bar Dip",
        "Lying Dumbbell Tricep Extension", "Standing Towel Triceps Extension",
        # conditioning
        "Sled Push",
    }

    TYPO_RE = re.compile(r"\b(" + "|".join(TYPOS) + r")\b", re.IGNORECASE)
    HTML_DEBRIS_RE = re.compile(r"\s*\w*>\s*$")
    TRAILING_STRAY_RE = re.compile(r"([.!?])[a-z]$")
    DANGLING_TIP_RE = re.compile(r"\s*Tips?:\s*$")
    MISSING_SPACE_RE = re.compile(r"(?<=[a-z])\.(?=[A-Z])")

    def __init__(self, path: Path) -> None:
        self.exercises = [self._clean(e) for e in json.loads(path.read_text())]
        self.exercises = [e for e in self.exercises if e["instructions"] and e["name"] in self.POPULAR]
        unknown = self.POPULAR - {e["name"] for e in self.exercises}
        if unknown:
            raise ValueError(f"POPULAR names not in the database (or without instructions): {sorted(unknown)}")

    def _clean(self, exercise: dict) -> dict:
        e = dict(exercise)
        e["instructions"] = [s for s in (self._clean_step(s) for s in e["instructions"]) if s]
        e["secondaryMuscles"] = [m for m in e["secondaryMuscles"] if m not in e["primaryMuscles"]]
        return e

    def _clean_step(self, step: str) -> str:
        step = self.HTML_DEBRIS_RE.sub("", step.strip())
        step = self.DANGLING_TIP_RE.sub("", step)
        step = self.TRAILING_STRAY_RE.sub(r"\1", step)
        step = self.MISSING_SPACE_RE.sub(". ", step)
        return self.TYPO_RE.sub(lambda m: self.TYPOS[m.group(1).lower()], step).strip()

    def find(self, muscles: list[str] | None = None, equipment: set[str | None] | None = None,
             level: str | None = None, mechanic: str | None = None, force: str | None = None,
             include_secondary: bool = False) -> list[dict]:
        """Exercises matching every given filter; ``level`` keeps that level and the ones below it."""
        levels = ["beginner", "intermediate", "expert"]
        found = []
        for e in self.exercises:
            worked = e["primaryMuscles"] + (e["secondaryMuscles"] if include_secondary else [])
            if muscles and not set(muscles) & set(worked):
                continue
            if equipment is not None and e["equipment"] not in equipment:
                continue
            if level and levels.index(e["level"]) > levels.index(level):
                continue
            if mechanic and e["mechanic"] != mechanic:
                continue
            if force and e["force"] != force:
                continue
            found.append(e)
        return found

    @staticmethod
    def summary(e: dict) -> dict:
        """The short form of an exercise given as a candidate in planning seeds."""
        return {k: e[k] for k in ("name", "equipment", "level", "mechanic", "force", "primaryMuscles", "secondaryMuscles", "category")}


class FitnessQACleaner:
    """fitness-qa rows worth rewriting, tagged by topic, with nutrition left out."""

    # row ids (the CSV's own index) flagged in the review: mismatched, truncated, stub or wrong answers
    BAD_ROWS = {152, 542, 622, 625, 272, 807, 115, 652, 672, 684, 127, 276, 670, 249, 250}
    MIN_ANSWER_CHARS = 40

    TOPICS = {
        "strength": r"\b(?:strength|weight ?lift|lifting|weights|muscle|squat|deadlift|bench|press|dumbbell|barbell|reps?|sets?|resistance|gym|progressive)",
        "recovery": r"\b(?:recover|rest|sleep|sore|injur|pain|warm|cool|overtrain)",
        "routine": r"\b(?:motivat|routine|schedule|habit|consisten|start|beginner|how often|how long|plateau|workout|split)",
        "flexibility": r"\b(?:stretch|flexib|yoga|pilates|mobility)",
        "core": r"\b(?:core|abs|abdominal|plank|crunch)",
        "cardio": r"\b(?:cardio|run|jog|walk|swim|cycl|bike|aerobic|hiit|interval|heart rate|treadmill)",
        "weight_loss": r"\b(?:lose weight|weight loss|burn|belly|fat)",
        "special_population": r"\b(?:pregnan|older|senior|elderly|diabet|heart disease|arthritis|asthma|child|kid|teen)",
        "nutrition": r"\b(?:diet|nutri|eat|food|protein|carb|calori|meal|supplement|vitamin|drink|water|hydrat|sugar|snack)",
    }
    # the most rows each topic may contribute, in priority order (a row counts for its first topic)
    QUOTAS = {"strength": 170, "routine": 120, "recovery": 71, "core": 17, "flexibility": 25,
              "general": 40, "cardio": 10, "weight_loss": 5, "special_population": 2}

    def __init__(self, path: Path) -> None:
        df = pd.read_csv(path).rename(columns={"Unnamed: 0": "row", "Question": "question", "Answer": "answer"})
        self.rows = self._filter(df)

    def _filter(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df[~df["row"].isin(self.BAD_ROWS)]
        df = df[df["answer"].str.len() >= self.MIN_ANSWER_CHARS]
        df = df[df["answer"].str.strip().str[-1].isin(list(".!?)"))]
        key = df["question"].str.lower().str.replace(r"[^a-z ]", "", regex=True).str.split().str.join(" ")
        df = df.assign(_len=df["answer"].str.len(), _key=key).sort_values("_len", ascending=False)
        df = df.drop_duplicates("_key").drop(columns=["_len", "_key"]).sort_values("row")
        df = df.assign(topic=df["question"].str.lower().map(self._topic))
        return df[df["topic"] != "nutrition"].reset_index(drop=True)

    def _topic(self, question: str) -> str:
        for topic, pattern in self.TOPICS.items():
            if re.search(pattern, question):
                return topic
        return "general"

    def sample(self, rng: random.Random, n: int) -> pd.DataFrame:
        """``n`` rows, taking each topic up to its quota in priority order."""
        picked, left = [], n
        for topic, quota in self.QUOTAS.items():
            rows = self.rows[self.rows["topic"] == topic]
            take = min(quota, len(rows), left)
            picked.append(rows.sample(take, random_state=rng.randrange(2**31)))
            left -= take
        return pd.concat(picked).sort_values("row").reset_index(drop=True)


@dataclass
class Seed:
    seed_id: str
    partition: str      # core / small
    task: str           # how_to, target_muscle, pairing, muscles_worked, general_qa
    language: str       # en / arz
    style: str          # english, arabic_only or code_switched
    group: str          # split key: seeds sharing it land in the same split
    brief: str          # what the user should ask, in one line, for the generator
    context: dict = field(default_factory=dict)


class SeedPlanner:
    """Plans ~4.6K seeds, half English and half Egyptian Arabic, split across tasks by TASK_SHARES."""

    LANGUAGES = ("en", "arz")
    ARABIC_STYLES = ("arabic_only", "code_switched")
    TOTAL_SEEDS = 4600
    TASK_SHARES = {"how_to": 0.30, "target_muscle": 0.17, "pairing": 0.17, "muscles_worked": 0.16, "general_qa": 0.20}
    MAX_CANDIDATES = 24
    # a muscle day or split may lack these groups for the chosen equipment; every other group needs an exercise
    OPTIONAL_GROUPS = {"traps", "forearms", "calves", "adductors", "abductors", "lower back", "neck"}
    SPLIT_GROUPS = ["chest", "lats", "middle back", "shoulders", "quadriceps", "hamstrings", "glutes",
                    "biceps", "triceps", "abdominals", "calves", "lower back"]

    # finer targets than the database, each mapped to the database groups to draw exercises from
    MUSCLE_TARGETS = {
        "upper chest (clavicular pecs)": ["chest"], "mid chest": ["chest"], "lower chest": ["chest"],
        "front delts": ["shoulders"], "side delts": ["shoulders"], "rear delts": ["shoulders", "middle back"],
        "rotator cuff": ["shoulders"],
        "biceps long head": ["biceps"], "biceps short head": ["biceps"], "brachialis": ["biceps", "forearms"],
        "triceps long head": ["triceps"], "triceps lateral head": ["triceps"], "triceps medial head": ["triceps"],
        "forearm flexors and grip": ["forearms"], "forearm extensors": ["forearms"],
        "lats (back width)": ["lats"], "lower lats": ["lats"], "rhomboids and mid back thickness": ["middle back"],
        "upper traps": ["traps"], "mid and lower traps": ["middle back", "traps"],
        "spinal erectors (lower back)": ["lower back"],
        "upper abs": ["abdominals"], "lower abs": ["abdominals"], "obliques": ["abdominals"],
        "deep core (transverse abdominis)": ["abdominals"],
        "glute max": ["glutes"], "glutes": ["glutes", "abductors"], "hip flexors": ["quadriceps", "abdominals"],
        "quads overall": ["quadriceps"], "VMO (inner quad, teardrop)": ["quadriceps"],
        "outer quad (vastus lateralis)": ["quadriceps"],
        "hamstrings with hip hinges": ["hamstrings"], "hamstrings with knee curls": ["hamstrings"],
        "adductors (inner thigh)": ["adductors"], "abductors (outer hip)": ["abductors", "glutes"],
        "gastrocnemius (upper calf)": ["calves"], "soleus (lower calf)": ["calves"], "neck": ["neck"],
    }
    MUSCLE_ANGLES = [
        "best exercises to build it", "it is lagging behind, how to bring it up", "how to feel it working (mind-muscle connection)",
        "how to train it for strength", "how many sets and reps per week for it", "a short routine just for it",
        "why an exercise is not hitting it and how to fix that", "how to train it with limited time",
    ]
    EQUIPMENT_SETTINGS = {
        "full gym": None,
        "dumbbells only": {"dumbbell", "body only"},
        "barbell and a bench": {"barbell", "body only"},
        "cables and machines": {"cable", "machine"},
        "at home with no equipment": {"body only"},
        "at home with resistance bands": {"bands", "body only"},
        "kettlebells only": {"kettlebells", "body only"},
    }
    LEVELS = ["beginner", "intermediate", "expert"]

    ANTAGONIST_PAIRS = [
        (["chest"], ["lats", "middle back"]), (["biceps"], ["triceps"]), (["quadriceps"], ["hamstrings"]),
        (["shoulders"], ["lats"]), (["abdominals"], ["lower back"]), (["chest"], ["middle back"]),
    ]
    MUSCLE_DAYS = {
        "chest day": ["chest"], "back day": ["lats", "middle back", "lower back", "traps"],
        "leg day": ["quadriceps", "hamstrings", "glutes", "calves"], "shoulder day": ["shoulders", "traps"],
        "arm day": ["biceps", "triceps", "forearms"], "chest and triceps": ["chest", "triceps"],
        "back and biceps": ["lats", "middle back", "biceps"], "shoulders and abs": ["shoulders", "abdominals"],
        "glutes and hamstrings": ["glutes", "hamstrings"], "quad-focused leg day": ["quadriceps", "calves"],
        "push day": ["chest", "shoulders", "triceps"], "pull day": ["lats", "middle back", "biceps", "traps"],
        "upper body day": ["chest", "lats", "middle back", "shoulders", "biceps", "triceps"],
        "lower body day": ["quadriceps", "hamstrings", "glutes", "calves", "adductors"],
        "full body day": ["chest", "lats", "quadriceps", "hamstrings", "shoulders", "abdominals"],
    }
    SPLITS = [
        "full body, 2 days a week", "full body, 3 days a week", "upper/lower, 4 days a week",
        "push/pull/legs, 3 days a week", "push/pull/legs, 6 days a week", "bro split (one muscle group a day), 5 days a week",
        "upper/lower + full body, 3 days a week", "Arnold split (chest+back, shoulders+arms, legs), 6 days a week",
        "push/pull/legs + upper/lower, 5 days a week",
    ]
    GOALS = ["muscle size (hypertrophy)", "strength", "general fitness and looking athletic"]
    SAME_DAY_PAIRS = [
        ("chest", "back"), ("chest", "triceps"), ("back", "biceps"), ("shoulders", "legs"), ("legs", "abs"),
        ("chest", "shoulders"), ("biceps", "triceps"), ("glutes", "back"), ("chest", "biceps"), ("legs", "back"),
    ]
    # pairing tasks and their share of the pairing quota
    PAIRING_TASKS = {"superset_antagonist": 0.17, "pre_exhaust": 0.10, "muscle_day": 0.30, "weekly_split": 0.20,
                     "exercise_order": 0.13, "same_day_question": 0.10}

    def __init__(self, catalog: ExerciseCatalog, qa: FitnessQACleaner, seed: int = 0) -> None:
        self.catalog = catalog
        self.qa = qa
        self.rng = random.Random(seed)
        self._language_turn = 0

    def plan(self) -> list[Seed]:
        seeds = self.how_to() + self.target_muscle() + self.pairing() + self.muscles_worked() + self.general_qa()
        self._enforce_equipment(seeds)
        self._assign_styles(seeds)
        self.rng.shuffle(seeds)
        return seeds

    def _assign_styles(self, seeds: list[Seed]) -> None:
        """English seeds are ``english``; Egyptian ones alternate arabic_only / code_switched within each task."""
        turns: Counter = Counter()
        for s in seeds:
            if s.language == "en":
                s.style = "english"
            else:
                turns[s.task] += 1
                s.style = self.ARABIC_STYLES[turns[s.task] % 2]

    def _enforce_equipment(self, seeds: list[Seed]) -> None:
        """At least half of a seed's candidates must use the equipment its setting names.

        Bodyweight always counts as available, so "kettlebells only" could end up with only bodyweight moves.
        Failing seeds swap bodyweight candidates for exercises with the named equipment from the same muscle
        groups. Each seed uses its own random generator, so fixing one leaves every other seed unchanged.
        """
        for seed in seeds:
            named = (self.EQUIPMENT_SETTINGS.get(seed.context.get("setting")) or set()) - {"body only"}
            candidates = seed.context.get("candidates")
            if not named or not candidates:
                continue
            with_named = [c for c in candidates if c["equipment"] in named]
            if 2 * len(with_named) >= len(candidates):
                continue
            rng = random.Random(seed.seed_id)
            groups = sorted({m for c in candidates for m in c["primaryMuscles"]})
            have = {c["name"] for c in with_named}
            pool = [e for e in self.catalog.find(groups, named, seed.context.get("level")) if e["name"] not in have]
            added = rng.sample(pool, min(len(pool), max(0, len(candidates) // 2 + 1 - len(with_named))))
            with_named += [ExerciseCatalog.summary(e) for e in added]
            others = [c for c in candidates if c["equipment"] not in named]
            seed.context["candidates"] = with_named + others[:len(with_named)]

    def _quota(self, task: str) -> int:
        return round(self.TOTAL_SEEDS * self.TASK_SHARES[task])

    def _next_language(self) -> str:
        self._language_turn += 1
        return self.LANGUAGES[self._language_turn % 2]

    def _candidates(self, exercises: list[dict]) -> list[dict]:
        if len(exercises) > self.MAX_CANDIDATES:
            exercises = self.rng.sample(exercises, self.MAX_CANDIDATES)
        return [ExerciseCatalog.summary(e) for e in exercises]

    def _candidates_by_group(self, groups: list[str], equipment: set | None, level: str | None) -> list[dict] | None:
        """A few exercises for every muscle group, so no group the seed asks about is left without one.

        Returns None when a required group (not in OPTIONAL_GROUPS) has no exercise for this equipment and level.
        """
        per_group = max(3, self.MAX_CANDIDATES // len(groups))
        picked: dict[str, dict] = {}
        for group in groups:
            found = [e for e in self.catalog.find([group], equipment, level) if e["id"] not in picked]
            if not found and group not in self.OPTIONAL_GROUPS:
                return None
            for e in self.rng.sample(found, min(per_group, len(found))):
                picked[e["id"]] = e
        return [ExerciseCatalog.summary(e) for e in picked.values()]

    HOW_TO_ANGLES = {
        "steps": "How to perform {name} correctly: setup, steps and key cues.",
        "form_fix": "Fixing form on {name}: the most common mistakes, how to spot them and how to correct them.",
        "variations": "Getting more out of {name}: how to feel the target muscle, easier and harder variations, and sets/reps.",
    }

    def how_to(self) -> list[Seed]:
        """Every exercise gets ``steps`` in both languages; form fixes and variations fill up the task's share."""
        combos = [(e, angle, lang) for e in self.catalog.exercises for angle in self.HOW_TO_ANGLES for lang in self.LANGUAGES]
        steps = [c for c in combos if c[1] == "steps"]
        others = [c for c in combos if c[1] != "steps"]
        picked = steps + self.rng.sample(others, max(0, self._quota("how_to") - len(steps)))
        return [
            Seed(f"how_to-{e['id']}-{angle}-{lang}", "core", "how_to", lang, "", f"exercise:{e['id']}",
                 self.HOW_TO_ANGLES[angle].format(name=e["name"]), {"angle": angle, "exercise": e})
            for e, angle, lang in picked
        ]

    def target_muscle(self) -> list[Seed]:
        combos = [(t, a, s, lv) for t in self.MUSCLE_TARGETS for a in self.MUSCLE_ANGLES
                  for s in self.EQUIPMENT_SETTINGS for lv in self.LEVELS]
        seeds = []
        for target, angle, setting, level in self.rng.sample(combos, len(combos)):
            if len(seeds) == self._quota("target_muscle"):
                break
            groups = self.MUSCLE_TARGETS[target]
            found = self.catalog.find(groups, self.EQUIPMENT_SETTINGS[setting], level)
            if len(self.catalog.find(groups[:1], self.EQUIPMENT_SETTINGS[setting], level)) < 3:
                continue  # the main group needs at least 3 exercises of its own
            key, lang = f"target:{target}|{angle}|{setting}|{level}", self._next_language()
            seeds.append(Seed(f"target-{len(seeds):04d}-{lang}", "core", "target_muscle", lang, "", key,
                              f"How to target the {target}: {angle}. Setting: {setting}. Level: {level}.",
                              {"target": target, "angle": angle, "setting": setting, "level": level,
                               "candidates": self._candidates(found)}))
        return seeds

    def pairing(self) -> list[Seed]:
        seeds: list[Seed] = []
        builders = {"superset_antagonist": self._superset_antagonist, "pre_exhaust": self._pre_exhaust,
                    "muscle_day": self._muscle_day, "weekly_split": self._weekly_split,
                    "exercise_order": self._exercise_order, "same_day_question": self._same_day_question}
        made: Counter = Counter()
        keys: set = set()

        def build(task: str, want: int) -> None:
            for _ in range(want * 50):
                if made[task] == want:
                    return
                built = builders[task]()
                if built is None or built[0] in keys:
                    continue
                key, brief, context = built
                keys.add(key)
                lang = self._next_language()
                seeds.append(Seed(f"pairing-{task}-{made[task]:04d}-{lang}", "core", "pairing", lang, "", f"pairing:{key}",
                                  brief, {"pairing_task": task, **context}))
                made[task] += 1

        for task, share in self.PAIRING_TASKS.items():
            build(task, round(self._quota("pairing") * share))
        # tasks with few distinct combinations fall short; the big ones (days, splits) make up the rest
        for task in ("muscle_day", "weekly_split", "muscle_day", "weekly_split"):
            build(task, made[task] + (self._quota("pairing") - len(seeds)) // 2 + 1)
        return seeds[:self._quota("pairing")]

    def _pick_setting_level(self) -> tuple[str, str]:
        return self.rng.choice(list(self.EQUIPMENT_SETTINGS)), self.rng.choice(self.LEVELS)

    def _superset_antagonist(self):
        a, b = self.rng.choice(self.ANTAGONIST_PAIRS)
        setting, level = self._pick_setting_level()
        first = self.catalog.find(a, self.EQUIPMENT_SETTINGS[setting], level)
        second = self.catalog.find(b, self.EQUIPMENT_SETTINGS[setting], level)
        if len(first) < 2 or len(second) < 2:
            return None
        key = f"superset|{a}|{b}|{setting}|{level}"
        brief = f"A superset pairing {'/'.join(a)} with {'/'.join(b)} (opposing muscles). Setting: {setting}. Level: {level}."
        return key, brief, {"setting": setting, "level": level, "candidates": self._candidates(first) + self._candidates(second)}

    def _pre_exhaust(self):
        group = self.rng.choice(["chest", "shoulders", "quadriceps", "hamstrings", "lats", "triceps", "biceps", "glutes"])
        setting, level = self._pick_setting_level()
        iso = self.catalog.find([group], self.EQUIPMENT_SETTINGS[setting], level, mechanic="isolation")
        comp = self.catalog.find([group], self.EQUIPMENT_SETTINGS[setting], level, mechanic="compound")
        if not iso or not comp:
            return None
        key = f"pre_exhaust|{group}|{setting}|{level}"
        brief = f"How to pair an isolation and a compound exercise for {group} (pre-exhaust or post-exhaust superset). Setting: {setting}. Level: {level}."
        return key, brief, {"setting": setting, "level": level, "candidates": self._candidates(iso) + self._candidates(comp)}

    def _muscle_day(self):
        day = self.rng.choice(list(self.MUSCLE_DAYS))
        setting, level = self._pick_setting_level()
        minutes = self.rng.choice([30, 45, 60, 75])
        candidates = self._candidates_by_group(self.MUSCLE_DAYS[day], self.EQUIPMENT_SETTINGS[setting], level)
        if not candidates or len(candidates) < 4:
            return None
        key = f"day|{day}|{setting}|{level}|{minutes}"
        brief = f"A full {day} workout of about {minutes} minutes, with order, sets, reps and rest. Setting: {setting}. Level: {level}."
        return key, brief, {"setting": setting, "level": level, "minutes": minutes, "candidates": candidates}

    def _weekly_split(self):
        split, goal = self.rng.choice(self.SPLITS), self.rng.choice(self.GOALS)
        setting, level = self._pick_setting_level()
        candidates = self._candidates_by_group(self.SPLIT_GROUPS, self.EQUIPMENT_SETTINGS[setting], level)
        if not candidates:
            return None
        key = f"split|{split}|{goal}|{setting}|{level}"
        brief = f"A weekly training split: {split}, for {goal}, how to group the muscles and which exercises each day. Setting: {setting}. Level: {level}."
        return key, brief, {"setting": setting, "level": level, "goal": goal, "candidates": candidates}

    def _exercise_order(self):
        day = self.rng.choice(list(self.MUSCLE_DAYS))
        found = self.catalog.find(self.MUSCLE_DAYS[day], None, "expert")
        comp = [e for e in found if e["mechanic"] == "compound"]
        iso = [e for e in found if e["mechanic"] == "isolation"]
        if len(comp) < 2 or len(iso) < 2:
            return None
        picked = self.rng.sample(comp, 2) + self.rng.sample(iso, self.rng.randint(2, 3))
        self.rng.shuffle(picked)
        key = f"order|{'|'.join(sorted(e['id'] for e in picked))}"
        brief = f"The user lists these exercises for their {day} in this (wrong or random) order and asks what order to do them in and why."
        return key, brief, {"exercises_in_user_order": [ExerciseCatalog.summary(e) for e in picked]}

    def _same_day_question(self):
        a, b = self.rng.choice(self.SAME_DAY_PAIRS)
        level, goal = self.rng.choice(self.LEVELS), self.rng.choice(self.GOALS)
        key = f"same_day|{a}|{b}|{level}|{goal}"
        groups = {"back": ["lats", "middle back"], "legs": ["quadriceps", "hamstrings"], "abs": ["abdominals"]}
        candidates = self._candidates_by_group(groups.get(a, [a]) + groups.get(b, [b]), None, level)
        if not candidates:
            return None
        brief = f"Can I train {a} and {b} on the same day? How to combine them well. Level: {level}. Goal: {goal}."
        return key, brief, {"level": level, "goal": goal, "candidates": candidates}

    def muscles_worked(self) -> list[Seed]:
        angles = ["which muscles it works", "what equipment it needs and if a beginner can do it",
                  "what it is good for and where to put it in a workout", "a good alternative exercise for the same muscles"]
        combos = [(e, a) for e in self.catalog.exercises for a in angles]
        seeds = []
        for e, angle in self.rng.sample(combos, min(self._quota("muscles_worked"), len(combos))):
            lang = self._next_language()
            alternatives = [x for x in self.catalog.find(e["primaryMuscles"]) if x["id"] != e["id"]]
            seeds.append(Seed(f"muscles_worked-{e['id']}-{angles.index(angle)}-{lang}", "core", "muscles_worked", lang, "", f"exercise:{e['id']}",
                              f"About {e['name']}: {angle}.",
                              {"exercise": ExerciseCatalog.summary(e), "alternatives": self._candidates(alternatives)[:8]}))
        return seeds

    def general_qa(self) -> list[Seed]:
        rows = self.qa.sample(self.rng, self._quota("general_qa") // len(self.LANGUAGES))
        return [
            Seed(f"general_qa-{r.row:04d}-{lang}", "small", "general_qa", lang, "", f"qa:{r.row}",
                 "Rewrite this training question and answer as a natural conversation; fix casing, filler and any wrong advice.",
                 {"topic": r.topic, "question": r.question, "answer": r.answer})
            for r in rows.itertuples() for lang in self.LANGUAGES
        ]


class SFTDatasetAssembler:
    """Checks generated lines against their seeds and writes the train / val splits."""

    VAL_FRACTION = 0.10
    MAX_TOKENS = 1024
    ARABIC_RE = re.compile(f"[{chr(0x0621)}-{chr(0x064A)}]")
    LATIN_RE = re.compile(r"[A-Za-z]")
    # words a Modern Standard Arabic answer uses and an Egyptian one does not
    FUSHA_RE = re.compile(r"(?:^|\s)(?:سوف|لماذا|ماذا|هذه|هذا|الذي|التي|الذين|ليس|لكي|إنني|عليك أن|يجب عليك)(?=\s|$|[،.؟!])")
    # Franco-Arabic (Arabic written in Latin letters with digits): 3ayez, 7aga, ma2dar
    FRANCO_RE = re.compile(r"\b[a-z]*[a-z][2375][a-z]+\b|\b[2375][a-z]{2,}\b", re.IGNORECASE)
    # code-switched answers use popular gym names (chest, lats, rear delts, glutes, quads), not textbook anatomy
    ANATOMY_RE = re.compile(
        r"\b(?:rectus|vastus|VMO|gastrocnemius|soleus|serratus|rhomboids?|brachialis|brachioradialis|"
        r"transvers(?:e|us)|erectors?|erector spinae|gluteus|medius|minimus|maximus|latissimus|trapezius|"
        r"pectoralis|pectorals?|deltoids?|clavicular|sternal|tibialis|sartorius|teres|infraspinatus|supraspinatus|"
        r"long head|short head|lateral head|medial head)\b", re.IGNORECASE)
    # muscles left out of the dataset in every style (glute medius is just "glutes")
    REMOVED_MUSCLE_RE = re.compile(r"serratus|rectus femoris|glute med|gluteus medius|سيراتس|ريكتس|ميديوس", re.IGNORECASE)
    BANNED_RE = re.compile(r"as an ai|great question|i'm just an ai|سؤال رائع|سؤال جميل", re.IGNORECASE)

    def __init__(self, sft_dir: Path, tokenizer: BilingualTokenizer) -> None:
        self.sft_dir = sft_dir
        self.tokenizer = tokenizer

    def run(self) -> dict:
        seeds = {s["seed_id"]: s for path in sorted((self.sft_dir / "seeds").glob("batch_*.jsonl"))
                 for s in map(json.loads, path.read_text().splitlines())}
        examples, rejected, seen_ids, seen_prompts = [], Counter(), set(), set()
        for path in sorted((self.sft_dir / "generated").glob("batch_*.jsonl")):
            for line_no, line in enumerate(path.read_text().splitlines(), 1):
                reason, example = self._check(line, seeds, seen_ids, seen_prompts)
                if reason:
                    rejected[reason] += 1
                    continue
                examples.append(example)
        missing = sorted(set(seeds) - seen_ids)
        train = [e for e in examples if not self._is_val(e["group"])]
        val = [e for e in examples if self._is_val(e["group"])]
        for name, rows in (("train", train), ("val", val)):
            with open(self.sft_dir / f"{name}.jsonl", "w") as f:
                for row in rows:
                    f.write(json.dumps({k: v for k, v in row.items() if k != "group"}, ensure_ascii=False) + "\n")
        stats = self._stats(examples, train, val, rejected, missing)
        (self.sft_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
        (self.sft_dir / "missing_seeds.txt").write_text("\n".join(missing))
        print(json.dumps({k: stats[k] for k in ("examples", "train", "val", "rejected", "missing_seeds")}, indent=2))
        return stats

    def _check(self, line: str, seeds: dict, seen_ids: set, seen_prompts: set) -> tuple[str | None, dict | None]:
        try:
            row = json.loads(line)
            seed = seeds[row["seed_id"]]
            user, assistant = row["user"].strip(), row["assistant"].strip()
        except (json.JSONDecodeError, KeyError, AttributeError, TypeError):
            return "malformed", None
        if row["seed_id"] in seen_ids:
            return "duplicate_seed", None
        if not user or not assistant:
            return "empty", None
        text = f"{user}\n{assistant}"
        if seed["language"] == "en" and self.ARABIC_RE.search(text):
            return "arabic_in_english", None
        if seed["language"] == "arz":
            arabic, latin = len(self.ARABIC_RE.findall(text)), len(self.LATIN_RE.findall(text))
            if arabic < latin:
                return "not_mostly_arabic", None
            if self.FUSHA_RE.search(text):
                return "fusha", None
            if self.FRANCO_RE.search(text):
                return "franco", None
            if seed["style"] == "arabic_only" and latin:
                return "latin_in_arabic_only", None
            if seed["style"] == "code_switched" and not self.LATIN_RE.search(assistant):
                return "no_code_switching", None
            if seed["style"] == "code_switched" and self.ANATOMY_RE.search(text):
                return "anatomy_term", None
        if self.BANNED_RE.search(text):
            return "banned_phrase", None
        if self.REMOVED_MUSCLE_RE.search(text):
            return "removed_muscle", None
        prompt_key = (seed["language"], re.sub(r"\W+", " ", user.lower()).strip())
        if prompt_key in seen_prompts:
            return "duplicate_prompt", None
        if len(self.tokenizer.encode(text, add_eos=True)) > self.MAX_TOKENS:
            return "too_long", None
        seen_ids.add(row["seed_id"])
        seen_prompts.add(prompt_key)
        return None, {
            "id": seed["seed_id"], "partition": seed["partition"], "task": seed["task"],
            "language": seed["language"], "style": seed["style"],
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}],
            "group": seed["group"],
        }

    def _is_val(self, group: str) -> bool:
        return int(hashlib.md5(group.encode()).hexdigest(), 16) % 10_000 < self.VAL_FRACTION * 10_000

    def _stats(self, examples, train, val, rejected, missing) -> dict:
        lengths = sorted(len(self.tokenizer.encode(m["messages"][0]["content"] + "\n" + m["messages"][1]["content"]))
                         for m in examples) or [0]
        return {
            "examples": len(examples), "train": len(train), "val": len(val),
            "rejected": dict(rejected), "missing_seeds": len(missing),
            "by_partition": dict(Counter(e["partition"] for e in examples)),
            "by_task": dict(Counter(e["task"] for e in examples)),
            "by_language": dict(Counter(e["language"] for e in examples)),
            "by_style": dict(Counter(e["style"] for e in examples)),
            "tokens": {"total": sum(lengths), "median": lengths[len(lengths) // 2],
                       "p95": lengths[int(len(lengths) * 0.95)], "max": lengths[-1]},
        }


class SFTContextAdder:
    """Adds the facts each answer was written from as a ``context`` field, so the model learns to answer from context.

    Reads the published ``data/sft/{train,validation,test}.jsonl`` (the split is kept as it is) and writes
    ``data/sft/context/{split}.jsonl``. The context is the seed's catalog entries (or, for general_qa, the original
    fitness-qa answer) in the same plain-text format a retriever over ExerciseCatalog would return later.

    - NO_CONTEXT_SHARE of the examples keep an empty context, so the model still answers when retrieval finds nothing.
    - DISTRACTOR_SHARE of the single-exercise examples get one unrelated exercise, so it learns to ignore entries
      the question is not about (candidate lists already hold more exercises than the answer uses).
    - Contexts that push an example past MAX_TOKENS keep the candidates the answer names plus as many others as fit.
      Arabic-only answers write names in Arabic script, so they cannot be matched; those examples are dropped.
    """

    SPLITS = ("train", "validation", "test")
    MAX_TOKENS = 1024
    PROMPT_RESERVE = 80     # system prompt and ### headers of the SFT template
    NO_CONTEXT_SHARE = 0.15
    DISTRACTOR_SHARE = 0.30

    def __init__(self, sft_dir: Path, catalog: ExerciseCatalog, tokenizer: BilingualTokenizer) -> None:
        self.sft_dir = sft_dir
        self.catalog = catalog
        self.tokenizer = tokenizer

    def run(self) -> dict:
        seeds = {s["seed_id"]: s for path in sorted((self.sft_dir / "seeds").glob("batch_*.jsonl"))
                 for s in map(json.loads, path.read_text().splitlines())}
        out_dir = self.sft_dir / "context"
        out_dir.mkdir(exist_ok=True)
        stats: dict = {}
        for split in self.SPLITS:
            rows = [json.loads(line) for line in (self.sft_dir / f"{split}.jsonl").read_text().splitlines()]
            kept, kinds = [], Counter()
            for row in rows:
                context, kind = self._context(row, seeds[row["id"]])
                kinds[kind] += 1
                if kind != "dropped_too_long":
                    kept.append({**row, "context": context})
            with open(out_dir / f"{split}.jsonl", "w") as f:
                for row in kept:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[split] = {"examples": len(kept), "by_kind": dict(kinds), **self._lengths(kept)}
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats, indent=2))
        return stats

    def _context(self, row: dict, seed: dict) -> tuple[str, str]:
        rng = random.Random(row["id"])
        if rng.random() < self.NO_CONTEXT_SHARE:
            return "", "none"
        c = seed["context"]
        if "question" in c:
            return f"- {c['answer']}", "qa_answer"
        if "exercise" in c:
            entries = [self.full_entry(c["exercise"])] + [self.short_entry(a) for a in c.get("alternatives", [])]
            if rng.random() < self.DISTRACTOR_SHARE:
                entries.insert(rng.randrange(len(entries) + 1), self.full_entry(self._distractor(c["exercise"], rng)))
            return self._fit(row, entries, [])
        candidates = c.get("candidates") or c.get("exercises_in_user_order")
        if not candidates:  # SeedPlanner._enforce_equipment emptied the list: the answer was written without facts
            return "", "none_seed_empty"
        return self._fit(row, [self.short_entry(e) for e in candidates], [e["name"] for e in candidates])

    def _fit(self, row: dict, entries: list[str], names: list[str]) -> tuple[str, str]:
        """All entries if they fit; else the named-in-answer candidates first, then the others in order."""
        budget = self.MAX_TOKENS - self.PROMPT_RESERVE - len(self.tokenizer.encode(
            row["messages"][0]["content"] + "\n" + row["messages"][1]["content"], add_eos=True))
        if self._tokens(entries) <= budget:
            return "\n".join(entries), "full"
        answer = row["messages"][1]["content"].lower()
        named = [i for i, name in enumerate(names) if name.lower() in answer]
        if row["style"] == "arabic_only" or not named:
            return "", "dropped_too_long"
        keep = [entries[i] for i in named]
        if self._tokens(keep) > budget:
            return "", "dropped_too_long"
        for i, entry in enumerate(entries):
            if i not in named and self._tokens(keep + [entry]) <= budget:
                keep.append(entry)
        return "\n".join(e for e in entries if e in keep), "trimmed"

    def _distractor(self, exercise: dict, rng: random.Random) -> dict:
        unrelated = [e for e in self.catalog.exercises if not set(e["primaryMuscles"]) & set(exercise["primaryMuscles"])]
        return rng.choice(unrelated)

    def _tokens(self, entries: list[str]) -> int:
        return len(self.tokenizer.encode("\n".join(entries)))

    def _lengths(self, rows: list[dict]) -> dict:
        lengths = sorted(len(self.tokenizer.encode(r["context"])) for r in rows if r["context"]) or [0]
        return {"context_tokens": {"median": lengths[len(lengths) // 2], "p95": lengths[int(len(lengths) * 0.95)],
                                   "max": lengths[-1]}}

    @staticmethod
    def short_entry(e: dict) -> str:
        """One line per exercise: name, main muscles + helpers, equipment."""
        helpers = f" + {', '.join(e['secondaryMuscles'])}" if e["secondaryMuscles"] else ""
        return f"- {e['name']}: {', '.join(e['primaryMuscles'])}{helpers} ({e['equipment']})"

    @classmethod
    def full_entry(cls, e: dict) -> str:
        """The short line plus level, mechanic and the numbered steps when the entry has them."""
        line = f"{cls.short_entry(e)[:-1]}, {e['level']}, {e['mechanic']})"
        if e.get("instructions"):
            line += "\n  Steps: " + " ".join(f"{i}. {s}" for i, s in enumerate(e["instructions"], 1))
        return line


class ArabicGlossary:
    """The 251 ``ExerciseCatalog`` exercises with a fixed Egyptian Arabic name, muscles, equipment and steps.

    Loads ``data/sft/arabic_glossary.json`` (one object per exercise: ``name``, ``name_ar``, ``muscles_ar`` -
    an English-group-to-Arabic-term map, ``equipment_ar``, ``steps_ar``). Built once, by hand/LLM, so every
    Arabic context and answer uses the same name and terms for a given exercise instead of an ad hoc translation.
    """

    def __init__(self, path: Path) -> None:
        self.by_name = {e["name"]: e for e in json.loads(path.read_text())}

    def get(self, name: str) -> dict:
        return self.by_name[name]


class ArabicContextBuilder:
    """Rebuilds the ``context`` field of ``arabic_only`` rows in Egyptian Arabic, so the answer can copy facts
    straight from it instead of translating from English.

    Mirrors ``SFTContextAdder``'s seed-based logic (same seed, same NO_CONTEXT_SHARE / DISTRACTOR_SHARE), but
    every entry is written with ``ArabicGlossary`` terms, and list contexts are capped at MAX_CANDIDATES entries
    up front (the answer doesn't exist yet to trim by, so there is nothing to match names against).
    General_qa seeds have no Arabic source answer, so their context is left empty rather than left in English.
    """

    NO_CONTEXT_SHARE = SFTContextAdder.NO_CONTEXT_SHARE
    DISTRACTOR_SHARE = SFTContextAdder.DISTRACTOR_SHARE
    MAX_CANDIDATES = 10

    def __init__(self, glossary: ArabicGlossary, catalog: ExerciseCatalog) -> None:
        self.glossary = glossary
        self.catalog = catalog

    def build(self, row_id: str, seed: dict) -> tuple[str, str]:
        rng = random.Random(row_id)
        if rng.random() < self.NO_CONTEXT_SHARE:
            return "", "none"
        c = seed["context"]
        if "question" in c:
            return "", "qa_answer_dropped"
        if "exercise" in c:
            entries = [self.full_entry(c["exercise"])] + [self.short_entry(a) for a in c.get("alternatives", [])[:3]]
            if rng.random() < self.DISTRACTOR_SHARE:
                entries.insert(rng.randrange(len(entries) + 1), self.full_entry(self._distractor(c["exercise"], rng)))
            return "\n".join(entries), "full"
        candidates = c.get("candidates") or c.get("exercises_in_user_order")
        if not candidates:
            return "", "none_seed_empty"
        return "\n".join(self.short_entry(e) for e in candidates[:self.MAX_CANDIDATES]), "full"

    def _distractor(self, exercise: dict, rng: random.Random) -> dict:
        unrelated = [e for e in self.catalog.exercises if not set(e["primaryMuscles"]) & set(exercise["primaryMuscles"])]
        return rng.choice(unrelated)

    def short_entry(self, e: dict) -> str:
        """One line per exercise: Arabic name, main muscles + helpers, equipment, all in Arabic."""
        g = self.glossary.get(e["name"])
        primary = [g["muscles_ar"][m] for m in e["primaryMuscles"]]
        helpers = [g["muscles_ar"][m] for m in e["secondaryMuscles"]]
        suffix = f" + {', '.join(helpers)}" if helpers else ""
        return f"- {g['name_ar']}: {', '.join(primary)}{suffix} ({g['equipment_ar']})"

    def full_entry(self, e: dict) -> str:
        """The short line plus the Arabic steps, for single-exercise tasks."""
        g = self.glossary.get(e["name"])
        line = self.short_entry(e)
        if g.get("steps_ar"):
            line += "\n  الخطوات: " + " ".join(f"{i}. {s}" for i, s in enumerate(g["steps_ar"], 1))
        return line


class SFTDatasetBuilder:
    """Runs the prepare, assemble and context steps over ``data/raw/sft`` and ``data/sft``."""

    BATCH_SIZE = 100

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path(__file__).resolve().parents[3]
        self.raw_dir = self.root / "data" / "raw" / "sft"
        self.sft_dir = self.root / "data" / "sft"

    def prepare(self) -> list[Seed]:
        downloader = SFTSourceDownloader(self.raw_dir)
        downloader.run()
        seeds = SeedPlanner(ExerciseCatalog(downloader.exercises_path), FitnessQACleaner(downloader.qa_path)).plan()
        seed_dir = self.sft_dir / "seeds"
        seed_dir.mkdir(parents=True, exist_ok=True)
        (self.sft_dir / "generated").mkdir(exist_ok=True)
        for old in seed_dir.glob("batch_*.jsonl"):
            old.unlink()
        for start in range(0, len(seeds), self.BATCH_SIZE):
            with open(seed_dir / f"batch_{start // self.BATCH_SIZE:03d}.jsonl", "w") as f:
                for seed in seeds[start:start + self.BATCH_SIZE]:
                    f.write(json.dumps(asdict(seed), ensure_ascii=False) + "\n")
        counts = Counter((s.partition, s.task, s.style) for s in seeds)
        print(f"{len(seeds)} seeds in {-(-len(seeds) // self.BATCH_SIZE)} batches")
        for key, n in sorted(counts.items()):
            print(f"  {'/'.join(key):32s} {n}")
        return seeds

    def assemble(self) -> dict:
        return SFTDatasetAssembler(self.sft_dir, BilingualTokenizer()).run()

    def context(self) -> dict:
        catalog = ExerciseCatalog(SFTSourceDownloader(self.raw_dir).exercises_path)
        return SFTContextAdder(self.sft_dir, catalog, BilingualTokenizer()).run()

    def context_arabic(self) -> dict:
        """Rebuilds the ``context`` of every ``arabic_only`` train/validation row in Arabic (see v2 plan).

        Writes ``data/sft/context_v2/arabic_context.jsonl``: one ``{"id", "context", "kind"}`` per arabic_only
        row, for ``regenerate_answers.py``-style scripts to merge back in alongside a newly written answer.
        Leaves ``data/sft/context/`` and the test split untouched.
        """
        catalog = ExerciseCatalog(SFTSourceDownloader(self.raw_dir).exercises_path)
        glossary = ArabicGlossary(self.sft_dir / "arabic_glossary.json")
        builder = ArabicContextBuilder(glossary, catalog)
        seeds = {s["seed_id"]: s for path in sorted((self.sft_dir / "seeds").glob("batch_*.jsonl"))
                 for s in map(json.loads, path.read_text().splitlines())}
        out_dir = self.sft_dir / "context_v2"
        out_dir.mkdir(exist_ok=True)
        kinds: Counter = Counter()
        with open(out_dir / "arabic_context.jsonl", "w") as f:
            for split in ("train", "validation"):
                for line in (self.sft_dir / "context" / f"{split}.jsonl").read_text().splitlines():
                    row = json.loads(line)
                    if row["style"] != "arabic_only":
                        continue
                    context, kind = builder.build(row["id"], seeds[row["id"]])
                    kinds[kind] += 1
                    f.write(json.dumps({"id": row["id"], "context": context, "kind": kind}, ensure_ascii=False) + "\n")
        stats = {"rows": sum(kinds.values()), "by_kind": dict(kinds)}
        print(json.dumps(stats, indent=2))
        return stats


if __name__ == "__main__":
    builder = SFTDatasetBuilder()
    {"prepare": builder.prepare, "assemble": builder.assemble, "context": builder.context,
     "context_arabic": builder.context_arabic}[sys.argv[1]]()
