import json
import re
from pathlib import Path

import pytest

from gym_harness.arabic import is_arabic
from gym_harness.library_builder import LibraryBuilder
from gym_harness.retrieval import LIFTING, KnowledgeBase

DIR = Path(__file__).parent.parent / "knowledge"
EXERCISES = json.loads((DIR / "exercises.json").read_text(encoding="utf-8"))
GUIDES = json.loads((DIR / "guides.json").read_text(encoding="utf-8"))
PLANS = json.loads((DIR / "plans.json").read_text(encoding="utf-8")) if (DIR / "plans.json").exists() else []
IDS = {e["id"] for e in EXERCISES}
kb = KnowledgeBase()


def test_library_holds_every_source_exercise():
    source = json.loads((DIR / "free_exercise_db.json").read_text(encoding="utf-8"))
    assert {e["name"] for e in EXERCISES} == {e["name"] for e in source}
    assert (len(EXERCISES), len(PLANS)) == (897, 8)


def test_library_file_matches_its_sources():
    assert LibraryBuilder(DIR).build() == EXERCISES


def test_every_name_leads_to_its_own_exercise():
    wrong = [(n, e["id"]) for e in EXERCISES for n in (e["id"], e["name"], *e["aliases"]) if kb.find_exact(n)["id"] != e["id"]]
    assert wrong == []


def test_common_exercises_come_first():
    first = [e["id"] for e in EXERCISES[:60]]
    assert {"barbell-squat", "pushups", "pullups", "romanian-deadlift"} <= set(first)
    assert all(e["category"] in LIFTING for e in EXERCISES[:40])


@pytest.mark.parametrize("old,new", [
    ("Barbell back squat", "barbell-squat"), ("squat", "barbell-squat"), ("سكوات", "barbell-squat"), ("بنش", "barbell-bench-press-medium-grip"),
    ("Chest-supported row", "dumbbell-incline-row"), ("RDL", "romanian-deadlift"), ("Bulgarian split squat", "split-squat-with-dumbbells"),
    ("arnold press", "arnold-dumbbell-press"), ("skull crusher", "ez-bar-skullcrusher"), ("push-up", "pushups"), ("عقلة", "pullups"),
])
def test_everyday_names_still_work(old, new):
    assert kb.find_exact(old)["id"] == new


@pytest.mark.parametrize("name,setup", [
    ("Pullups", ["pull-up bar"]), ("Pushups", ["bodyweight"]), ("Dumbbell Bench Press", ["dumbbell", "bench"]),
    ("Barbell Squat", ["barbell", "rack"]), ("Goblet Squat", ["kettlebell"]), ("Hammer Curls", ["dumbbell"]), ("Sled Push", ["sled"]),
    ("Dips - Triceps Version", ["dip bars"]), ("Hanging Leg Raise", ["pull-up bar"]), ("Trap Bar Deadlift", ["trap bar"]),
])
def test_setups_name_what_is_really_needed(name, setup):
    assert setup in kb.find_exact(name)["setups"]


def test_ids_and_names_are_unique():
    ids = [x["id"] for x in EXERCISES + GUIDES + PLANS]
    assert len(ids) == len(set(ids))
    names = [n.lower() for e in EXERCISES for n in {e["name"].lower(), *map(str.lower, e["aliases"])}]
    assert [n for n in set(names) if names.count(n) > 1] == []


@pytest.mark.parametrize("e", EXERCISES, ids=lambda e: e["id"])
def test_exercise_is_complete(e):
    assert e["cues"] and e["muscles"] and "mistakes" in e and e["level"] in ("beginner", "intermediate", "advanced")
    assert e.get("pattern") in {"squat", "hinge", "lunge", "horizontal push", "vertical push", "horizontal pull",
                                "vertical pull", "isolation", "core", "olympic", "jump", "carry", "cardio", "stretch"}
    assert len(e["cues_ar"].split("\n")) >= 2 and is_arabic(e["cues_ar"]) and not re.search(r"[A-Za-z]", e["cues_ar"])
    assert e.get("ppl") in ("push", "pull", "legs", "core") and e.get("side") in ("anterior", "posterior", "core")
    assert any(is_arabic(a) for a in e["aliases"])
    assert e["alternatives"] and set(e["alternatives"]) <= IDS - {e["id"]}
    assert {x for s in e["setups"] for x in s} <= set(e["equipment"])


@pytest.mark.parametrize("p", PLANS, ids=lambda p: p["id"])
def test_plan_is_complete(p):
    assert len(p["sessions"]) == p["days"]
    for s in p["sessions"]:
        assert 4 <= len(s["exercises"]) <= 8
        for x in s["exercises"]:
            assert x["exercise"] in IDS and 1 <= x["sets"] <= 5 and x["rest"] >= 30 and re.search(r"\d", x["reps"])


@pytest.mark.parametrize("query,exercise", [
    ("سكوات", "barbell-squat"), ("السكوات", "barbell-squat"), ("بالسكوات", "barbell-squat"), ("والسكوات", "barbell-squat"),
    ("للسكوات", "barbell-squat"), ("بنش برس", "barbell-bench-press-medium-grip"), ("البنش", "barbell-bench-press-medium-grip"), ("القرفصاء", "barbell-squat"),
    ("ازاي العب السكوات صح", "barbell-squat"), ("الرفعة المميتة", "barbell-deadlift"), ("سمانة", "standing-calf-raises"),
])
def test_exercise_is_found_in_arabic(query, exercise):
    assert exercise in [d.id for d, _ in kb.search(query, k=3)]


def test_dumbbell_is_found_with_a_prefix():
    plain = [d.id for d, _ in kb.search("دمبل", k=5)]
    assert plain and [d.id for d, _ in kb.search("بالدمبل", k=5)] == plain
    assert [d.id for d, _ in kb.search("وبالدمبل", k=5)] == plain


@pytest.mark.parametrize("word", ["بنش", "وزن", "بطن", "بروتين", "ورك", "لات"])
def test_words_that_only_look_prefixed_stay_whole(word):
    assert word in kb.tokens(word)


@pytest.mark.parametrize("query,guide", [
    ("محتاج بروتين قد ايه", "protein"), ("كمية البروتين اليومية", "protein"), ("anterior posterior split", "split-anterior-posterior"),
    ("امامي خلفي", "split-anterior-posterior"), ("push pull legs", "split-ppl"), ("ادفع اسحب رجل", "split-ppl"),
    ("which split for 4 days a week", "choosing-split"), ("45 minute workout", "short-workouts"),
])
def test_guide_is_found(query, guide):
    assert guide in [d.id for d, _ in kb.search(query, k=3)]
