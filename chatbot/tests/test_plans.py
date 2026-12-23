import json
from pathlib import Path

import pytest

from gym_harness.plans import check_plan, format_plan
from gym_harness.retrieval import KnowledgeBase
from gym_harness.tools import Toolbox, WorkoutStore

kb = KnowledgeBase()
PLANS = json.loads((Path(__file__).parent.parent / "knowledge" / "plans.json").read_text(encoding="utf-8"))

GOOD = """Day 1 - Anterior
Barbell back squat | 3 | 5-8 | 180
Bench press | 3 | 8-12 | 120
Lateral raise | 3 | 12-15 | 60
Day 2 - Posterior
Romanian deadlift | 3 | 8-10 | 150
Lat pulldown | 3 | 8-12 | 120
Leg curl | 3 | 10-15 | 90"""


def tb():
    return Toolbox(kb, WorkoutStore(":memory:"))


def draft(t, plan=GOOD, days=2, equipment="full gym"):
    return t.draft_plan(plan=plan, days=days, equipment=equipment)


def test_good_plan_is_accepted_without_warnings():
    out = draft(tb())
    assert out.startswith("Plan checked") and "Warning" not in out


@pytest.mark.parametrize("p", PLANS, ids=lambda p: p["id"])
def test_example_plans_pass_their_own_checks(p):
    errors, warnings, _ = check_plan(format_plan(p["sessions"]), p["days"], ", ".join(p["equipment"]), "", kb)
    assert errors == []
    assert [w for w in warnings if "back" not in w or p["id"] != "plan-home-3"] == []


def test_every_problem_is_reported_at_once():
    out = draft(tb(), plan="Day 1\nMoon press | 3 | 8 | 60\nBench press | 3 | 8 | 90\nSquat | lots | 5 | 60", days=3, equipment="dumbbells")
    assert out.startswith("Plan rejected")
    for part in ("Moon press", "barbell", "3 days", "lots"):
        assert part in out


def test_close_but_unknown_exercise_is_not_guessed():
    assert "Reverse banded squat" in draft(tb(), plan=GOOD.replace("Barbell back squat", "Reverse banded squat"))


def test_arabic_exercise_names_are_accepted():
    assert draft(tb(), plan=GOOD.replace("Barbell back squat", "السكوات")).startswith("Plan checked")


@pytest.mark.parametrize("equipment,ok", [("full gym", True), ("dumbbells and a bench", False), ("no equipment", False),
                                          ("barbell, rack, bench, dumbbells, cables, machines", True)])
def test_equipment_is_checked(equipment, ok):
    assert draft(tb(), equipment=equipment).startswith("Plan checked") == ok


def test_equipment_and_injuries_come_from_the_profile():
    t = tb()
    t.save_profile(equipment="dumbbells", injuries="knee pain")
    out = t.draft_plan(plan=GOOD, days=2)
    assert "barbell" in out
    t.save_profile(equipment="full gym")
    out = t.draft_plan(plan=GOOD, days=2)
    assert out.startswith("Plan checked") and "knee" in out and "Barbell Squat" in out


def test_arabic_injury_is_understood():
    t = tb()
    t.save_profile(injuries="إصابة في الكتف")
    assert "shoulder" in t.draft_plan(plan=GOOD, days=2, equipment="full gym")


def test_missing_and_overloaded_muscles_are_warnings():
    chest = "Day 1\n" + "\n".join(f"{n} | 5 | 8-12 | 90" for n in ("Bench press", "Incline bench press", "Cable fly", "Pec deck", "Chest press"))
    out = draft(tb(), plan=chest, days=1)
    assert out.startswith("Plan checked") and "chest" in out and "quads" in out


def test_draft_is_not_saved_until_asked():
    t = tb()
    draft(t)
    assert t.get_plan() == "No plan saved yet."
    t.save_plan()
    assert "Barbell Squat | 3 | 5-8 | 180" in t.get_plan()


def test_saving_without_a_checked_draft_fails():
    t = tb()
    draft(t, days=5)
    assert t.save_plan().startswith("Error")


def test_a_rejected_edit_does_not_leave_the_old_draft_to_be_saved():
    t = tb()
    draft(t)
    draft(t, days=5)
    assert t.save_plan().startswith("Error")


def test_previous_plan_can_be_restored_and_undone():
    t = tb()
    draft(t); t.save_plan()
    draft(t, plan=GOOD.replace("Leg curl", "Hip thrust")); t.save_plan()
    assert "hip thrust" in t.get_plan().lower()
    assert "Lying Leg Curls" in t.restore_plan() and "Lying Leg Curls" in t.get_plan()
    assert "hip thrust" in t.restore_plan().lower()


def test_only_five_versions_are_kept():
    t = tb()
    for n in range(1, 8):
        draft(t, plan=GOOD.replace("Leg curl | 3 | 10-15", f"Leg curl | 3 | {n}")); t.save_plan()
    assert "| 3 | 3 |" in t.restore_plan(versions_back=4)
    assert t.restore_plan(versions_back=5).startswith("Error")


def test_plans_and_profiles_belong_to_one_user():
    t = tb()
    t.draft_plan(plan=GOOD, days=2, equipment="full gym", user_id="a"); t.save_plan(user_id="a")
    t.save_profile(goal="strength", user_id="a")
    assert t.get_plan(user_id="b") == "No plan saved yet." and t.store.profile("b") == {}


def test_profile_merges_and_clears():
    t = tb()
    t.save_profile(goal="muscle", days=4)
    t.save_profile(injuries="knee")
    assert t.store.profile("default") == {"goal": "muscle", "days": 4, "injuries": "knee"}
    t.save_profile(injuries="none")
    assert "injuries" not in t.store.profile("default")


def test_find_exercises_filters():
    out = tb().find_exercises(muscle="chest", equipment="dumbbells and a bench")
    assert "Dumbbell Bench Press" in out and "Barbell Bench Press" not in out and "Leg Curl" not in out
    out = tb().find_exercises(day="posterior", level="beginner")
    assert "Lying Leg Curls" in out and "; intermediate" not in out and "; advanced" not in out and "Leg Press" not in out
    assert tb().find_exercises(muscle="ears").startswith("No exercises")


def test_find_plans_returns_the_closest_plan_in_draft_format():
    out = tb().find_plans(split="anterior/posterior", days=4)
    assert out.startswith("Anterior posterior, 4 days") and "Barbell Squat | 4 | 5-8 | 180" in out
    assert tb().find_plans(days=3, equipment="no equipment").startswith("Full body at home")
    assert tb().find_plans(split="ppl", days=6).startswith("Push pull legs, 6 days")


def test_a_fitting_example_plan_is_ready_to_show_and_save():
    t = tb()
    assert "{plan}" in t.find_plans(split="anterior posterior", days=4, equipment="full gym")
    assert t.save_plan() == "Plan saved." and "Posterior B" in t.get_plan()


def test_an_example_with_the_wrong_days_must_be_adapted():
    t = tb()
    assert "{plan}" not in t.find_plans(split="anterior posterior", days=5, equipment="full gym")
    assert t.save_plan().startswith("Error")


def test_swap_changes_one_exercise_and_keeps_the_saved_plan():
    t = tb()
    draft(t); t.save_plan()
    out = t.swap_exercise(old="السكوات", new="leg press")
    assert "{plan}" in out and "Barbell Squat" in t.get_plan()
    t.save_plan()
    assert "Leg Press | 3 | 5-8 | 180" in t.get_plan() and "Barbell Squat" not in t.get_plan()


def test_swap_is_checked():
    t = tb()
    assert t.swap_exercise(old="squat", new="leg press").startswith("Error")
    t.save_profile(equipment="barbell, rack, bench, dumbbells, cables, machines")
    draft(t); t.save_plan()
    assert "Moon press" in t.swap_exercise(old="squat", new="Moon press")
    assert "isn't in the plan" in t.swap_exercise(old="plank", new="leg press")
    assert "pull-up bar" in t.swap_exercise(old="lat pulldown", new="pull-up")


def full_body():
    t = tb()
    t.find_plans(split="full body", days=3, equipment="full gym")
    return t


def names(t):
    return [[x["exercise"] for x in d["exercises"]] for d in t.store.draft("default")]


def test_adding_an_exercise_that_is_already_there_changes_nothing():
    t = full_body()
    before = names(t)
    out = t.add_exercise(exercise="leg press", day="Day A")
    assert out.startswith("Error") and "already in the plan" in out and "Day C" in out and "3 x 10-12" in out
    assert names(t) == before


def test_swap_does_not_bring_in_an_exercise_that_is_already_there():
    t = full_body()
    before = names(t)
    out = t.swap_exercise(old="leg curl", new="leg press")
    assert "already in the plan" in out and "Day C" in out and names(t) == before


def test_repeat_on_another_day_is_allowed_when_the_user_wants_it():
    t = full_body()
    assert "{plan}" in t.add_exercise(exercise="ليج برس", day="day a", sets=2, repeat="yes")
    assert names(t)[0][-1] == "Leg Press" and "Lying Leg Curls" in names(t)[0]
    assert "already on Day C" in t.add_exercise(exercise="leg press", day="Day C", repeat="yes")


def test_add_new_exercise_keeps_everything_else():
    t = full_body()
    before = names(t)
    assert "{plan}" in t.add_exercise(exercise="face pull", day="B")
    after = names(t)
    assert after[1] == before[1] + ["Face Pull"] and (after[0], after[2]) == (before[0], before[2])


def test_add_needs_a_real_day_and_exercise():
    t = full_body()
    assert "Day A, Day B, Day C" in t.add_exercise(exercise="face pull")
    assert "Moon press" in t.add_exercise(exercise="Moon press", day="Day A")
    assert tb().add_exercise(exercise="face pull", day="Day A").startswith("Error: there is no plan")


def test_remove_exercise():
    t = full_body()
    assert "{plan}" in t.remove_exercise(exercise="leg curl")
    assert "Lying Leg Curls" not in str(names(t)) and "isn't in the plan" in t.remove_exercise(exercise="leg curl")


def test_same_exercise_twice_in_one_day_is_rejected():
    out = draft(tb(), plan=GOOD.replace("Lateral raise", "Squat"))
    assert out.startswith("Plan rejected") and "twice" in out
