"""The library has 897 exercises, so stretches, cardio and long steps must not crowd the answers."""
import time

import pytest

from gym_harness.plans import check_plan, format_plan, injury_note
from gym_harness.retrieval import KnowledgeBase
from gym_harness.tools import Toolbox, WorkoutStore
from gym_harness.writer import build_context, exercises_in, facts_for, problem_with_context

kb = KnowledgeBase()
tools = Toolbox(kb, WorkoutStore(":memory:"))
BY_NAME = {e["name"]: e for e in kb.exercises.values()}


def listed(text):
    return [BY_NAME[line[2:].split(": ")[0]] for line in text.split("\n") if line[2:].split(": ")[0] in BY_NAME]


def test_muscle_lists_hold_lifting_exercises_only():
    found = listed(tools.find_exercises(muscle="chest"))
    assert found[0]["id"] == "barbell-bench-press-medium-grip"
    assert not {e["category"] for e in found} & {"stretching", "cardio", "plyometrics", "strongman", "olympic weightlifting"}


def test_leg_list_covers_every_leg_muscle():
    assert {"quadriceps", "hamstrings", "glutes", "calves"} <= {e["muscles"][0] for e in listed(tools.find_exercises(muscle="legs"))[:8]}


def test_long_lists_say_there_are_more():
    assert "more" in tools.find_exercises(muscle="chest").split("\n")[-1]


def test_stretches_and_cardio_are_found_when_asked_for():
    assert {e["category"] for e in listed(tools.find_exercises(muscle="hamstrings", kind="stretching"))} == {"stretching"}
    assert {e["category"] for e in listed(tools.find_exercises(kind="cardio"))} == {"cardio"}


def test_exercise_info_gives_the_arabic_name_and_steps():
    info, e = tools.exercise_info("romanian deadlift"), kb.find_exact("romanian deadlift")
    assert e["cues_ar"].split("\n")[0] in info and "hamstrings" in info


def test_exercise_info_leaves_out_mistakes_it_does_not_have():
    e = next(e for e in kb.exercises.values() if not e["mistakes"])
    assert "Avoid" not in tools.exercise_info(e["name"])


def test_injury_note_stays_short():
    assert len(injury_note("bad knee", kb)) < 900 and "Barbell Squat" in injury_note("bad knee", kb)


def test_naming_an_exercise_beats_other_word_matches():
    assert kb.search("how to do the squat", k=1)[0][0].id == "barbell-squat"
    assert kb.search("ازاي العب السكوات", k=1)[0][0].id == "barbell-squat"


def test_exercise_is_found_quickly_in_free_text():
    start = time.perf_counter()
    for _ in range(20):
        assert kb.match_exercise_in("I did 5x5 bench press at 80")["id"] == "barbell-bench-press-medium-grip"
    assert time.perf_counter() - start < 1


# -- the context for the small models --
def test_arabic_question_gets_arabic_steps():
    text, _, _ = build_context(["Romanian Deadlift"], "", kb, "ازاي العب ديدليفت روماني؟")
    e = kb.find_exact("Romanian Deadlift")
    assert e["cues_ar"].split("\n")[0] in text and e["cues"].split("\n")[0] not in text


def test_english_question_gets_the_source_steps():
    text, _, _ = build_context(["Romanian Deadlift"], "", kb, "how do I do a romanian deadlift?")
    assert "Steps: 1. " + kb.find_exact("Romanian Deadlift")["cues"].split("\n")[0] in text


def test_context_fits_the_small_models_for_every_exercise():
    longest = max(len(build_context([e["name"]], "", kb, "how?")[0]) for e in kb.exercises.values())
    assert longest < 2200


def test_a_question_about_one_exercise_is_not_sent_back():
    assert problem_with_context("- Dumbbell Incline Row: upper back (dumbbell)", kb, "does the chest-supported row train the chest?") == ""


def test_pairing_question_may_use_another_muscle():
    facts = "- Barbell Bench Press - Medium Grip: chest (barbell)\n- Seated Cable Rows: upper back (cable)"
    assert problem_with_context(facts, kb, "what should I pair with chest exercises?") == ""


def test_stretch_question_gets_stretches():
    names = [n for n, _ in exercises_in(facts_for("what are good hamstring stretches?", kb), kb)]
    assert names and {BY_NAME[n]["category"] for n in names} == {"stretching"}


@pytest.mark.parametrize("plan", kb.plans, ids=lambda p: p["id"])
def test_every_example_plan_passes_the_plan_checker(plan):
    text = format_plan([{**d, "exercises": [{**x, "exercise": kb.exercises[x["exercise"]]["name"]} for x in d["exercises"]]} for d in plan["sessions"]])
    kit = "no equipment" if plan["equipment"] == ["bodyweight"] else " and ".join(plan["equipment"])
    errors, warnings, _ = check_plan(text, plan["days"], kit, "", kb)
    assert errors == []


@pytest.mark.parametrize("text", ["I keep skipping the gym, how do I stay consistent?", "how do I build muscle", "how do I warm up"])
def test_one_shared_word_does_not_bring_up_an_exercise(text):
    assert [d.title for d, _ in kb.search(text, k=4) if d.kind == "exercise"] == []


@pytest.mark.parametrize("text,name", [("chest", None), ("تمارين صدر بالدمبل", "Dumbbell Bench Press"), ("incline dumbbell", "Incline Dumbbell Press")])
def test_short_and_two_word_searches_still_find_exercises(text, name):
    found = [d.title for d, _ in kb.search(text, k=3) if d.kind == "exercise"]
    assert found and (name is None or name in found)


@pytest.mark.parametrize("text", ["what cardio can I do?", "تمارين كارديو"])
def test_cardio_question_without_a_muscle_gets_cardio(text):
    names = [n for n, _ in exercises_in(facts_for(text, kb), kb)]
    assert names and {BY_NAME[n]["category"] for n in names} == {"cardio"}


def test_dumbbell_calf_exercise_is_the_usual_one():
    assert "Standing Dumbbell Calf Raise" in facts_for("leg exercises with dumbbells", kb)


@pytest.mark.parametrize("muscle,main", [("shoulders", {"front delts", "side delts", "rear delts"}), ("chest", {"chest", "upper chest"}), ("back", {"lats", "upper back"})])
def test_a_muscle_list_holds_exercises_that_mainly_train_it(muscle, main):
    names = [line[2:].split(": ")[0] for line in tools.find_exercises(muscle=muscle).split("\n") if line.startswith("- ")]
    assert len(names) == 20 and {BY_NAME[n]["muscles"][0] for n in names} <= main


def test_the_list_is_written_the_way_popeye_was_trained():
    assert "- Side Lateral Raise: shoulders (dumbbell), beginner" in tools.find_exercises(muscle="shoulders")


def test_context_lines_without_a_colon_are_checked_too():
    assert "Moon Press" in problem_with_context("- Moon Press (front delts; beginner)", kb, "عايز تمارين كتف")
    assert "mainly" in problem_with_context("- Dumbbell Incline Row (upper back; beginner)", kb, "عايز تمارين كتف") or \
        "another muscle" in problem_with_context("- Dumbbell Incline Row (upper back; beginner)", kb, "عايز تمارين كتف")
    assert problem_with_context("- Machine Shoulder (Military) Press: shoulders + triceps (machine)", kb, "عايز تمارين كتف") == ""
