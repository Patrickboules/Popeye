"""Popeye writes, Qwen chooses the facts: context building, answer checks and the hand-off."""
import pytest

from gym_harness import Harness
from gym_harness.presets import MODELS, config_for
from gym_harness.retrieval import KnowledgeBase
from gym_harness.writer import build_context, check_answer, exercises_in, facts_for, writer_prompt
from test_agent import AgentModel, call

kb = KnowledgeBase()
LEGS = ["goblet squat", "walking lunge", "romanian deadlift"]


def test_context_uses_the_training_format():
    ctx, names, missing = build_context(LEGS, "", kb)
    assert ctx.split("\n")[2] == "- Romanian Deadlift: hamstrings + calves, glutes, lower back (barbell or dumbbell)"
    assert names == ["Goblet Squat", "Bodyweight Walking Lunge", "Romanian Deadlift"] and missing == []


def test_single_exercise_gets_level_type_and_steps():
    ctx, _, _ = build_context(["السكوات"], "", kb)
    assert ctx.startswith("- Barbell Squat: quadriceps + calves, glutes, hamstrings, lower back (barbell, beginner, compound)\n  Steps: 1. ")


def test_unknown_exercises_are_reported_and_notes_are_added():
    ctx, names, missing = build_context(["moon press"], "progressive overload", kb)
    assert missing == ["moon press"] and names == [] and ctx.startswith("- To keep getting stronger")


def test_prompt_matches_training():
    assert writer_prompt("Q?", "- x").endswith("same language and style as the question.\n\n### Context:\n- x\n\n### User:\nQ?\n\n### Assistant:\n")
    assert "### Context" not in writer_prompt("Q?", "")


GOOD = [
    ("What are good leg exercises with dumbbells?", LEGS,
     "Go for goblet squats and Romanian deadlifts. The goblet squat trains your quads and glutes, with your hamstrings helping. "
     "Do 3 sets of 10 to 12 reps and keep your back flat."),
    ("How do I do a goblet squat?", ["goblet squat"],
     "Hold the dumbbell at your chest, keep your chest up and shoulders back, and sit between your hips. It works your quads."),
    ("ايه أحسن تمارين رجل بالدمبل؟", LEGS, "ابدأ بالجوبلت سكوات، بيشتغل على الكوادز والمقعدة. بعده رومانيان ديدليفت، بيستهدف الخلفية. خلي ضهرك مفرود."),
]
BAD = [
    ("What are good leg exercises with dumbbells?", LEGS, "The Romanian deadlift is an isolation movement for your quads, so it builds strength.", "Romanian Deadlift"),
    ("What are good leg exercises with dumbbells?", LEGS, "Start with the Romanian deadlift. It mainly works your quads.", "quads"),
    ("How do I do a goblet squat?", ["goblet squat"], "The goblet squat is an isolation move for your quads.", "isolation"),
    ("What are good leg exercises with dumbbells?", LEGS, "Do goblet squats, then hack squats on the machine.", "Hack Squat"),
    ("What are good leg exercises with dumbbells?", LEGS, "Train hard, eat well and rest between your sessions every week.", "none of"),
    ("ايه أحسن تمارين رجل بالدمبل؟", LEGS, "رومانيان ديدليفت بيستهدف التراي وبيقويها.", "triceps"),
    ("What are good leg exercises with dumbbells?", LEGS, "الجوبلت سكوات بيشتغل على الكوادز والمقعدة وده أحسن تمرين ليك.", "language"),
    ("What are good leg exercises with dumbbells?", LEGS, "Goblet squat.", "short"),
    ("What are good leg exercises with dumbbells?", LEGS, "Do goblet squats. " + "Keep going with it every day. " * 5, "repeats"),
]


@pytest.mark.parametrize("q,ex,answer", GOOD)
def test_faithful_answers_pass(q, ex, answer):
    ctx, names, _ = build_context(ex, "", kb)
    assert check_answer(q, answer, ctx, names, kb) == []


@pytest.mark.parametrize("q,ex,answer,why", BAD)
def test_popeyes_real_kinds_of_mistake_are_caught(q, ex, answer, why):
    ctx, names, _ = build_context(ex, "", kb)
    assert why in "; ".join(check_answer(q, answer, ctx, names, kb))


def test_numbers_must_come_from_the_note():
    ctx, names, _ = build_context([], "rest between sets", kb)
    q = "How long should I rest between sets?"
    assert check_answer(q, "Rest 2 to 5 minutes between heavy sets, and 1 to 2 minutes for isolation work.", ctx, names, kb) == []
    assert "45" in str(check_answer(q, "Rest about 45 minutes between heavy sets, then go again when ready.", ctx, names, kb))


class Writer:
    def __init__(self, *replies):
        self.replies, self.prompts, self.params = list(replies), [], []

    def chat_template(self, messages, tools=None):
        return "\n".join(m["content"] for m in messages)

    def generate(self, prompt, params):
        self.prompts.append(prompt); self.params.append(params)
        return self.replies.pop(0)


OK = "Go for goblet squats and Romanian deadlifts, 3 sets of 10 each. The goblet squat trains your quads and glutes."
WRONG = "The Romanian deadlift is an isolation movement for your quads, so it builds strength."
LOOK = call("find_exercises", muscle="legs", equipment="dumbbells")
FACTS = build_context(["goblet squat", "romanian deadlift"], "", kb)[0]
ASK = call("ask_popeye", question="What are good leg exercises with dumbbells?", context=FACTS)


def start(model_replies, writer_replies, preset="popeye-qwen", **settings):
    m, w = AgentModel(*([LOOK] if "ask_popeye" in str(model_replies[0]) else []), *model_replies), Writer(*writer_replies)
    return m, w, Harness(m, config_for(preset, **settings)[1], writer=w).session()


def test_popeye_writes_the_reply_when_it_passes():
    m, w, s = start([ASK, "YES"], [OK])
    r = s.send("and for legs?")
    assert r.reply == OK and r.source == "writer" and len(m.seen) == 3
    assert "### Context:\n- Goblet Squat" in w.prompts[0] and "### User:\nWhat are good leg exercises with dumbbells?" in w.prompts[0]


def test_second_try_then_qwen_answers_with_the_facts():
    m, w, s = start([ASK, "YES"], [WRONG, OK])
    assert s.send("legs?").reply == OK and len(w.prompts) == 2 and w.params[1].temperature > 0
    m, w, s = start([ASK, "Qwen's answer"], [WRONG, WRONG], writer_fallback=True)
    r = s.send("legs?")
    assert r.reply == "Qwen's answer" and r.source == "model"
    assert "Romanian Deadlift: hamstrings" in m.seen[2][-1]["content"] and WRONG not in str(m.seen)
    assert "ask_popeye" not in str(m.tools[2])


def test_follow_up_sees_popeyes_answer():
    m, w, s = start([ASK, "YES", "ok"], [OK])
    s.send("legs?"); s.send("thanks")
    assert OK in str(m.seen[3])


@pytest.mark.parametrize("text", ["my knee hurts when I squat, what else?", "كيف أؤدي تمرين القرفصاء؟"])
def test_injuries_and_standard_arabic_stay_with_qwen(text):
    m, w, s = start(["ok"], [])
    s.send(text)
    assert "ask_popeye" not in str(m.tools[0])


def test_other_presets_do_not_offer_popeye():
    m = AgentModel("ok")
    Harness(m, config_for("qwen")[1]).session().send("hi")
    assert "ask_popeye" not in str(m.tools[0]) and "ask_popeye" not in str(m.seen[0])


def test_preset_names_both_models():
    spec, cfg = config_for("popeye-qwen")
    assert spec == MODELS["qwen"] and cfg.writer == "hf-gpu:PatrickBLB/popeye-125m-gym-context-sft"


def test_hand_off_reminder_sits_beside_the_message_until_popeye_was_asked():
    m, w, s = start([ASK, "Qwen's answer"], [WRONG, WRONG], writer_fallback=True)
    s.send("legs?")
    asked = [next(x["content"] for x in seen if x["role"] == "user") for seen in m.seen]
    assert "ask_popeye" in asked[0] and "ask_popeye" not in asked[2]


@pytest.mark.parametrize("phrase,question,expect", [
    ("leg exercises with dumbbells", "What are good leg exercises with dumbbells?", "Goblet squat"),
    ("chest exercises with dumbbells", "What are good chest exercises with dumbbells?", "bench press"),
    ("", "ايه أحسن تمارين للكتف؟", "shoulder"),
])
def test_popeye_alone_gets_library_exercises_for_a_description(phrase, question, expect):
    ctx = facts_for(question, kb)
    names = {n for n, _ in exercises_in(ctx, kb)}
    assert 3 <= len(names) <= 8 and expect.lower() in ctx.lower()
    if "dumbbell" in question:
        assert not {"Barbell Squat", "Leg Press", "Leg Extensions", "Wide-Grip Lat Pulldown"} & names


def test_a_described_exercise_is_not_added_when_real_names_were_given():
    assert build_context(["goblet squat"], "", kb, "How do I do a goblet squat for legs?")[1] == ["Goblet Squat"]


def test_hip_flexor_claims_are_checked():
    ctx, names, _ = build_context(["romanian deadlift"], "", kb)
    a = "Push your hips back with soft knees. It's meant to train the hip flexors and joints directly."
    assert "hip flexors" in str(check_answer("How do I do a Romanian deadlift?", a, ctx, names, kb))


def test_qwen_judges_the_answer_before_the_user_sees_it():
    m, w, s = start([ASK, "NO", "YES"], [OK, OK + " Rest well."])
    r = s.send("legs?")
    assert r.reply == OK + " Rest well." and r.source == "writer"
    assert "rejected by Qwen" in str(s.writer_log[0]["tries"][0]["problems"])
    judged = m.seen[2][-1]["content"]
    assert OK in judged and "Goblet Squat: quadriceps" in judged and m.tools[2] is None


def test_popeye_is_not_punished_for_repeating_the_context():
    import torch
    from gym_harness.adapters import GenParams, repetition_settings
    m, w, s = start([ASK, "YES"], [OK])
    s.send("legs?")
    assert w.params[0].penalize_prompt is False
    kw = repetition_settings(GenParams(repetition_penalty=1.2, penalize_prompt=False), prompt_length=2)
    scores = kw["logits_processor"](torch.tensor([[5, 6, 7]]), torch.ones(1, 10))
    assert "repetition_penalty" not in kw and scores[0, 5] == 1 and scores[0, 6] == 1 and scores[0, 7] < 1
    assert repetition_settings(GenParams(repetition_penalty=1.2), 2) == {"repetition_penalty": 1.2}


WRITERS = {"popeye-qwen": "popeye", "qwen-gym-qwen": "qwen-gym", "jais-gym-qwen": "jais-gym"}


@pytest.mark.parametrize("preset,small", WRITERS.items())
def test_qwen_builds_the_context_for_each_small_model(preset, small):
    spec, cfg = config_for(preset)
    assert spec == MODELS["qwen"] and cfg.writer == MODELS[small]
    m, w, s = start([ASK, "YES"], [OK], preset)
    r = s.send("and for legs?")
    assert r.reply == OK and r.source == "writer"
    p = w.prompts[0]
    assert "- Goblet Squat: quadriceps + calves, glutes" in p and "What are good leg exercises with dumbbells?" in p and "and for legs?" not in p


def test_each_small_model_keeps_its_own_prompt_format():
    q, ar, c = "How do I squat?", "ازاي العب سكوات؟", "- Squat: quads"
    chat = lambda msgs: "".join(f"<{m['role']}>{m['content']}" for m in msgs)
    assert writer_prompt(q, c, "chat", chat).startswith("<system>You are a helpful, bilingual")
    en, arabic = writer_prompt(q, c, "jais"), writer_prompt(ar, c, "jais")
    assert "made by 'Inception'" in en and en.endswith("[|AI|]\n### Response :") and c in en and q in en
    assert 'اسمك "جيس"' in arabic and c in arabic  # English facts don't turn it into the English prompt
    assert writer_prompt(q, "", "jais") == __import__("gym_harness.prompt", fromlist=["x"]).JAIS_EN.replace("{user}", q)


def test_the_small_model_answers_even_when_the_checks_fail():
    m, w = AgentModel(LOOK, ASK), Writer(WRONG, WRONG)
    s = Harness(m, config_for("jais-gym-qwen")[1], writer=w).session()
    r = s.send("legs?")
    assert r.reply == WRONG and r.source == "writer" and "Romanian Deadlift" in r.warning


def test_the_small_model_answers_when_no_facts_are_found():
    m, w, s = start([call("ask_popeye", question="How do I stay motivated?", context="")] * 3 + ["YES"], ["Pick a fixed time, start small and keep going every single week."])
    r = s.send("I feel lazy")
    assert r.source == "writer" and "### Context" not in w.prompts[0]


def test_the_better_of_two_failed_answers_is_shown():
    worse = "Hack squat. The Romanian deadlift is an isolation movement for your quads and it trains your chest, so do it."
    m, w, s = start([ASK], [WRONG, worse])
    assert s.send("legs?").reply == WRONG
