"""Qwen reads the knowledge base and writes the small model's context. Code only checks it and sends mistakes back."""
from gym_harness import Harness
from gym_harness.presets import config_for
from gym_harness.writer import TOOL
from test_agent import AgentModel, call
from test_writer import Writer

Q = "عايز تمارين كتف"
LOOK = call("find_exercises", muscle="shoulders")
FACTS = "- Dumbbell Shoulder Press: shoulders + triceps (dumbbell)\n- Side Lateral Raise: side delts (dumbbell)"
ANSWER = "ابدأ بضغط كتف دمبل، وبعده رفرفة جانبي. اعمل 3 مجموعات من 10 عدات وخلي ضهرك مفرود."


def ask(context, question=Q):
    return call("ask_popeye", question=question, context=context)


def run(replies, answers=(ANSWER,)):
    m, w = AgentModel(*replies), Writer(*answers)
    s = Harness(m, config_for("popeye-qwen")[1], writer=w).session()
    return m, w, s.send(Q)


def test_the_tool_takes_the_context_qwen_wrote():
    assert set(TOOL["function"]["parameters"]["required"]) == {"question", "context"}


def test_popeye_receives_exactly_what_qwen_wrote():
    m, w, r = run([LOOK, ask(FACTS), "YES"])
    assert f"### Context:\n{FACTS}\n\n### User:\n{Q}" in w.prompts[0]
    assert r.reply == ANSWER and r.source == "writer" and r.warning == "" and r.tools[-1]["context"] == FACTS


def test_qwen_must_read_the_knowledge_base_first():
    m, w, r = run([ask(FACTS), LOOK, ask(FACTS), "YES"])
    assert "find_exercises" in m.seen[1][-1]["content"] and len(w.prompts) == 1 and r.source == "writer"


def test_reading_and_handing_off_in_one_step_does_not_count():
    m, w, r = run([LOOK + ask(FACTS), ask(FACTS), "YES"])
    assert "Not sent" in m.seen[1][-1]["content"] and len(w.prompts) == 1


def test_mistakes_in_the_context_go_back_to_qwen():
    for bad, why in [("", "empty"), ("- Moon Press: shoulders (dumbbell)", "Moon Press"),
                     ("- Dumbbell Incline Row: upper back (dumbbell)", "Dumbbell Incline Row"),
                     ("- Side Lateral Raise: chest (dumbbell)", "Side Lateral Raise"), ("- Side Lateral Raise: x " * 200, "long")]:
        m, w, r = run([LOOK, ask(bad), ask(FACTS), "YES"])
        assert why in m.seen[2][-1]["content"] and len(w.prompts) == 1 and FACTS in w.prompts[0]


def test_notes_can_be_part_of_the_context():
    text = FACTS + "\n- For muscle gain, train each muscle about twice a week and sleep 7 to 9 hours."
    m, w, r = run([LOOK, ask(text), "YES"])
    assert text in w.prompts[0]


def test_popeye_still_writes_after_two_returns_and_the_user_is_told():
    m, w, r = run([LOOK, ask(""), ask(""), ask(""), "YES"])
    assert r.source == "writer" and "### Context" not in w.prompts[0] and "no context" in r.warning


def test_names_are_not_read_across_lines():
    from test_writer import kb
    from gym_harness.writer import exercises_in
    text = "- Goblet Squat: quadriceps (dumbbell)\n- Romanian Deadlift: hamstrings (barbell)"
    assert [n for n, _ in exercises_in(text, kb)] == ["Goblet Squat", "Romanian Deadlift"]


def test_after_reading_qwen_is_told_to_hand_off():
    m, w, r = run([LOOK, ask(FACTS), "YES"])
    assert "ask_popeye" in m.seen[1][-1]["content"]
    beside = [next(x["content"] for x in seen if x["role"] == "user") for seen in m.seen[:2]]
    assert "read the library" in beside[0] and "read the library" not in beside[1]


def test_the_same_search_again_is_refused_and_searching_is_taken_away():
    m, w, r = run([LOOK, LOOK, ask(FACTS), "YES"])
    assert "already" in m.seen[2][-1]["content"] and "Side Lateral Raise" not in m.seen[2][-1]["content"]
    offered = {t["function"]["name"] for t in m.tools[2]}
    assert "find_exercises" not in offered and "ask_popeye" in offered
    assert r.reply == ANSWER and r.source == "writer"


def test_different_searches_are_still_allowed():
    m, w, r = run([LOOK, call("find_exercises", muscle="shoulders", equipment="dumbbells"), ask(FACTS), "YES"])
    assert "already" not in m.seen[2][-1]["content"] and "find_exercises" in str(m.tools[2])


def test_repeating_the_question_is_not_an_answer():
    m, w, r = run([LOOK, Q + "؟", ask(FACTS), "YES"])
    assert r.reply == ANSWER


def test_the_list_qwen_reads_is_short():
    m, w, r = run([LOOK, ask(FACTS), "YES"])
    assert m.seen[1][-1]["content"].count("\n- ") < 4


def test_a_context_with_too_many_exercises_goes_back():
    from test_writer import kb
    from gym_harness.retrieval import short_entry
    many = "\n".join(short_entry(e) for e in kb.exercises.values() if e["muscles"][0] == "front delts" and e["category"] == "strength")
    m, w, r = run([LOOK, ask("\n".join(many.split("\n")[:9])), ask(FACTS), "YES"])
    assert "at most 4" in m.seen[2][-1]["content"]


def test_a_line_about_a_real_exercise_is_not_called_unknown():
    text = FACTS + "\n- Cues for Dumbbell Shoulder Press: keep your back on the pad and press with your shoulders (dumbbell)"
    m, w, r = run([LOOK, ask(text), "YES"])
    assert text in w.prompts[0]


def test_qwen_answering_a_coaching_question_itself_is_sent_to_the_hand_off():
    m, w, r = run(["كلام ملوش علاقة بالسؤال خالص يا بطل", LOOK, ask(FACTS), "YES"])
    assert r.reply == ANSWER and r.source == "writer"


def test_qwen_still_answers_everything_else_itself():
    m, w = AgentModel("أهلا بيك!"), Writer()
    s = Harness(m, config_for("popeye-qwen")[1], writer=w).session()
    assert s.send("السلام عليكم").reply == "أهلا بيك!" and len(m.seen) == 1


def test_plan_and_log_messages_are_not_coaching():
    from test_writer import kb
    from gym_harness.writer import is_coaching
    for text in ("add bench press to my plan", "عايز جدول للصدر والضهر", "I benched 80kg for 5, log it", "لعبت بنش 60 كيلو"):
        assert not is_coaching(text, kb), text
    for text in (Q, "عايز اكبر عضلات الصدر", "how do I do a goblet squat?"):
        assert is_coaching(text, kb), text


def test_a_failed_check_is_kept_in_the_trace(tmp_path):
    import json
    m, w = AgentModel(LOOK, ask(FACTS)), Writer("كلام قصير", "كلام قصير")
    cfg = config_for("popeye-qwen")[1]
    cfg.trace_file = str(tmp_path / "t.jsonl")
    r = Harness(m, cfg, writer=w).session().send(Q)
    assert r.warning and json.loads((tmp_path / "t.jsonl").read_text())["warning"] == r.warning


def test_the_page_does_not_show_checks_or_tools():
    from gym_harness.server import STATIC
    page = STATIC.read_text(encoding="utf-8")
    assert "checks found" not in page and '"tools: "' not in page


def test_exercise_questions_come_with_the_knowledge_tools_only():
    m, w, r = run([LOOK, ask(FACTS), "YES"])
    assert {t["function"]["name"] for t in m.tools[0]} == {"find_exercises", "exercise_info", "search_notes", "ask_popeye"}


def test_everything_else_keeps_all_the_tools():
    for text in ("swap the squat for something else", "بدل السكوات بتمرين تاني", "I squatted 3 sets of 5 today", "عايز جدول للصدر", "hi"):
        m = AgentModel("ok", "ok")
        Harness(m, config_for("popeye-qwen")[1], writer=Writer()).session().send(text)
        assert {"swap_exercise", "log_workout", "draft_plan"} <= {t["function"]["name"] for t in m.tools[0]}, text
