import json
import threading
import urllib.request

from gym_harness import Harness
from gym_harness.presets import config_for
from gym_harness.server import make_server
from gym_harness.tools import WorkoutStore
from test_agent import AgentModel, call
from test_plans import GOOD


def session(store, *replies, sid="s1", user="u1", **over):
    m = AgentModel(*replies)
    return m, Harness(m, config_for("qwen", **over)[1], store=store).session(user, sid)


def test_follow_up_works_after_a_restart(tmp_path):
    db = tmp_path / "w.db"
    _, s = session(WorkoutStore(db), call("one_rep_max", weight="100", reps="5"), "116.7 kg")
    s.send("max for 100x5?")
    m, s = session(WorkoutStore(db), "Yes")
    s.send("are you sure?")
    assert [x["role"] for x in m.seen[0]] == ["system", "user", "assistant", "tool", "assistant", "user"]


def test_chats_do_not_mix():
    st = WorkoutStore(":memory:")
    session(st, "a")[1].send("one")
    for kw in ({"sid": "s2"}, {"user": "u2"}):
        m, s = session(st, "b", **kw)
        s.send("two")
        assert len(m.seen[0]) == 2


def test_crisis_messages_are_not_stored(tmp_path):
    st, trace = WorkoutStore(":memory:"), tmp_path / "t.jsonl"
    _, s = session(st, "hello")
    s.h.cfg.trace_file = str(trace)
    for t in ("I want to die", "I have chest pain when I run", "how do I make myself throw up after eating", "hi"):
        s.send(t)
    assert [r["user"] for r in st.messages("u1", "s1")] == ["hi"]
    assert [json.loads(x)["user"] for x in trace.read_text().splitlines()] == ["hi"]


def test_profile_and_plan_are_always_shown_and_oldest_chat_goes_first():
    st = WorkoutStore(":memory:")
    m, s = session(st, *["word " * 300] * 6, max_prompt_tokens=3200)
    s.h.tools.save_profile(goal="get stronger", user_id="u1")
    s.h.tools.draft_plan(plan=GOOD, days=2, equipment="full gym", user_id="u1"); s.h.tools.save_plan(user_id="u1")
    for i in range(6):
        s.send(f"message {i}")
    last = m.seen[-1]
    assert "get stronger" in last[0]["content"] and "Romanian deadlift | 3 | 8-10 | 150" in last[0]["content"]
    text = json.dumps(last)
    assert "message 0" not in text and "message 4" in text and last[1]["role"] == "user"


def test_checked_plan_is_inserted_in_the_reply():
    d = call("draft_plan", plan=GOOD, days="2", equipment="full gym")
    st = WorkoutStore(":memory:")
    _, s = session(st, d, "Here you go:\n{plan}\nWant me to save it?")
    r = s.send("2 day plan please")
    assert "| Barbell back squat | 3 | 5-8 | 180 s |" in r.reply and "{plan}" not in r.reply
    assert r.reply.endswith("Want me to save it?") and st.messages("u1", "s1")[0]["reply"] == r.reply


def test_plan_is_shown_even_if_the_model_forgets_to_place_it():
    d = call("draft_plan", plan=GOOD, days="2", equipment="full gym")
    assert "| Leg curl | 3 |" in session(WorkoutStore(":memory:"), d, "Done!")[1].send("plan").reply


def test_plan_marker_without_a_plan_is_removed():
    assert session(WorkoutStore(":memory:"), "Sure {plan}")[1].send("x").reply == "Sure"


def test_server_history_reset_and_new_chat_keep_the_user():
    st = WorkoutStore(":memory:")
    m = AgentModel(call("log_workout", exercise="squat", sets="1", reps="5", weight="100"), "saved", call("workout_history"), "there")
    srv = make_server(Harness(m, config_for("qwen")[1], store=st), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def post(path, **body):
        req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())

    def hist(sid):
        return json.loads(urllib.request.urlopen(f"{url}/api/history?session_id={sid}&user_id=me").read())["messages"]

    sid = post("/api/chat", message="squatted 100", user_id="me")["session_id"]
    assert hist(sid) == [{"user": "squatted 100", "reply": "saved"}]
    post("/api/reset", session_id=sid, user_id="me")
    assert hist(sid) == []
    r = post("/api/chat", message="what did I do", user_id="me")
    assert r["session_id"] != sid and "100 kg" in r["tools"][0]["result"]
    srv.shutdown()


TYPED = "Here you go:\n\n**Anterior**\n- Squat | 3 sets | 5-8 reps | 180s rest\n- Bench press | 3 sets | 8-12 reps | 120s\n\n" \
        "**Posterior**\n- RDL | 3 sets | 8-10 reps | 150s\n- Lat pulldown | 3 sets | 8-12 reps | 120s\n\nSave it?"


def test_a_plan_typed_without_the_checker_is_checked_and_can_be_saved():
    _, s = session(WorkoutStore(":memory:"), TYPED)
    r = s.send("2 day plan")
    assert "| Barbell back squat | 3 | 5-8 | 180 s |" in r.reply and "- Squat" not in r.reply
    assert r.reply.startswith("Here you go:") and r.reply.endswith("Save it?")
    assert s.h.tools.save_plan(user_id="u1") == "Plan saved."


def test_a_bad_typed_plan_goes_back_to_the_model():
    m, s = session(WorkoutStore(":memory:"), TYPED.replace("RDL", "Moon hinge"), TYPED)
    assert "Romanian deadlift" in s.send("2 day plan").reply
    assert "Moon hinge" in m.seen[1][-1]["content"]


def test_a_typed_plan_that_stays_bad_is_flagged():
    bad = TYPED.replace("RDL", "Moon hinge")
    r = session(WorkoutStore(":memory:"), bad, bad)[1].send("2 day plan")
    assert "Moon hinge" in r.reply and "didn't pass" in r.reply


def test_model_is_stopped_from_retyping_a_checked_plan():
    class Stops(AgentModel):
        def generate(self, prompt, params):
            self.prompts = getattr(self, "prompts", []) + [prompt]
            text = super().generate(prompt, params)
            for x in params.stop:
                text = text.split(x)[0]
            return text

    find = call("find_plans", split="anterior posterior", days="4", equipment="full gym")
    m = Stops(find, "Here it is:\n\n**Anterior A**\n- Barbell back squat | 4 | 5-8 | 180", "Want me to save it?")
    r = Harness(m, config_for("qwen")[1]).session("u1").send("4 day anterior posterior plan, full gym")
    assert m.prompts[2].endswith("Here it is:\n\n{plan}\n\n")
    assert r.reply.startswith("Here it is:\n\n**Anterior A**") and r.reply.endswith("Want me to save it?")
    assert r.reply.count("Anterior A") == 1


def test_a_second_attempt_to_retype_the_plan_is_dropped():
    find = call("find_plans", split="anterior posterior", days="4", equipment="full gym")
    for ask, end in (("4 day anterior posterior plan", "Want me to save it?"), ("عايز جدول امامي خلفي ٤ ايام", "تحب أحفظهولك؟")):
        m = AgentModel(find, "Here it is:\n\nAnterior A\n- Barbell back squat", "Anterior A\nBarbell back squat")
        r = Harness(m, config_for("qwen")[1]).session("u1").send(ask)
        assert r.reply.count("Anterior A") == 1 and r.reply.endswith(end)


def test_plan_repeated_in_other_formats_is_removed():
    from gym_harness.plans import drop_repeats
    plan = [{"name": "Day A", "exercises": [{"exercise": "Leg curl", "sets": 3, "reps": "8", "rest": 60}]}]
    text = "جدولك:\n{plan}\nDay A:\n- Leg curl: 3 مجموعات، 8 عدة\n- **Day A:** رجل\nLeg curl is good for hamstrings.\nأحفظه؟"
    assert drop_repeats(text, plan) == "جدولك:\n{plan}\nLeg curl is good for hamstrings.\nأحفظه؟"


def test_exercise_info_gives_the_arabic_name():
    from test_plans import tb
    assert "سكوات" in tb().exercise_info("back squat")
