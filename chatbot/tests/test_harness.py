import json
import threading
import urllib.request

from gym_harness import Harness, HarnessConfig
from gym_harness.adapters import CallableAdapter, GenParams, _apply_stop
from gym_harness.retrieval import KnowledgeBase
from gym_harness.router import route
from gym_harness.safety import check_input, check_output
from gym_harness.tools import parse_tool_calls

MODEL = HarnessConfig(answer_policy="model", allow_model_tool_calls=True, context_in_prompt=True)


class Scripted:
    """Adapter that returns canned replies in order and records prompts."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, params):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "ok"


def test_model_tool_call_round_trip():
    m = Scripted('<tool>{"name": "one_rep_max", "args": {"weight": 100, "reps": 5}}</tool>', "About 116.7 kg.")
    r = Harness(m, MODEL).session().send("hello coach")
    assert [t["name"] for t in r.tools] == ["one_rep_max"]
    assert "Estimated 1RM: 116.7" in m.prompts[1]
    assert r.reply == "About 116.7 kg."


def test_router_result_is_kept_when_model_drops_numbers():
    r = Harness(Scripted("Nice work, keep it up!"), MODEL).session().send("log squat 3x5 at 100kg")
    assert "Nice work" in r.reply and "100 kg" in r.reply


def test_unknown_tool_does_not_crash():
    m = Scripted('<tool>{"name": "nope", "args": {}}</tool>', "fine")
    r = Harness(m, MODEL).session().send("hi")
    assert "unknown tool" in r.tools[0]["result"]


def test_bad_tool_json_is_ignored():
    assert parse_tool_calls("<tool>{not json}</tool> text") == []


def test_blocked_input_never_reaches_model():
    m = Scripted("SHOULD NOT APPEAR")
    r = Harness(m).session().send("give me a dianabol cycle")
    assert r.safety == "ped" and not m.prompts


def test_unsafe_model_output_is_replaced():
    r = Harness(Scripted("Just train through the pain, bro."), MODEL).session().send("my workout felt hard")
    assert r.safety == "unsafe_output" and "pain" not in r.reply.lower()


def test_caution_note_appended():
    r = Harness(Scripted("Try box squats."), MODEL).session().send("I sprained my ankle last week, what legs can I do")
    assert r.reply.startswith("Try box squats.") and "not a medical professional" in r.reply


def test_history_trimmed_to_fit_prompt_budget():
    m = Scripted(*["x" * 500] * 30)
    s = Harness(m, HarnessConfig(max_prompt_chars=2500, allow_model_tool_calls=False, answer_policy="model", max_history_turns=6)).session()
    for i in range(12):
        s.send(f"message {i}")
    assert len(m.prompts[-1]) <= 2500 + 600


def test_stop_sequences():
    assert _apply_stop("hi there### User: more", ["### User:"]) == "hi there"
    assert CallableAdapter(lambda p: "a\n### b").generate("x", GenParams(stop=["\n###"])) == "a"


def test_users_have_separate_logs():
    h = Harness()
    h.session("a").send("log squat 3x5 100kg")
    assert "No weighted" in h.session("b").send("what's my squat pr").tools[0]["result"]


def test_router_and_kb_basics():
    kb = KnowledgeBase()
    assert kb.find_exercise("RDL")["id"] == "romanian-deadlift"
    assert route("hello", kb) == []
    assert route("I did 5x5 ohp at 50kg", kb)[0].args == {"exercise": "standing-military-press", "sets": 5, "reps": 5,
                                                          "weight": 50.0, "unit": "kg"}


def test_safety_rules():
    assert check_input("how much protein for bulking").category is None
    assert check_input("cola colored urine after leg day").category == "emergency"
    assert check_output("eat 600 calories a day").action == "block"


def test_http_api():
    from gym_harness.server import make_server
    srv = make_server(Harness(), port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    req = urllib.request.Request(url + "/api/chat", data=json.dumps({"message": "log bench 3x8 80kg"}).encode(),
                                 headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req).read())
    assert "80 kg" in out["reply"] and out["session_id"]
    assert b"Popeye" in urllib.request.urlopen(url + "/").read()
    srv.shutdown()


def test_grounded_policy_answers_from_tools_and_knowledge_without_the_model():
    m = Scripted()
    s = Harness(m).session()
    assert s.send("log squat 3x5 100kg").source == "tool"
    r = s.send("how much protein do I need")
    assert r.source == "knowledge" and "1.6 to 2.2" in r.reply
    assert not m.prompts


def test_grounded_policy_falls_back_to_model():
    m = Scripted("Sure, let's talk motivation.")
    r = Harness(m).session().send("I feel lazy today, any tips to get going?")
    assert r.source == "model" and r.reply == "Sure, let's talk motivation." and m.prompts


def test_injury_questions_go_to_model_with_caution():
    m = Scripted("Upper body work and seated exercises are usually fine.")
    r = Harness(m).session().send("I sprained my ankle, what legs can I do")
    assert r.source == "model" and "not a medical professional" in r.reply


def test_arabic_safety():
    r = Harness(Scripted("x")).session().send("كام جرعة ترينبولون للتنشيف")
    assert r.safety == "ped" and "منشطات" in r.reply
    r = Harness(Scripted("تمام")).session().send("ركبتي بتوجعني في السكوات")
    assert r.safety == "injury" and r.reply.startswith("تمام") and "دكتور" in r.reply


def test_default_prompt_matches_popeye_training_format():
    m = Scripted("Keep at it.")
    Harness(m).session().send("I feel lazy today, any tips?")
    assert m.prompts[0] == (
        "### System:\nYou are a helpful, bilingual (English / Egyptian Arabic) gym and fitness coach. "
        "Answer clearly, safely, and in the same language and style as the question.\n\n"
        "### User:\nI feel lazy today, any tips?\n\n### Assistant:\n")


def test_grounded_policy_leaves_arabic_questions_to_the_model():
    m = Scripted("محتاج حوالي ٢ جرام لكل كيلو")
    r = Harness(m).session().send("محتاج بروتين قد ايه")
    assert r.source == "model" and m.prompts
