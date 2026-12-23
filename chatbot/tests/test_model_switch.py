"""Switching between the project's fine-tuned models, from the command line and the web page."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from gym_harness import Harness
from gym_harness.presets import CHOICES, DEFAULT, MODELS, config_for
from gym_harness.prompt import JAIS_AR, JAIS_EN
from gym_harness.server import make_server
from test_presets import ChatModel

TUNED = ["popeye", "qwen-gym", "jais-gym"]


def session(name, *replies):
    m = ChatModel(*replies)
    return m, Harness(m, config_for(name)[1]).session()


def test_the_three_models_point_at_the_teams_versions():
    assert MODELS["popeye"] == "hf-gpu:PatrickBLB/popeye-125m-gym-context-sft"
    assert MODELS["qwen-gym"] == "lora:PatrickBLB/qwen2.5-0.5b-instruct-gym-lora"
    assert MODELS["jais-gym"] == "jais:PatrickBLB/jais-256m-chat-gym-lora"
    assert list(CHOICES) == ["popeye-qwen", "qwen-gym-qwen", "jais-gym-qwen"]
    assert list(CHOICES.values()) == ["POPEYE 125M", "Qwen2.5 0.5B", "JAIS 256M"] and DEFAULT in CHOICES


@pytest.mark.parametrize("name", TUNED)
def test_the_model_itself_answers_coaching_questions(name):
    m, s = session(name, "my own answer")
    r = s.send("how much protein do I need")
    assert r.reply == "my own answer" and r.source == "model" and len(m.prompts) == 1


@pytest.mark.parametrize("name", TUNED)
def test_logging_and_safety_still_work(name):
    m, s = session(name, "made-up squat advice")
    r = s.send("log squat 3x5 at 100kg")
    assert "3x5" in r.reply and "made-up" not in r.reply and r.source == "tool"
    assert s.send("I have chest pain when I lift").source == "safety"


def test_jais_gets_its_training_prompt_in_both_languages():
    m, s = session("jais-gym", "a", "b")
    s.send("How do I {squat}?"); s.send("ازاي العب سكوات؟")
    assert m.prompts[0] == JAIS_EN.replace("{user}", "How do I {squat}?") and "made by 'Inception'" in m.prompts[0]
    assert m.prompts[1] == JAIS_AR.replace("{user}", "ازاي العب سكوات؟") and m.prompts[1].endswith("[|AI|]\n### Response :")


def test_qwen_gym_gets_its_training_system_prompt():
    m, s = session("qwen-gym", "a")
    s.send("How do I squat?")
    assert m.prompts[0] == ("<system> You are a helpful, bilingual (English / Egyptian Arabic) gym and fitness coach. Answer clearly, "
                            "safely, and in the same language and style as the question.\n<user> How do I squat?")


def test_popeye_gets_facts_in_its_training_format():
    m, s = session("popeye", "a", "b")
    s.send("How do I do a Romanian deadlift?"); s.send("I feel lazy today")
    assert "### Context:\n- Romanian Deadlift: hamstrings + calves, glutes" in m.prompts[0]
    assert "### Context" not in m.prompts[1]


@pytest.fixture
def web():
    loaded = []

    def load(name, model=None):
        if name == "jais-gym-qwen":
            raise RuntimeError("no memory")
        loaded.append((name, "kept" if model else "new"))
        return model or ChatModel(*[f"from {name}"] * 5), config_for(name)[1], None

    h = Harness(ChatModel("from qwen-gym"), config_for("qwen-gym")[1])
    srv = make_server(h, port=0, model="qwen-gym", load=load)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}{path}", json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    yield call, loaded
    srv.shutdown(); srv.server_close()


def test_web_lists_models_and_switches(web):
    call, loaded = web
    _, j = call("/api/models")
    assert j["current"] == "qwen-gym" and [m["id"] for m in j["models"]] == ["qwen-gym", *CHOICES]
    chat = {"message": "I feel lazy today", "session_id": "s", "user_id": "u"}
    assert call("/api/chat", chat)[1]["reply"] == "from qwen-gym"
    assert call("/api/model", {"model": "popeye-qwen"}) == (200, {"current": "popeye-qwen"})
    r = call("/api/chat", chat)[1]
    assert r["reply"] == "from popeye-qwen" and r["model"] == "popeye-qwen"
    assert [m["reply"] for m in call("/api/history?session_id=s&user_id=u")[1]["messages"]] == ["from qwen-gym", "from popeye-qwen"]
    call("/api/model", {"model": "popeye-qwen"})
    assert loaded == [("popeye-qwen", "new")]  # already loaded: nothing to do
    call("/api/model", {"model": "qwen-gym-qwen"})
    assert loaded[1:] == [("qwen-gym-qwen", "kept")]  # same Qwen, so only the small model is loaded


def test_failed_switch_goes_back_to_the_old_model(web):
    call, loaded = web
    code, j = call("/api/model", {"model": "jais-gym-qwen"})
    assert code == 500 and "no memory" in j["error"] and j["current"] == "qwen-gym"
    assert loaded == [("qwen-gym", "new")]
    assert call("/api/chat", {"message": "I feel lazy today"})[1]["reply"] == "from qwen-gym"


def test_only_listed_models_can_be_loaded(web):
    call, loaded = web
    assert call("/api/model", {"model": "hf:someone/else"})[0] == 400 and loaded == []
