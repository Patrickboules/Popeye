import pytest

from gym_harness import Harness
from gym_harness.adapters import EchoAdapter
from gym_harness.presets import config_for


def call(name, **args):
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


class AgentModel:
    """Canned replies; records the messages and tools it was shown."""

    def __init__(self, *replies):
        self.replies, self.seen, self.tools = list(replies), [], []

    def chat_template(self, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        self.tools.append(tools)
        return "prompt"

    def generate(self, prompt, params):
        return self.replies.pop(0)


def start(*replies, **overrides):
    m = AgentModel(*replies)
    return m, Harness(m, config_for("qwen", **overrides)[1]).session()


def test_nothing_runs_unless_the_model_asks_for_it():
    m, s = start("Which day was that?")
    r = s.send("log squat 3x5 at 100kg")
    assert r.reply == "Which day was that?" and r.tools == []
    assert s.h.tools.workout_history() == "No workouts logged in that period."


def test_model_logs_a_workout_and_words_the_reply():
    m, s = start(call("log_workout", exercise="squat", sets="3", reps="5", weight="100", unit="kg"), "Saved, strong work!")
    r = s.send("squatted a hundred today, three fives")
    assert r.reply == "Saved, strong work!"
    assert "3x5" in s.h.tools.workout_history() and "100 kg" in s.h.tools.workout_history()
    assert m.seen[1][-1]["role"] == "tool" and "Logged 3x5" in m.seen[1][-1]["content"]


def test_model_can_search_the_notes():
    m, s = start(call("search_notes", query="protein intake"), "Around 2 g per kilo.")
    r = s.send("محتاج بروتين قد ايه؟")
    assert "1.6 to 2.2" in m.seen[1][-1]["content"]
    assert r.references[0].startswith("[Protein intake]")


def test_search_with_no_match_says_so():
    m, s = start(call("search_notes", query="zzzz"), "I'm not sure.")
    s.send("zzzz?")
    assert m.seen[1][-1]["content"] == "No notes found."


def test_model_can_call_two_tools_at_once():
    two = call("one_rep_max", weight="100", reps="5") + "\n" + call("personal_best", exercise="squat")
    m, s = start(two, "done")
    assert [t["name"] for t in s.send("x").tools] == ["one_rep_max", "personal_best"]
    assert "116.7" in m.seen[1][-2]["content"]


def test_bad_arguments_go_back_to_the_model():
    m, s = start(call("maintenance_calories", weight_kg="eighty"), "How tall are you?")
    r = s.send("how many calories should I eat")
    assert m.seen[1][-1]["content"].startswith("Error") and r.reply == "How tall are you?"


def test_later_turns_still_show_the_earlier_tool_call():
    m, s = start(call("one_rep_max", weight="100", reps="5"), "116.7 kg", "Yes")
    s.send("max?")
    s.send("sure?")
    assert [x["role"] for x in m.seen[2]] == ["system", "user", "assistant", "tool", "assistant", "user"]


def test_history_keeps_only_the_configured_number_of_turns():
    m, s = start("a", "b", "c", max_history_turns=1)
    for t in ("one", "two", "three"):
        s.send(t)
    assert [x["content"] for x in m.seen[2][1:]] == ["two", "b", "three"]


def test_endless_tool_calls_stop_and_leak_no_markup():
    m, s = start(*[call("personal_best", exercise="squat")] * 20)
    r = s.send("x")
    assert r.reply and "<" not in r.reply
    assert m.tools[-1] is None and len(m.seen) < 10


def test_half_written_call_is_not_shown_to_the_user():
    _, s = start("Let me check.\n<tool_call>\n<function=personal_best>\n<parameter=exer")
    assert s.send("x").reply == "Let me check."


def test_tool_schemas_have_types_and_required_fields():
    m, s = start("ok")
    s.send("hi")
    fn = {t["function"]["name"]: t["function"]["parameters"] for t in m.tools[0]}["log_workout"]
    assert fn["required"] == ["exercise", "sets", "reps"]
    assert fn["properties"]["weight"]["type"] == "number" and fn["properties"]["sets"]["type"] == "integer"
    assert "user_id" not in fn["properties"]


def test_model_cannot_choose_whose_log_it_writes():
    m, s = start(call("log_workout", exercise="squat", sets="1", reps="1", user_id="someone_else"), "ok")
    s.send("x")
    assert s.h.tools.workout_history(user_id="someone_else").startswith("No workouts")


def test_injury_advice_is_worded_by_the_model():
    m, s = start("Ease off and see a physiotherapist if it lasts.")
    r = s.send("my knee hurts when I squat")
    assert r.safety == "injury" and r.reply == "Ease off and see a physiotherapist if it lasts."
    assert "physiotherapist" in m.seen[0][0]["content"]


def test_emergencies_never_reach_the_model():
    m, s = start("SHOULD NOT APPEAR")
    assert s.send("I have chest pain during my run").source == "safety" and not m.seen


def test_agent_needs_a_model_with_a_chat_template():
    with pytest.raises(ValueError, match="chat template"):
        Harness(EchoAdapter(), config_for("qwen")[1])
