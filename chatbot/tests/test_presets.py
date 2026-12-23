import importlib.util
from pathlib import Path

from gym_harness import Harness
from gym_harness.__main__ import make_parser, settings
from gym_harness.adapters import HFAdapter

spec = importlib.util.spec_from_file_location("run_evals", Path(__file__).parent.parent / "evals" / "run_evals.py")
run_evals = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_evals)


class ChatModel:
    """Canned replies plus a readable chat template; honours stop strings like the real adapters."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def chat_template(self, messages, tools=None):
        return "\n".join(f"<{m['role']}> {m['content']}" for m in messages)

    def generate(self, prompt, params):
        self.prompts.append(prompt)
        text = self.replies.pop(0)
        for s in params.stop:
            text = text.split(s)[0]
        return text


def start(model, *argv):
    _, cfg = settings(make_parser().parse_args(["chat", *argv]))
    return Harness(model, cfg).session()


def test_default_is_the_4bit_larger_model(monkeypatch):
    monkeypatch.delenv("GYM_MODEL", raising=False)
    assert settings(make_parser().parse_args(["chat"]))[0] == "hf-4bit:Qwen/Qwen3.5-4B"


def test_env_variable_switches_back_to_popeye(monkeypatch):
    monkeypatch.setenv("GYM_MODEL", "popeye-lora")
    spec_, cfg = settings(make_parser().parse_args(["chat"]))
    assert spec_ == "lora:AhmedYasserEssam/popeye-fitness-sft-v2-lora"
    m = ChatModel("ok")
    Harness(m, cfg).session().send("I feel lazy today")
    assert m.prompts[0].endswith("### User:\nI feel lazy today\n\n### Assistant:\n")


def test_qwen_sees_earlier_messages():
    m = ChatModel("Nice to meet you.", "You said Tuesdays.")
    s = start(m, "--model", "qwen")
    s.send("I can only train on Tuesdays")
    s.send("which day did I say?")
    assert "<user> I can only train on Tuesdays" in m.prompts[1]


def test_qwen_answers_are_not_cut_at_markdown_headings():
    r = start(ChatModel("Plan:\n### Day 1\nSquats"), "--model", "qwen").send("give me a plan")
    assert "Squats" in r.reply


def test_popeye_still_answers_from_the_library_without_the_model():
    m = ChatModel()
    assert start(m, "--model", "popeye-lora").send("how much protein do I need").source == "knowledge"
    assert not m.prompts


def test_raw_model_spec_keeps_the_popeye_settings():
    spec_, cfg = settings(make_parser().parse_args(["chat", "--model", "lora:some/adapter"]))
    assert spec_ == "lora:some/adapter" and cfg.template == "plain" and cfg.answer_policy == "grounded"


def test_explicit_flags_beat_the_preset():
    m = ChatModel()
    r = start(m, "--model", "qwen", "--policy", "grounded").send("how much protein do I need")
    assert r.source == "knowledge" and not m.prompts
    _, cfg = settings(make_parser().parse_args(
        ["chat", "--model", "qwen", "--temperature", "0", "--history", "0", "--no-context-in-prompt"]))
    assert (cfg.gen.temperature, cfg.max_history_turns, cfg.context_in_prompt) == (0, 0, False)


def test_overrides_do_not_leak_into_the_next_run():
    settings(make_parser().parse_args(["chat", "--model", "qwen", "--temperature", "0"]))
    _, cfg = settings(make_parser().parse_args(["chat", "--model", "qwen"]))
    assert cfg.gen.temperature > 0


def test_chat_template_turns_thinking_off():
    class Tok:
        chat_template = "x"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, tools=None, enable_thinking=True):
            return messages[-1]["content"] + ("<think>" if enable_thinking else "")

    a = HFAdapter.__new__(HFAdapter)
    a.tok = Tok()
    assert a.chat_template([{"role": "user", "content": "hi"}]) == "hi"


def eval_case(source, argv):
    case = {"id": "c", "turns": ["how much protein do I need"], "expect_source": source}
    _, cfg = settings(make_parser().parse_args(["chat", *argv]))
    return run_evals.run_case(ChatModel("answer"), case, cfg)


def test_evals_run_with_the_preset_settings():
    assert eval_case("model", ["--model", "qwen"])["pass"]
    assert not eval_case("model", ["--model", "popeye-lora"])["pass"]
