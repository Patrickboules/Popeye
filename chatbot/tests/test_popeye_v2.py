import re

import pytest

from gym_harness import Harness
from gym_harness.__main__ import make_parser, settings
from gym_harness.adapters import ContextAwareAdapter, GenParams
from gym_harness.prompt import DEFAULT_SYSTEM, build_prompt

SYSTEM = ("### System:\nYou are a helpful, bilingual (English / Egyptian Arabic) gym and fitness coach. "
          "Answer clearly, safely, and in the same language and style as the question.\n\n")


class Scripted:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt, params):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "ok"


def popeye(model, *argv):
    _, cfg = settings(make_parser().parse_args(["chat", "--model", "popeye", *argv]))
    return Harness(model, cfg).session()


def context_of(prompt):
    m = re.search(r"### Context:\n(.*?)\n\n### User:", prompt, re.S)
    return m.group(1) if m else None


def test_popeye_is_v2_and_v1_is_still_there():
    spec, cfg = settings(make_parser().parse_args(["chat", "--model", "popeye"]))
    assert spec == "cad:PatrickBLB/popeye-125m-gym-context-sft@1875cc1353e881ace5141edfef44ab599a1a4f69"
    assert (cfg.template, cfg.context_in_prompt, cfg.model_explains_exercises, cfg.max_history_turns) == ("popeye", True, True, 0)
    assert cfg.gen.max_new_tokens == 256 and cfg.gen.repetition_penalty == 1.2
    spec, cfg = settings(make_parser().parse_args(["chat", "--model", "popeye-v1"]))
    assert spec == "lora:AhmedYasserEssam/popeye-fitness-sft-v2-lora"
    assert (cfg.template, cfg.context_in_prompt, cfg.model_explains_exercises) == ("plain", False, False)
    assert settings(make_parser().parse_args(["chat", "--model", "cad:some/model"]))[1].template == "popeye"


def test_prompt_with_and_without_context():
    lines = ["- Barbell Squat: quadriceps + glutes (barbell)", "- Leg Press: quadriceps (machine)"]
    assert build_prompt("popeye", DEFAULT_SYSTEM, [], "Q?", ["tool says 5"], lines) == (
        SYSTEM + "### Context:\n- Barbell Squat: quadriceps + glutes (barbell)\n- Leg Press: quadriceps (machine)\n\n"
        "### User:\nQ?\n\n### Assistant:\n")
    assert build_prompt("popeye", DEFAULT_SYSTEM, [], "Q?", [], []) == SYSTEM + "### User:\nQ?\n\n### Assistant:\n"


def test_english_how_to_goes_to_the_model_with_the_catalog_entry():
    m = Scripted("Brace and squat.")
    r = popeye(m).send("How do I do a barbell squat?")
    assert r.source == "model" and r.reply == "Brace and squat."
    ctx = context_of(m.prompts[0]).split("\n")
    assert ctx[0] == "- Barbell Squat: quadriceps + calves, glutes, hamstrings, lower back (barbell, beginner, compound)"
    assert ctx[1].startswith("  Steps: 1. This exercise is best performed inside a squat rack")
    assert all(line.startswith("- ") for line in ctx[2:])


def test_arabic_only_question_gets_arabic_context():
    m = Scripted("تمام")
    popeye(m).send("ازاي اعمل سكوات بالبار صح؟")
    ctx = context_of(m.prompts[0])
    assert ctx.startswith("- سكوات بالبار: كوادز + سمانة, مقعدة, هامسترينج, أسفل الضهر (بار)\n  الخطوات: 1. ")
    assert not re.search(r"[A-Za-z]", ctx)


def test_code_switched_question_gets_english_context():
    m = Scripted("تمام")
    popeye(m).send("ازاي اعمل barbell squat صح؟")
    assert context_of(m.prompts[0]).startswith("- Barbell Squat: quadriceps")


def test_muscle_question_gets_short_lines_only():
    m = Scripted("ok")
    popeye(m).send("best exercises for hamstrings")
    ctx = context_of(m.prompts[0])
    assert ctx and "Steps:" not in ctx and all(line.startswith("- ") for line in ctx.split("\n"))


def test_off_topic_has_no_context_block():
    m = Scripted("I only help with fitness.")
    popeye(m).send("What is the capital of France?")
    assert m.prompts[0] == SYSTEM + "### User:\nWhat is the capital of France?\n\n### Assistant:\n"


def test_tools_and_guides_still_answer_without_the_model():
    m = Scripted()
    s = popeye(m)
    assert s.send("log squat 3x5 100kg").source == "tool"
    assert s.send("how much protein do I need").source == "knowledge"
    assert not m.prompts


def test_cad_pass_drops_only_the_context_block():
    with_ctx = SYSTEM + "### Context:\n- A: b (c)\n  Steps: 1. x\n- D: e (f)\n\n### User:\nQ?\n\n### Assistant:\n"
    assert ContextAwareAdapter.without_context(with_ctx) == SYSTEM + "### User:\nQ?\n\n### Assistant:\n"
    plain = SYSTEM + "### User:\nQ?\n\n### Assistant:\n"
    assert ContextAwareAdapter.without_context(plain) == plain


def test_cad_loop_runs_both_prompts_and_penalises_only_generated_tokens():
    torch = pytest.importorskip("torch")

    class Tok:
        eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [3 + (ord(c) % 20) for c in text]

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(map(str, ids))

    class Model:
        device = torch.device("cpu")

        def __init__(self):
            self.calls = []

        def __call__(self, input_ids, past_key_values=None, use_cache=True):
            seen = (past_key_values or 0) + input_ids.shape[1]
            self.calls.append(seen)
            logits = torch.zeros(1, 1, 30)
            # The context pass likes token 5, the plain pass token 6; the prompt is full of token 5 too.
            logits[0, -1, 5 if seen > 60 else 6] = 2.0
            logits[0, -1, 0] = 1.0 if len(self.calls) > 6 else -1.0
            return type("Out", (), {"logits": logits, "past_key_values": seen})()

    a = ContextAwareAdapter.__new__(ContextAwareAdapter)
    a.tok, a.model, a.alpha = Tok(), Model(), 0.5
    a.model.config = type("C", (), {"max_position_embeddings": 1024})()
    prompt = SYSTEM[:20] + "### Context:\n- A: b (c)\n\n### User:\nQ\n\n### Assistant:\n"
    out = a.generate(prompt, GenParams(max_new_tokens=10, repetition_penalty=1.2))
    assert len(a.model.calls) % 2 == 0  # two passes per step
    assert a.model.calls[0] == len(Tok().encode(prompt))
    assert a.model.calls[1] == len(Tok().encode(ContextAwareAdapter.without_context(prompt)))
    # (1.5 * 2) on token 5 beats the plain pass; the prompt's many 5s don't count against it.
    assert out.split()[0] == "5"
