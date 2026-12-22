"""Named models, each with the harness settings that suit it.

To change the default model, change ``DEFAULT``. To try a retrained Popeye, point
``MODELS["popeye"]`` at it, or pass its spec directly (``--model lora:<path>``).
"""
from __future__ import annotations

from dataclasses import replace

from .adapters import GenParams
from .harness import HarnessConfig

DEFAULT = "qwen"

MODELS = {
    "qwen": "hf-4bit:Qwen/Qwen3.5-4B",
    "popeye": "lora:AhmedYasserEssam/popeye-fitness-sft-v2-lora",
}

QWEN_SYSTEM = (
    "You are Popeye, a friendly bilingual (English / Egyptian Arabic) gym and fitness coach. "
    "Reply in the same language and dialect as the question, clearly and briefly.\n"
    "You have tools for the user's workout log, for calculations and for searching the gym notes. "
    "Decide yourself when to use them; just talk when none is needed.\n"
    "- Save a workout only when the user reports one or asks you to, and only say it was saved after "
    "the tool confirms it.\n"
    "- Use the calculation tools instead of doing the maths yourself. Ask for details you are missing; "
    "never make them up.\n"
    "- Search the notes before giving specific training or nutrition facts. Keep their numbers exact, "
    "ignore notes that don't fit the question, and explain in your own words.\n"
    "- Give exercise names to tools in English.\n"
    "If you are not sure of a fact, say so instead of guessing."
)


def config_for(name: str, **overrides) -> tuple[str, HarnessConfig]:
    """The model spec and settings for a preset name or a raw spec such as ``hf:<path>``.

    Raw specs get the Popeye settings. Overrides that are ``None`` are ignored; the rest
    replace the preset's value, in ``HarnessConfig`` or in its ``GenParams``.
    """
    if name == "qwen":
        cfg = HarnessConfig(system_prompt=QWEN_SYSTEM, template="chat", answer_policy="agent",
                            max_history_turns=6, context_in_prompt=True, max_prompt_chars=24000,
                            gen=GenParams(max_new_tokens=768, temperature=0.5, top_p=0.9))
    else:
        cfg = HarnessConfig()  # the defaults are Popeye's
    given = {k: v for k, v in overrides.items() if v is not None}
    gen = {k: given.pop(k) for k in list(given) if k in GenParams.__dataclass_fields__}
    return MODELS.get(name, name), replace(cfg, gen=replace(cfg.gen, **gen), **given)
