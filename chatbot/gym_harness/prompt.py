"""Prompt building.

Your SFT data used some prompt format. Match it here, or the model will see text
that looks nothing like its training data. Three options:

* ``template="chat"``: use the tokenizer's chat template (best if you trained with one).
* ``template="plain"``: the ``### System / ### User / ### Assistant`` format below, which is
  exactly what Popeye was fine-tuned on.
* ``template="jais"``: the JAIS chat format, in English or Arabic to match the question.
* A custom format string with ``{system}``, ``{context}``, ``{history}`` and ``{user}``.
"""
from __future__ import annotations

from .arabic import is_arabic

# The exact system prompt Popeye's SFT data was tokenized with
# (notebooks/popeye_excercise_pretraining2_finetuning.ipynb, cell 35).
DEFAULT_SYSTEM = (
    "You are a helpful, bilingual (English / Egyptian Arabic) "
    "gym and fitness coach. "
    "Answer clearly, safely, and in the same language and style "
    "as the question."
)

# JAIS's own prompt, as in notebooks/lora_sft_jais_256m_chat.ipynb. The Arabic one is for Arabic questions.
JAIS_EN = ("### Instruction:Your name is 'Jais'. You are a helpful, respectful, and honest bilingual fitness coach, made by "
           "'Inception' in the UAE. Always answer as helpfully as possible, while being safe. Complete the conversation between "
           "[|Human|] and [|AI|]:\n### Input: [|Human|] {user}\n[|AI|]\n### Response :")
JAIS_AR = ('### Instruction:اسمك "جيس". أنت مدرب رياضي مفيد ومحترم وصادق، تم بنائك بواسطة Inception في الإمارات. أجب دائمًا '
           "بأكبر قدر ممكن من المساعدة، مع الحفاظ على البقاء أمناً. أكمل المحادثة بين [|Human|] و[|AI|] :\n"
           "### Input:[|Human|] {user}\n[|AI|]\n### Response :")

TOOL_INSTRUCTIONS = (
    "If you need a tool, reply with only <tool>{{\"name\": \"...\", \"args\": {{...}}}}</tool>. Available tools:\n{tools}"
)

PLAIN = "### System:\n{system}\n\n{context}{history}### User:\n{user}\n\n### Assistant:\n"


def render_history(turns: list[dict], user_tag="### User:", bot_tag="### Assistant:") -> str:
    out = []
    for t in turns:
        tag = user_tag if t["role"] == "user" else bot_tag
        out.append(f"{tag}\n{t['content']}\n\n")
    return "".join(out)


def render_context(tool_results: list[str], references: list[str]) -> str:
    parts = []
    if tool_results:
        parts.append("### Tool results:\n" + "\n".join(tool_results) + "\n\n")
    if references:
        parts.append("### Reference:\n" + "\n".join(references) + "\n\n")
    return "".join(parts)


def build_prompt(template: str, system: str, history: list[dict], user: str, tool_results: list[str],
                 references: list[str], chat_fn=None) -> str:
    context = render_context(tool_results, references)
    if template == "chat":
        if chat_fn is not None:
            sys = system + ("\n\n" + context.strip() if context else "")
            msgs = [{"role": "system", "content": sys}, *history, {"role": "user", "content": user}]
            rendered = chat_fn(msgs)
            if rendered:
                return rendered
        template = "plain"  # model has no chat template: fall back
    if template == "jais":
        template = JAIS_AR if is_arabic(user) else JAIS_EN
    fmt = PLAIN if template == "plain" else template
    return fmt.format(system=system, context=context, history=render_history(history), user=user)
