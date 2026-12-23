"""Prompt building.

Your SFT data used some prompt format. Match it here, or the model will see text
that looks nothing like its training data. Four options:

* ``template="chat"``: use the tokenizer's chat template (best if you trained with one).
* ``template="plain"``: the ``### System / ### User / ### Assistant`` format below, which is
  exactly what Popeye was fine-tuned on.
* ``template="popeye"``: the same, with the notes as a ``### Context:`` block of catalog lines, which is
  what POPEYE v2 was fine-tuned on (``ContextPrompt`` in ``src/popeye/training/context_sft.py``).
* A custom format string with ``{system}``, ``{context}``, ``{history}`` and ``{user}``.
"""
from __future__ import annotations

# The exact system prompt Popeye's SFT data was tokenized with
# (notebooks/popeye_excercise_pretraining2_finetuning.ipynb, cell 35).
DEFAULT_SYSTEM = (
    "You are a helpful, bilingual (English / Egyptian Arabic) "
    "gym and fitness coach. "
    "Answer clearly, safely, and in the same language and style "
    "as the question."
)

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


def render_catalog(lines: list[str]) -> str:
    """POPEYE v2's context block. Left out entirely, blank line included, when there is nothing in it."""
    return "### Context:\n" + "\n".join(lines) + "\n\n" if lines else ""


def build_prompt(template: str, system: str, history: list[dict], user: str, tool_results: list[str],
                 references: list[str], chat_fn=None) -> str:
    # POPEYE v2 only knows catalog lines as context: tool results are left out (the grounded policy shows them itself).
    context = render_catalog(references) if template == "popeye" else render_context(tool_results, references)
    if template == "chat":
        if chat_fn is not None:
            sys = system + ("\n\n" + context.strip() if context else "")
            msgs = [{"role": "system", "content": sys}, *history, {"role": "user", "content": user}]
            rendered = chat_fn(msgs)
            if rendered:
                return rendered
        template = "plain"  # model has no chat template: fall back
    fmt = PLAIN if template in ("plain", "popeye") else template
    return fmt.format(system=system, context=context, history=render_history(history), user=user)
