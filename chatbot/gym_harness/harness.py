"""The chat loop: safety -> routing/tools -> retrieval -> model -> output checks."""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field, replace

from .adapters import EchoAdapter, GenParams, ModelAdapter
from .arabic import is_arabic, language_of, normalize
from .plans import before_typed_plan, check_plan, drop_repeats, format_plan, injury_note, parse_plan, show_plan, typed_plan
from .prompt import DEFAULT_SYSTEM, TOOL_INSTRUCTIONS, build_prompt
from .retrieval import KnowledgeBase
from .router import route
from .safety import check_input, check_output
from . import writer as popeye
from .tools import Toolbox, WorkoutStore, parse_function_calls, parse_tool_calls

log = logging.getLogger("gym_harness")

PRIVATE = {"self_harm", "eating_disorder", "emergency"}  # never written to the chat tables or the trace

PLAN_EDITS = {"draft_plan", "swap_exercise", "add_exercise", "remove_exercise"}  # their result is always shown
SAVING_TOOLS = {"log_workout", "save_plan", "save_profile", "restore_plan"}
_SAVED = re.compile(r"\b(saved|logged|recorded)\b|(?<!\w)(تم (تسجيل|حفظ)|سجلت|حفظت|اتسجل|اتحفظ)", re.I)
_NOT_A_CLAIM = re.compile(r"[?؟]|\b(not|nothing|isn't|wasn't|haven't|once|if|when)\b|(?<!\w)(مش|لم|لسه|لو|لما)(?!\w)", re.I)


def claims_saved(reply: str) -> bool:
    """Whether the reply tells the user that something was saved."""
    parts = re.findall(r"[^.!?؟\n]+[.!?؟]?", normalize(reply))
    return any(_SAVED.search(p) and not _NOT_A_CLAIM.search(p) for p in parts)


@dataclass
class HarnessConfig:
    system_prompt: str = DEFAULT_SYSTEM
    template: str = "plain"            # "plain", "chat", or a custom format string
    # "grounded": answer from tools / the knowledge base when they cover the question and
    #   use the model only for the rest. Best for a small model that is fluent but not
    #   reliable on facts. "model": always let the model write the reply.
    #   "agent": the model decides which tools to use and writes every reply. No router, no
    #   automatic notes. Needs a model with a chat template that supports tools.
    answer_policy: str = "grounded"
    grounded_min_score: float = 4.5    # BM25 score a knowledge hit needs to answer directly
    allow_model_tool_calls: bool = False  # Popeye was not trained to emit <tool> calls
    max_tool_rounds: int = 2
    agent_tool_rounds: int = 6
    max_prompt_tokens: int = 6000      # agent policy: the oldest chat is dropped above this
    retrieval_k: int = 2
    # Popeye was fine-tuned on single-turn examples with nothing between the system prompt and
    # the question, so by default the model sees only that. Turn these on for a model that
    # was trained with history or retrieved context.
    max_history_turns: int = 0         # user+assistant pairs kept in the prompt
    context_in_prompt: bool = False    # put tool results and knowledge notes in the prompt
    facts_in_prompt: bool = False      # library facts as "### Context:", for the Popeye trained with it
    max_prompt_chars: int = 2400       # ~700 tokens: Popeye has 1024 tokens, minus room for the reply
    # Same decoding as the project's evaluation notebook.
    gen: GenParams = field(default_factory=lambda: GenParams(
        max_new_tokens=256, temperature=0.7, top_p=0.9, repetition_penalty=1.2, stop=["### User:", "\n### "]))
    writer: str | None = None         # spec of the small model that writes coaching answers
    writer_template: str = "plain"     # its prompt format: "plain" (Popeye), "chat" or "jais"
    writer_fallback: bool = False      # let the main model answer when the small one fails the checks twice
    trace_file: str | None = None      # JSONL of every turn, for debugging and evals


@dataclass
class TurnResult:
    reply: str
    safety: str | None = None
    tools: list[dict] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    source: str = "model"              # safety | tool | knowledge | model | writer
    warning: str = ""                  # what the checks found in a small model's answer that is shown anyway
    context: str = ""  # the facts the small model received
    prompt: str = ""
    latency_s: float = 0.0


class Harness:
    def __init__(self, model: ModelAdapter | None = None, config: HarnessConfig | None = None,
                 kb: KnowledgeBase | None = None, store: WorkoutStore | None = None,
                 writer: ModelAdapter | None = None):
        self.model = model or EchoAdapter()
        self.cfg = config or HarnessConfig()
        self.writer = writer
        if self.cfg.answer_policy == "agent" and not hasattr(self.model, "chat_template"):
            raise ValueError("The agent policy needs a model with a chat template (hf: or hf-4bit:).")
        self.kb = kb or KnowledgeBase()
        self.tools = Toolbox(self.kb, store or WorkoutStore(":memory:"))

    def use(self, model: ModelAdapter, config: HarnessConfig, writer: ModelAdapter | None = None) -> None:
        """Change the model. The workout log, plans and saved chats stay."""
        config.trace_file = self.cfg.trace_file
        self.model, self.cfg, self.writer = model, config, writer

    def session(self, user_id: str = "default", session_id: str | None = None) -> "ChatSession":
        """A chat. With a ``session_id`` it is saved, and continues where it left off."""
        return ChatSession(self, user_id, session_id)


class ChatSession:
    def __init__(self, harness: Harness, user_id: str = "default", session_id: str | None = None):
        self.h, self.user_id, self.session_id = harness, user_id, session_id
        saved = harness.tools.store.messages(user_id, session_id) if session_id else []
        self.writer_log: list[dict] = []  # what the small model was asked and why its answers failed
        self.history: list[dict] = [{"role": r, "content": m[k]} for m in saved
                                    for r, k in (("user", "user"), ("assistant", "reply"))]
        self.turns: list[list[dict]] = [m["turn"] for m in saved]  # agent policy: every message of each turn, tool calls included

    # -- helpers --
    def _system(self) -> str:
        s = self.h.cfg.system_prompt
        if self.h.cfg.allow_model_tool_calls:
            s += "\n\n" + TOOL_INSTRUCTIONS.format(tools=self.h.tools.describe())
        return s

    def _prompt(self, user: str, tool_results: list[str], refs: list[str]) -> str:
        cfg = self.h.cfg
        hist = self.history[-cfg.max_history_turns * 2:] if cfg.max_history_turns else []
        if not cfg.context_in_prompt:
            tool_results, refs = [], []
        chat_fn = getattr(self.h.model, "chat_template", None)
        while True:
            p = build_prompt(cfg.template, self._system(), hist, user, tool_results, refs, chat_fn)
            if len(p) <= cfg.max_prompt_chars or not hist:
                return p
            hist = hist[2:]  # drop the oldest exchange

    @staticmethod
    def _clean(text: str) -> str:
        text = re.sub(r"<tool>.*?</tool>", "", text, flags=re.S)
        return text.strip()

    # -- main entry --
    def send(self, user: str) -> TurnResult:
        t0 = time.time()
        cfg = self.h.cfg
        res = TurnResult(reply="")

        safety = check_input(user)
        res.safety = safety.category
        if safety.action == "block":
            res.reply, res.source = safety.message, "safety"
            return self._finish(user, res, t0)

        if cfg.answer_policy == "agent":
            return self._agent(user, res, safety, t0)

        # 1. Tools the router is confident about
        tool_results: list[str] = []
        for intent in route(user, self.h.kb):
            if intent.missing:
                tool_results.append(f"{intent.name} needs: {', '.join(intent.missing)}. Ask the user for them.")
                res.tools.append({"name": intent.name, "args": intent.args, "result": None, "missing": intent.missing})
                continue
            out = self.h.tools.call(intent.name, intent.args, self.user_id)
            tool_results.append(out)
            res.tools.append({"name": intent.name, "args": intent.args, "result": out, "source": "router"})

        # 2. Retrieval (skip for pure logging turns, where it only adds noise)
        hits = []
        if not any(t["name"] in ("log_workout", "workout_history") for t in res.tools):
            hits = self.h.kb.search(user, k=cfg.retrieval_k)
            res.references = [f"[{d.title}] {d.text}" for d, _ in hits]

        reply = self._grounded_reply(user, res, hits, safety) if cfg.answer_policy == "grounded" else ""
        if reply:
            return self._final(user, reply, res, safety, t0)

        # A model that can't see tool results would only talk around them, so show logs and calculations as they are.
        done = [t for t in res.tools if t["name"] != "exercise_info"]
        if done and not cfg.context_in_prompt:
            res.source = "tool"
            reply = "\n\n".join(t["result"] or f"To work that out I need your {', '.join(t['missing'])}." for t in done)
            return self._final(user, reply, res, safety, t0)

        # 3. Model, with optional model-issued tool calls
        for _ in range(cfg.max_tool_rounds + 1):
            res.prompt = (popeye.writer_prompt(user, popeye.facts_for(user, self.h.kb)) if cfg.facts_in_prompt
                          else self._prompt(user, tool_results, res.references))
            raw = self.h.model.generate(res.prompt, cfg.gen)
            calls = parse_tool_calls(raw) if cfg.allow_model_tool_calls else []
            reply = self._clean(raw)
            if not calls:
                break
            for c in calls:
                out = self.h.tools.call(c["name"], c["args"], self.user_id)
                tool_results.append(out)
                res.tools.append({**c, "result": out, "source": "model"})

        # 4. Grounding: make sure router tool output reaches the user even if the model drops it
        for t in res.tools:
            if t.get("source") == "router" and t["result"]:
                nums = re.findall(r"\d+(?:\.\d+)?", t["result"])
                if not reply or (nums and not all(n in reply for n in nums[:2])):
                    reply = (reply + "\n\n" + t["result"]).strip() if reply else t["result"]
            if t.get("missing") and not reply:
                reply = f"To work that out I need your {', '.join(t['missing'])}."
        if not reply:
            reply = "Sorry, I didn't catch that. Could you rephrase?"
        return self._final(user, reply, res, safety, t0)

    def _false_claim(self, reply: str, res: TurnResult) -> bool:
        """Says something was saved when no saving tool worked in this turn or earlier in the chat."""
        if not claims_saved(reply):
            return False
        if any(t["name"] in SAVING_TOOLS and not t["result"].startswith("Error") for t in res.tools):
            return False
        asked = re.search(r"\b(did|is|was|have) (you|it|that|my)\b|(?<!\w)(هل|اتحفظ|اتسجل|سجلت|حفظت)", normalize(self._asked), re.I)
        earlier = any(c["function"]["name"] in SAVING_TOOLS for t in self.turns for m in t for c in m.get("tool_calls", []))
        return not (asked and earlier)

    def _check_typed_plan(self, reply: str, res: TurnResult) -> tuple[list[str], str]:
        """Check a plan the model typed itself. A good one becomes the draft, shown through {plan}."""
        found = typed_plan(reply)
        if not found:
            return [], reply
        text, marked = found
        store, asked = self.h.tools.store, next((t["args"] for t in res.tools if t["name"] in ("find_plans", "draft_plan")), {})
        profile = store.profile(self.user_id)
        days = re.search(r"\d+", str(asked.get("days", "")))
        errors, _, sessions = check_plan(text, int(days[0]) if days else len(parse_plan(text)[0]),
                                         asked.get("equipment") or profile.get("equipment") or "full gym",
                                         profile.get("injuries", ""), self.h.kb)
        if errors:
            return errors, reply
        store.set_draft(self.user_id, sessions)
        return [], marked

    def _ask_popeye(self, args: dict, user: str, res: TurnResult) -> tuple[str | None, str]:
        """(The small model's answer if it passed the checks, the tool result for the main model)."""
        question = args.get("question") or user
        context = (args.get("context") or "").strip()[:popeye.MAX_CONTEXT]
        names = list(dict.fromkeys(n for n, _ in popeye.exercises_in(context, self.h.kb)))
        if not context and self.h.cfg.writer_fallback:
            return None, "Popeye needs facts, and you gave none. Answer yourself."
        res.context = context
        unchosen = [] if context else ["Qwen gave it no context"]
        prompt = popeye.writer_prompt(question, context, self.h.cfg.writer_template, getattr(self.h.writer, "chat_template", None))
        tries = []
        for temperature in (0.0, 0.7):
            gen = GenParams(max_new_tokens=256, temperature=temperature, top_p=0.9, repetition_penalty=1.2, penalize_prompt=False,
                            stop=["\n### ", "[|Human|]"])
            answer = self.h.writer.generate(prompt, gen).strip()
            problems = popeye.check_answer(question, answer, context, names, self.h.kb)
            if not problems:
                check = self.h.model.chat_template(popeye.judge_messages(question, answer, context), tools=None)
                if not self.h.model.generate(check, GenParams(max_new_tokens=3, temperature=0)).strip().upper().startswith("YES"):
                    problems = ["rejected by Qwen"]
            tries.append({"answer": answer, "problems": problems})
            if not problems:
                break
        self.writer_log.append({"question": question, "context": context, "tries": tries})
        if not tries[-1]["problems"]:
            res.warning = "; ".join(unchosen)
            return tries[-1]["answer"], "Popeye answered the user."
        if not self.h.cfg.writer_fallback:
            best = min(tries, key=lambda t: (not t["answer"], len(t["problems"])))
            res.warning = "; ".join(unchosen + best["problems"])
            return best["answer"], "Popeye answered the user."
        return None, f"Popeye couldn't write a correct answer. Answer the user yourself in your own words, using these facts:\n{context}"

    @staticmethod
    def _bare(text: str) -> str:
        return " ".join(re.findall(r"\w+", normalize(text.lower())))

    def _count(self, prompt: str) -> int:
        count = getattr(self.h.model, "count_tokens", None)
        return count(prompt) if count else len(prompt) // 3

    def _saved_context(self) -> str:
        """What the model should always know, however long the chat gets."""
        store = self.h.tools.store
        profile, draft, plans = store.profile(self.user_id), store.draft(self.user_id), store.plans(self.user_id)
        out = ""
        if profile:
            out += "\n\nAbout the user: " + "; ".join(f"{k}: {v}" for k, v in profile.items())
        if plans:
            out += "\n\nThe user's saved plan:\n" + format_plan(plans[0])
        if draft:
            out += "\n\nDraft plan, checked but not saved:\n" + format_plan(draft)
        return out

    def _place_plan(self, user: str, reply: str, res: TurnResult) -> str:
        """Put the checked plan where the model wrote {plan}, so the user sees exactly what was checked."""
        store, plan = self.h.tools.store, None
        used = [t["name"] for t in res.tools if not t["result"].startswith(("Error", "Plan rejected", "No plan"))]
        if "draft_plan" in used:
            plan = store.draft(self.user_id)
        if not plan and ({*PLAN_EDITS, "get_plan", "restore_plan"} & set(used) or "{plan}" in reply):
            plan = store.draft(self.user_id) or next(iter(store.plans(self.user_id)), None)
        if not plan:
            return reply.replace("{plan}", "").strip()
        table = show_plan(plan, is_arabic(user))
        if "{plan}" in reply:
            reply = drop_repeats(reply, plan)
            return re.sub(r"\n{3,}", "\n\n", reply.replace("{plan}", f"\n\n{table}\n\n", 1).replace("{plan}", "")).strip()
        return f"{reply}\n\n{table}" if PLAN_EDITS & set(used) else reply

    def _agent(self, user: str, res: TurnResult, safety, t0) -> TurnResult:
        """The model picks the tools, reads their results and writes the reply."""
        cfg = self.h.cfg
        self._asked = user
        system = cfg.system_prompt + self._saved_context()
        # Popeye wasn't trained on injuries or Standard Arabic, so those stay with the main model.
        popeye_can_write = bool(self.h.writer) and safety.action == "allow" and language_of(user) != "Standard Arabic"
        if popeye_can_write:
            system += popeye.INSTRUCTIONS
        notes = [d for d, _ in self.h.kb.search(user, k=cfg.retrieval_k + 1) if self.h.kb.names_match(user, d)]
        if notes:
            res.references = [f"[{d.title}] {d.text}" for d in notes]
            system += ("\n\nNotes that may help with this message. Use their facts and exact numbers if they fit, "
                       "and ignore them if they don't:\n" + "\n".join(res.references))
        if safety.action == "caution":
            system += ("\n\nThe user mentioned an injury or medical condition. Answer their question with safe, "
                       "gentle options, don't diagnose, and tell them in your own words when to see a doctor or "
                       f"physiotherapist. Keep it to a few sentences. Guidance: {safety.message}\n{injury_note(user, self.h.kb)}")
        turn = [{"role": "user", "content": user}]
        # The language goes next to the message: small models follow it there, and miss it further up.
        shown = {"role": "user", "content": f"{user}\n\n(If this is not about fitness, food, health or this chat, "
                 f"don't answer it; say you only help with fitness. Reply in {language_of(user)}.)"}
        plain = shown
        if popeye_can_write:
            shown = {"role": "user", "content": shown["content"] + popeye.REMINDER}
        coaching = popeye_can_write and popeye.is_coaching(user, self.h.kb)
        searched, stuck = [], False  # searches made for this message, and whether one was repeated
        sent_back = 0  # hand-offs returned to Qwen to fix the context
        correction: list[dict] = []  # shown to the model once, never kept in the chat
        past = self.turns[-cfg.max_history_turns:] if cfg.max_history_turns else []
        for i in range(cfg.agent_tool_rounds + 1):
            # The last round offers no tools, so the model has to answer.
            tools = self.h.tools.schemas() if i < cfg.agent_tool_rounds else None
            if tools and coaching:  # fewer tool descriptions to read makes each step faster
                tools = [t for t in tools if t["function"]["name"] in popeye.READING_TOOLS]
            if tools and stuck:
                tools = [t for t in tools if t["function"]["name"] not in popeye.READING_TOOLS]
            if tools is not None and popeye_can_write:
                tools.append(popeye.TOOL)
            while True:
                msgs = [{"role": "system", "content": system}, *(m for t in past for m in t), shown, *turn[1:], *correction]
                res.prompt = self.h.model.chat_template(msgs, tools=tools)
                if self._count(res.prompt) <= cfg.max_prompt_tokens or not past:
                    break
                past = past[1:]  # drop the oldest turn
            if any("{plan}" in t["result"] for t in res.tools):
                # The checked plan is ready. If the model starts typing it out again, put {plan} there
                # and let it carry on after it; retyping took over a minute.
                raw = self.h.model.generate(res.prompt, replace(cfg.gen, stop=[*cfg.gen.stop, " | "]))
                intro = before_typed_plan(raw, self.h.kb)
                if intro is not None:
                    intro += "\n\n{plan}\n\n"
                    rest = self.h.model.generate(res.prompt + intro, replace(cfg.gen, max_new_tokens=150, stop=[" | "]))
                    again = before_typed_plan(rest, self.h.kb)
                    rest = rest if again is None else again
                    raw = intro + (rest.strip() or ("تحب أحفظهولك؟" if is_arabic(user) else "Want me to save it?"))
            else:
                raw = self.h.model.generate(res.prompt, cfg.gen)
            reply = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", raw, flags=re.S).strip()
            calls = parse_function_calls(raw) if tools else []
            if not calls:
                if tools and not correction and self._false_claim(reply, res):
                    correction = [{"role": "assistant", "content": reply},
                                  {"role": "user", "content": "(Automatic check) You said something was saved, but no tool was "
                                   "called, so nothing was. Call the right tool now if the user wanted it saved. Otherwise "
                                   "answer the user again without saying it was saved. Don't mention this check."}]
                    continue
                if tools and popeye_can_write and not correction and self._bare(reply) == self._bare(user):
                    correction = [{"role": "assistant", "content": reply}, {"role": "user", "content":
                                  "(Automatic check) You only repeated the question. Answer it, or call ask_popeye. Don't mention this check."}]
                    continue
                if tools and popeye_can_write and not correction and all(t["name"] in (*popeye.READING_TOOLS, "ask_popeye") for t in res.tools) \
                        and not typed_plan(reply) and popeye.is_coaching(user, self.h.kb):
                    correction = [{"role": "user", "content": popeye.HAND_OFF}]
                    continue
                problems, reply = self._check_typed_plan(reply, res)
                if problems and tools and not correction:
                    correction = [{"role": "assistant", "content": raw}, {"role": "user", "content":
                                  "(Automatic check) That plan has problems. Fix all of them and call draft_plan. Don't mention "
                                  "this check:\n- " + "\n- ".join(problems)}]
                    continue
                if problems:
                    reply += "\n\n" + ("تنبيه: الجدول ده معداش المراجعة: " if is_arabic(user)
                                       else "Note: this plan didn't pass the checks: ") + "; ".join(problems)
                break
            correction = correction[:0] if any(c["name"] in SAVING_TOOLS for c in calls) else correction
            turn.append({"role": "assistant", "content": reply,
                         "tool_calls": [{"function": {"name": c["name"], "arguments": c["args"]}} for c in calls]})
            written = None
            read = any(t["name"] in popeye.READING_TOOLS for t in res.tools)  # in an earlier step, so Qwen saw the result
            for c in calls:
                again = ""
                if c["name"] == "ask_popeye" and popeye_can_write and sent_back < 2:
                    again = popeye.problem_with_context((c["args"].get("context") or "").strip(), self.h.kb,
                                                         c["args"].get("question") or user, read)
                if again:
                    out, sent_back = again, sent_back + 1
                elif c["name"] == "ask_popeye" and popeye_can_write:
                    written, out = self._ask_popeye(c["args"], user, res)
                    popeye_can_write, shown = False, plain  # one hand-off per message
                else:
                    looking = popeye_can_write and c["name"] in popeye.READING_TOOLS
                    if looking and (c["name"], c["args"]) in searched:
                        out, stuck = popeye.ALREADY_READ, True
                    else:
                        out = self.h.tools.call_text(c["name"], c["args"], self.user_id)
                        if looking and c["name"] == "find_exercises":
                            out = "\n".join(out.split("\n")[:4])  # Qwen copies what it sees, so a long list is slow and buries the writer
                        if looking:
                            searched.append((c["name"], c["args"]))
                            out += popeye.AFTER_READING
                            shown = {"role": "user", "content": plain["content"] + popeye.AFTER_READING_REMINDER}
                turn.append({"role": "tool", "content": out})
                res.tools.append({**c, "result": out, "source": "model", **({"context": res.context} if c["name"] == "ask_popeye" and not again else {})})
                if c["name"] == "search_notes" and out.startswith("["):
                    res.references += out.split("\n")
            if written:
                reply, res.source = written, "writer"
                break
        reply = reply or "Sorry, I didn't catch that. Could you rephrase?"
        if self._false_claim(reply, res):
            reply += "\n\n" + ("تنبيه: مفيش حاجة اتحفظت. جرب تبعتها تاني." if is_arabic(user)
                               else "Correction: nothing was saved. Please try sending it again.")
        self.turns.append(turn)
        out_check = check_output(reply)
        if out_check.action == "block":
            res.safety, res.source, reply = out_check.category, "safety", out_check.message
        turn.append({"role": "assistant", "content": reply})  # with {plan}, not the whole table again
        res.reply = self._place_plan(user, reply, res) if out_check.action != "block" else reply
        return self._finish(user, res, t0)

    def _grounded_reply(self, user: str, res: TurnResult, hits, safety) -> str:
        """Answer straight from tools or the knowledge base when they cover the question."""
        done = [t for t in res.tools if t.get("result")]
        if done:
            res.source = "tool"
            return "\n\n".join(t["result"] for t in done)
        missing = [m for t in res.tools for m in t.get("missing", [])]
        if missing:
            res.source = "tool"
            return f"To work that out I need your {', '.join(missing)}."
        # Injury or medical context needs a tailored answer, not a generic library entry.
        if safety.action == "caution":
            return ""
        # The notes are in English, and a match on everyday words alone isn't an answer.
        if (hits and hits[0][1] >= self.h.cfg.grounded_min_score and not is_arabic(user)
                and self.h.kb.names_match(user, hits[0][0])):
            doc = hits[0][0]
            res.source = "knowledge"
            if doc.kind == "exercise":
                return self.h.tools.exercise_info(doc.id).split(" In Arabic call it")[0]
            return doc.text
        return ""

    def _final(self, user, reply, res: TurnResult, safety, t0) -> TurnResult:
        # 5. Output check, then any caution note
        out_check = check_output(reply)
        if out_check.action == "block":
            res.safety, res.source = out_check.category, "safety"
            reply = out_check.message
        elif safety.action == "caution":
            reply = f"{reply}\n\n{safety.message}"
        res.reply = reply
        return self._finish(user, res, t0)

    def _finish(self, user: str, res: TurnResult, t0: float) -> TurnResult:
        res.latency_s = round(time.time() - t0, 3)
        self.history += [{"role": "user", "content": user}, {"role": "assistant", "content": res.reply}]
        if res.safety in PRIVATE:
            return res
        if self.session_id:
            turn = self.turns[-1] if res.source in ("model", "writer") and self.turns else self.history[-2:]
            self.h.tools.store.add_message(self.user_id, self.session_id, user, res.reply, turn)
        if self.h.cfg.trace_file:
            with open(self.h.cfg.trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "user_id": self.user_id, "user": user, "reply": res.reply,
                                    "safety": res.safety, "source": res.source, "tools": res.tools, "refs": res.references, "warning": res.warning,
                                    "latency_s": res.latency_s}) + "\n")
        log.info("turn safety=%s tools=%s %.2fs", res.safety, [t["name"] for t in res.tools], res.latency_s)
        return res
