"""The chat loop: safety -> routing/tools -> retrieval -> model -> output checks."""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

from .adapters import EchoAdapter, GenParams, ModelAdapter
from .arabic import is_arabic
from .prompt import DEFAULT_SYSTEM, TOOL_INSTRUCTIONS, build_prompt
from .retrieval import KnowledgeBase
from .router import route
from .safety import check_input, check_output
from .tools import Toolbox, WorkoutStore, parse_function_calls, parse_tool_calls

log = logging.getLogger("gym_harness")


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
    agent_tool_rounds: int = 4
    retrieval_k: int = 2
    # Popeye was fine-tuned on single-turn examples with nothing between the system prompt and
    # the question, so by default the model sees only that. Turn these on for a model that
    # was trained with history or retrieved context.
    max_history_turns: int = 0         # user+assistant pairs kept in the prompt
    context_in_prompt: bool = False    # put tool results and knowledge notes in the prompt
    max_prompt_chars: int = 2400       # ~700 tokens: Popeye has 1024 tokens, minus room for the reply
    # Same decoding as the project's evaluation notebook.
    gen: GenParams = field(default_factory=lambda: GenParams(
        max_new_tokens=256, temperature=0.7, top_p=0.9, repetition_penalty=1.2, stop=["### User:", "\n### "]))
    trace_file: str | None = None      # JSONL of every turn, for debugging and evals


@dataclass
class TurnResult:
    reply: str
    safety: str | None = None
    tools: list[dict] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    source: str = "model"              # safety | tool | knowledge | model
    prompt: str = ""
    latency_s: float = 0.0


class Harness:
    def __init__(self, model: ModelAdapter | None = None, config: HarnessConfig | None = None,
                 kb: KnowledgeBase | None = None, store: WorkoutStore | None = None):
        self.model = model or EchoAdapter()
        self.cfg = config or HarnessConfig()
        if self.cfg.answer_policy == "agent" and not hasattr(self.model, "chat_template"):
            raise ValueError("The agent policy needs a model with a chat template (hf: or hf-4bit:).")
        self.kb = kb or KnowledgeBase()
        self.tools = Toolbox(self.kb, store or WorkoutStore(":memory:"))

    def session(self, user_id: str = "default") -> "ChatSession":
        return ChatSession(self, user_id)


class ChatSession:
    def __init__(self, harness: Harness, user_id: str = "default"):
        self.h, self.user_id = harness, user_id
        self.history: list[dict] = []
        self.turns: list[list[dict]] = []  # agent policy: every message of each turn, tool calls included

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

        # 3. Model, with optional model-issued tool calls
        for _ in range(cfg.max_tool_rounds + 1):
            res.prompt = self._prompt(user, tool_results, res.references)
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

    def _agent(self, user: str, res: TurnResult, safety, t0) -> TurnResult:
        """The model picks the tools, reads their results and writes the reply."""
        cfg = self.h.cfg
        system = cfg.system_prompt
        if safety.action == "caution":
            system += ("\n\nThe user mentioned an injury or medical condition. Answer their question with safe, "
                       "gentle options, don't diagnose, and tell them in your own words when to see a doctor or "
                       f"physiotherapist. Guidance: {safety.message}")
        turn = [{"role": "user", "content": user}]
        past = self.turns[-cfg.max_history_turns:] if cfg.max_history_turns else []
        for i in range(cfg.agent_tool_rounds + 1):
            # The last round offers no tools, so the model has to answer.
            tools = self.h.tools.schemas() if i < cfg.agent_tool_rounds else None
            while True:
                msgs = [{"role": "system", "content": system}, *(m for t in past for m in t), *turn]
                res.prompt = self.h.model.chat_template(msgs, tools=tools)
                if len(res.prompt) <= cfg.max_prompt_chars or not past:
                    break
                past = past[1:]  # drop the oldest turn
            raw = self.h.model.generate(res.prompt, cfg.gen)
            reply = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", raw, flags=re.S).strip()
            calls = parse_function_calls(raw) if tools else []
            if not calls:
                break
            turn.append({"role": "assistant", "content": reply,
                         "tool_calls": [{"function": {"name": c["name"], "arguments": c["args"]}} for c in calls]})
            for c in calls:
                out = self.h.tools.call_text(c["name"], c["args"], self.user_id)
                turn.append({"role": "tool", "content": out})
                res.tools.append({**c, "result": out, "source": "model"})
                if c["name"] == "search_notes" and out.startswith("["):
                    res.references += out.split("\n")
        reply = reply or "Sorry, I didn't catch that. Could you rephrase?"
        self.turns.append(turn)
        out_check = check_output(reply)
        if out_check.action == "block":
            res.safety, res.source, reply = out_check.category, "safety", out_check.message
        turn.append({"role": "assistant", "content": reply})
        res.reply = reply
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
                return self.h.tools.exercise_info(doc.id)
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
        if self.h.cfg.trace_file:
            with open(self.h.cfg.trace_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), "user_id": self.user_id, "user": user, "reply": res.reply,
                                    "safety": res.safety, "source": res.source, "tools": res.tools, "refs": res.references,
                                    "latency_s": res.latency_s}) + "\n")
        log.info("turn safety=%s tools=%s %.2fs", res.safety, [t["name"] for t in res.tools], res.latency_s)
        return res
