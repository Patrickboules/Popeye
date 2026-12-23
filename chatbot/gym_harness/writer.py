"""A small model as the writer: Qwen reads the knowledge base and writes the context, the small model answers, code checks both.

The writer is Popeye, JAIS or Qwen2.5 0.5B. Qwen always knows it as "Popeye", the name of the app. The context has the format Popeye was fine-tuned on (``SFTContextAdder`` in ``sft_dataset_builder.py``
and ``ContextPrompt`` in ``context_sft.py``, branch ``feat/context-sft``).
"""
from __future__ import annotations

import re

from .arabic import language_of, normalize
from .plans import ALL, can_do, parse_equipment
from .arabic import is_arabic
from .prompt import DEFAULT_SYSTEM, JAIS_AR, JAIS_EN
from .retrieval import LIFTING, KnowledgeBase, kinds_in, short_entry, steps_of, tokenize

TOOL = {"type": "function", "function": {
    "name": "ask_popeye",
    "description": "Hand the reply to Popeye, the coach who writes the answers about exercises and training. Popeye can't see the "
                   "chat or the library: it knows only the question and the context you write. question: the full question in the "
                   "user's own language, with details from earlier messages; never add a detail the user didn't give."
                   " context: the facts for the answer, written by you from "
                   "what you just read with find_exercises, exercise_info or search_notes. One fact per line. For exercises write "
                   "'- Name: main muscle + helpers (equipment)' with the exact library name; pick the best 3 or 4, never more, when the user wants "
                   "exercises for a muscle. For how to do one exercise add its steps, in the user's language. Add lines from the "
                   "notes when they help, such as sets, rest or building muscle.",
    "parameters": {"type": "object", "properties": {"question": {"type": "string"}, "context": {"type": "string"}},
                   "required": ["question", "context"]}}}
AFTER_READING = ("\n\n(You have read this now. For a coaching question, don't search for it again: write the context from it and call "
                 "ask_popeye.)")
AFTER_READING_REMINDER = ("\n(You have read the knowledge base for this message. For a coaching question, don't write the answer: "
                          "call ask_popeye now with the full question and the context you write from the results below.)")
ALREADY_READ = ("You already made this exact search, and its result is above. Don't search again. For a coaching question, write the "
                "context from that result and call ask_popeye now.")
READING_TOOLS = {"find_exercises", "exercise_info", "search_notes"}
MAX_CONTEXT = 2500  # characters; the smallest writer reads 1,024 tokens

INSTRUCTIONS = """

Popeye writes: for questions about how to do an exercise, which exercises to use, which muscles an exercise works, pairing exercises, or general training advice, don't write the answer yourself. First read the knowledge base (find_exercises, exercise_info, search_notes). Then write the context from what you read and call ask_popeye with it. For everything else (greetings, plans, logging, calculations, food, off-topic messages) reply yourself."""

# Shown beside each message: Qwen skipped the hand-off when it was only in the system prompt.
REMINDER = ("\n(If this asks how to do an exercise, which exercises to do, which muscles one works, or for training advice, "
            "don't write the answer: read the library or notes first, then call ask_popeye with the full question and the context you wrote.)")

_WORDS = {  # muscle words a reply may use, in both languages
    "chest": r"chest|pecs?|صدر", "back": r"upper back|middle back|lats?|traps?|ضهر|ظهر|لاتس|ترابيس", "shoulders": r"shoulders?|delts?|كتف|اكتاف",
    "quads": r"quads?|quadriceps|كوادز|رجل امامي|الاماميه|اماميه", "hamstrings": r"hamstrings?|هامسترينج\w*|خلفيه|رجل خلفي",
    "glutes": r"glutes?|مقعده|جلوتس?", "calves": r"calf|calves|سمانه", "biceps": r"biceps?|باي|بايسبس", "triceps": r"triceps?|تراي|ترايسبس",
    "abs": r"abs|core|abdominals|obliques|بطن|كور", "lower back": r"lower back|اسفل الضهر|قطنيه", "forearms": r"forearms?|سواعد",
    "adductors": r"adductors?|inner thighs?|ضامه", "neck": r"neck|رقبه", "hip flexors": r"hip flexors?",
}
_GROUP_OF = {"quadriceps": "quads", "lats": "back", "upper back": "back", "traps": "back", "upper chest": "chest", "front delts": "shoulders",
             "side delts": "shoulders", "rear delts": "shoulders", "core": "abs", "obliques": "abs", "brachialis": "biceps", "abductors": "glutes"}
_CLAIM = re.compile(r"\b(trains?|works?|targets?|hits?|builds?|(movement|move|exercise|lift) for)\b|بيشتغل|بيستهدف|بيشغل|بيمرن|بيقوي|تمرين ل", re.I)
_HELPERS = re.compile(r"\b(with|while|plus help|assist\w*|help\w*|support\w*|not)\b|مع |بيساعد\w*|كمساعد\w*|مش ", re.I)
# One-word names that are also everyday gym words, so on their own they don't prove which exercise is meant.
_VAGUE = {"bench", "curl", "بنش", "باي", "squat", "سكوات", "deadlift", "lunge", "طعن", "shrug", "dip", "سمانة", "سمانه", "منشار", "press"}


PLACEMENT = {"chat": "{question}\n\nUse only these facts:\n{context}", "jais": "{question}\n\nUse only these facts:\n{context}"}


def writer_prompt(question: str, context: str, template: str = "plain", chat_fn=None) -> str:
    """The prompt in the writer's own training format. Only Popeye was trained with a context block; the
    other two get the facts where they followed them best when we tried it."""
    if template != "plain":
        asked = PLACEMENT[template].format(question=question, context=context) if context else question
        if template == "jais":
            return (JAIS_AR if is_arabic(question) else JAIS_EN).replace("{user}", asked)
        return chat_fn([{"role": "system", "content": DEFAULT_SYSTEM}, {"role": "user", "content": asked}])
    block = f"### Context:\n{context}\n\n" if context else ""
    return f"### System:\n{DEFAULT_SYSTEM}\n\n{block}### User:\n{question}\n\n### Assistant:\n"


def _entry(e: dict, full: bool, arabic: bool = False) -> str:
    name = f"{next(a for a in e['aliases'] if is_arabic(a))} ({e['name']})" if arabic else e["name"]
    line = short_entry(e, name)[:-1]
    if not full:
        return line + ")"
    kind = "isolation" if e["pattern"] == "isolation" else "compound"
    steps = " ".join(f"{i}. {s}" for i, s in enumerate(steps_of(e, arabic), 1))
    return f"{line}, {e['level']}, {kind})\n  Steps: {steps}"


def _asked_groups(text: str) -> list[str]:
    if re.search(r"\blegs?\b|(?<!\w)(?:ال|لل)?(?:رجل|ارجل)(?!\w)", normalize(text.lower())):
        return ["quads", "hamstrings", "glutes", "calves"]
    return _muscles_in(text)


def _group(e: dict) -> str:
    return _GROUP_OF.get(e["muscles"][0], e["muscles"][0])


def _described(text: str, kb: KnowledgeBase, most: int = 6) -> list[dict]:
    """Library exercises for a description such as 'leg exercises with dumbbells', taking turns between muscles."""
    groups, kinds = _asked_groups(text), kinds_in(text)
    kit = parse_equipment(text)
    kit = ALL if kit == {"bodyweight"} and not re.search(r"no equipment|bodyweight|من غير", normalize(text.lower())) else kit
    if kit is not ALL and "dumbbell" in kit:
        kit = kit | {"bench"}  # a plain question about dumbbells doesn't rule out a bench
    lists = [[e for e in kb.exercises.values() if _group(e) == g and e["category"] in kinds and can_do(e, kit)] for g in groups]
    if not groups and kinds != LIFTING:
        lists = [[e for e in kb.exercises.values() if e["category"] in kinds and can_do(e, kit)]]
    out = []
    for i in range(most):
        out += [x[i] for x in lists if i < len(x) and x[i] not in out]
    return out[:most]


_MIXES = re.compile(r"\b(pair|combine|superset|antagonist|with|after|before|alongside)\b|سوبر ?سيت|مع |بعد |قبل ", re.I)


def _off_target(found: list[dict], question: str, kb: KnowledgeBase) -> list[dict]:
    """Exercises that mainly train another muscle than the one the question asks about."""
    groups = _asked_groups(question)
    if not groups or _MIXES.search(normalize(question)) or any(u not in _VAGUE for _, u in exercises_in(question, kb)):
        return []
    return [e for e in found if _group(e) not in groups]


def _chosen(text: str) -> list[str]:
    """The items of a comma-separated argument, without 'none'."""
    return [x.strip() for x in re.split(r"[,،\n]", text or "") if x.strip() and x.strip().lower() not in ("none", "n/a", "لا يوجد")]


def _notes(text: str, kb: KnowledgeBase) -> list:
    """Training notes for the titles or search words Qwen gave."""
    guides = {d.title.lower(): d for d in kb.docs if d.kind == "guide"}
    named = [guides[x.lower()] for x in _chosen(text) if x.lower() in guides]
    if named or not _chosen(text):
        return named[:3]
    return [d for d, _ in kb.search(text, k=2) if d.kind == "guide" and kb.names_match(text, d)]


def problem_with_context(context: str, kb: KnowledgeBase, question: str, read: bool = True) -> str:
    """What Qwen should fix in the context it wrote. Empty when it is fine. Code never rewrites the context itself."""
    if not read:
        return ("Not sent to Popeye: you haven't read the knowledge base for this message. Call find_exercises, exercise_info or "
                "search_notes first, then write the context from the result.")
    why, found = [], []
    if not context:
        why.append("the context is empty, and Popeye knows only what you write there")
    if len(context) > MAX_CONTEXT:
        why.append(f"the context is too long; keep it under {MAX_CONTEXT} characters")
    for line in re.findall(r"^\s*(?:[-*]|\d+[.)])\s*(.+)$", context, re.M):
        name, colon, facts = line.partition(":")
        if not colon:  # "Name (muscle; level)"
            name, bracket, facts = line.rpartition(" (")
            facts = facts if len(name) < 80 else ""
        e = kb.find_exact(name) or kb.find_exact(re.sub(r"\s*\(.*\)", "", name))
        if not e:
            if not exercises_in(name, kb) and _muscles_in(facts) and (not colon or re.search(r"\(.+\)", facts)):  # written like an exercise
                why.append(f"{name} isn't in the library")
            continue
        found.append(e)
        named = _muscles_in(re.split(r"[+(]", facts)[0])
        if named and not set(named) & {_GROUP_OF.get(m, m) for m in e["muscles"]}:
            why.append(f"{e['name']} trains {', '.join(e['muscles'])}, not {', '.join(named)}")
    if len(found) > 4:
        why.append(f"{len(found)} exercises is too many; keep the best ones, at most 4")
    off = _off_target(found, question, kb)
    if off:
        why.append("the question is about another muscle than " + ", ".join(f"{e['name']} ({e['muscles'][0]})" for e in off))
    return f"Not sent to Popeye: {'; '.join(why)}. Fix the context and call ask_popeye again." if why else ""


def build_context(exercises: list[str], notes: str, kb: KnowledgeBase, question: str = "") -> tuple[str, list[str], list[str]]:
    """(context text, exercise names in it, exercises that aren't in the library). Holds only what was asked for."""
    found, missing = [], []
    for name in _chosen(",".join(exercises)):
        e = kb.find_exact(name)
        if not e:
            missing.append(name)
        elif e not in found:
            found.append(e)
    lines = [_entry(e, len(found) == 1, is_arabic(question)) for e in found[:10]]
    lines += [f"- {d.text}" for d in _notes(notes, kb)]
    return "\n".join(lines), [e["name"] for e in found[:10]], missing


def facts_for(question: str, kb: KnowledgeBase) -> str:
    """Facts for a Popeye that answers without Qwen: the exercises or muscles named, else the best matching note."""
    named = list(dict.fromkeys(n for n, _ in exercises_in(question, kb))) or [e["name"] for e in _described(question, kb)]
    return build_context(named, "" if named else question, kb, question)[0]


def is_coaching(question: str, kb: KnowledgeBase) -> bool:
    """Whether the message names a muscle or an exercise, so the small model should answer it."""
    if re.search(r"\bplans?\b|\bprogram|\broutine|\bsplit\b|\blog(ged)?\b|\bPR\b|\bmax\b|\d+ ?(kg|lbs?|كيلو)|جدول|برنامج|سجل|لعبت"
                 r"|\b(swap|replace|remove|add|change|save|delete)\b|\b(squatted|benched|deadlifted|pressed|did)\b|\bsets? of\b|\d ?x ?\d"
                 r"|(?<!\w)(بدل|شيل|امسح|ضيف|زود|غير|احفظ|عملت|شلت)", normalize(question), re.I):
        return False
    return bool(_asked_groups(question) or exercises_in(question, kb))


HAND_OFF = ("(Automatic check) Don't answer this yourself. Read the knowledge base (find_exercises, exercise_info or search_notes), "
            "then call ask_popeye with the question and the context you write. Don't mention this check.")


def judge_messages(question: str, answer: str, context: str) -> list[dict]:
    """Asks the main model for a YES or NO on Popeye's answer. The word checks can't see bad technique advice."""
    return [{"role": "system", "content": "You check a gym coach's answer before the user sees it. Reply with one word, YES or NO."},
            {"role": "user", "content": f"Facts:\n{context}\n\nQuestion: {question}\n\nAnswer:\n{answer}\n\nReply YES only if the "
             "answer deals with the question, makes sense, agrees with the facts, and has no wrong or unsafe advice. Otherwise reply NO."}]


def exercises_in(text: str, kb: KnowledgeBase) -> list[tuple[str, str]]:
    """(exercise name, words used) for every library exercise the text names, longest match first."""
    if "\n" in text.strip():
        return [x for line in text.splitlines() for x in exercises_in(line, kb)]
    words, out, i = kb.tokens(text), [], 0
    while i < len(words):
        for n in range(min(6, len(words) - i), 0, -1):
            e = kb._names.get(" ".join(words[i:i + n]))
            if e:
                out.append((e["name"], " ".join(words[i:i + n])))
                i += n - 1
                break
        i += 1
    return out


def _muscles_in(text: str) -> list[str]:
    """Muscle groups in the order they are named."""
    t, hits = normalize(text.lower()), []
    for g, rx in _WORDS.items():
        m = re.search(rf"(?<!\w)(?:وال|بال|لل|ال|و|ب|ل)?(?:{rx})(?!\w)", t)
        if m:
            hits.append((m.start(), g))
    groups = [g for _, g in sorted(hits)]
    return [g for g in groups if not (g == "back" and "lower back" in groups)]


def check_answer(question: str, answer: str, context: str, names: list[str], kb: KnowledgeBase) -> list[str]:
    """What is wrong with Popeye's answer, compared with the context it was given. Empty means it passed."""
    problems = []
    asked, got = language_of(question), language_of(answer)
    if (asked == "English") != (got == "English") and not (asked != "English" and re.search(r"[\u0600-\u06FF]{3}", answer)):
        problems.append(f"wrong language: {got} for a question in {asked}")
    if len(answer.split()) < 8:
        problems.append("too short")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?؟])\s+|\n+", answer) if s.strip()]
    if any(sentences.count(s) > 2 for s in sentences if len(s) > 15):
        problems.append("repeats itself")
    facts = {e["name"]: e for e in kb.exercises.values()}
    named = exercises_in(answer, kb)
    known_words = {w for n in names for w in tokenize(n + " " + " ".join(facts[n]["aliases"]))}
    outside = [n for n, used in named if n not in names and not (used in _VAGUE or used in known_words)]
    if names and outside:
        problems.append(f"names exercises that weren't in the context: {', '.join(dict.fromkeys(outside))}")
    if len(names) > 1 and not any(n in names for n, _ in named):
        problems.append("names none of the exercises in the context")
    subject = names[0] if len(names) == 1 else None
    for s in sentences:
        here = list(dict.fromkeys(n for n, _ in exercises_in(s, kb) if n in names))
        if len(here) > 1:
            subject = None
            continue
        subject = here[0] if here else subject
        claim = _CLAIM.search(s)
        if not subject or not claim:
            continue
        e = facts[subject]
        if re.search(r"\bisolation\b|تمرين عزل", s, re.I) and e["pattern"] != "isolation":
            problems.append(f"calls {subject} an isolation exercise")
        main = _HELPERS.split(s[claim.start():])[0]
        right = {_GROUP_OF.get(m, m) for m in e["muscles"]}
        wrong = [g for g in _muscles_in(main) if g not in right]
        if wrong:
            problems.append(f"says {subject} trains {', '.join(wrong)}")
    if context and not names:
        numbers = lambda t: set(re.findall(r"\d+(?:\.\d+)?", normalize(t)))
        extra = numbers(answer) - numbers(context) - numbers(question)
        if extra:
            problems.append(f"numbers that aren't in the note: {', '.join(sorted(extra))}")
    return list(dict.fromkeys(problems))
