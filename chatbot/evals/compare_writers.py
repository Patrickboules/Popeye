"""Compare who writes coaching answers: a small model alone, the same model with facts chosen by Qwen, or Qwen alone.

    python evals/compare_writers.py --writer popeye --out evals/writer_comparison.json

Every answer is scored the same way: right language, no wrong muscle or isolation claim about a library
exercise, and on target (it names a suitable exercise, or says the expected fact). These are automatic
checks, so also read the answers. The "with context" setup already filters with the first two checks, which
helps its score. Results are written after every question, and a rerun continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gym_harness.adapters import GenParams, build_adapter  # noqa: E402
from gym_harness.arabic import normalize  # noqa: E402
from gym_harness.harness import Harness  # noqa: E402
from gym_harness.plans import GROUPS, can_do, parse_equipment  # noqa: E402
from gym_harness.presets import WRITERS, config_for  # noqa: E402
from gym_harness.retrieval import KnowledgeBase  # noqa: E402
from gym_harness.tools import WorkoutStore  # noqa: E402
from gym_harness.writer import check_answer, exercises_in, writer_prompt  # noqa: E402

# (question, what counts as on target): muscle:<group>[:<equipment>] | exercise:<id> | say:<regex>
QUESTIONS = [
    ("What are good leg exercises with dumbbells?", "muscle:quads,glutes,hamstrings:dumbbells"),
    ("Which exercises build a bigger chest?", "muscle:chest"),
    ("What can I do for my back with only dumbbells and a bench?", "muscle:back:dumbbells and a bench"),
    ("Best exercises for side delts?", "muscle:shoulders"),
    ("How do I target my hamstrings?", "muscle:hamstrings"),
    ("Which exercises should I do for triceps?", "muscle:triceps"),
    ("How can I grow my calves?", "muscle:calves"),
    ("What are good glute exercises?", "muscle:glutes"),
    ("How do I do a Romanian deadlift?", "say:hip|hing"),
    ("How do I do a goblet squat properly?", "say:brac|elbow|chest|knee|heel|hip"),
    ("What's the right form for a lat pulldown?", "say:elbow|chest|shoulder|lean|pull"),
    ("How should I perform a lateral raise?", "say:elbow|side|swing|shrug|shoulder height"),
    ("What muscles does the bench press work?", "say:chest|pec"),
    ("What muscles do pull-ups work?", "say:lats?|back"),
    ("Does the hip thrust work the glutes or the quads more?", "say:glute"),
    ("What can I do instead of a barbell back squat?", "muscle:quads,glutes"),
    ("What's a good alternative to pull-ups?", "muscle:back"),
    ("How long should I rest between heavy sets?", "say:2 (to|-|–) ?5|2 ?- ?5"),
    ("How many sets per muscle should I do each week?", "say:10 (to|-|–) ?20|10 ?- ?20"),
    ("What is a deload week?", "say:lighter|reduc|less|cut"),
    ("How do I know when to add weight?", "say:top of|reps|range"),
    ("What should I do to warm up before lifting?", "say:light|cardio|ramp|empty bar"),
    ("ايه أحسن تمارين رجل بالدمبل؟", "muscle:quads,glutes,hamstrings:dumbbells"),
    ("عايز اكبر صدري، ألعب ايه؟", "muscle:chest"),
    ("ايه تمارين الضهر اللي أقدر ألعبها بالدمبل؟", "muscle:back:dumbbells and a bench"),
    ("ايه أحسن تمارين للكتف؟", "muscle:shoulders"),
    ("ازاي أكبر الباي؟", "muscle:biceps"),
    ("عايز تمارين تراي كويسة", "muscle:triceps"),
    ("ايه أحسن تمرين للسمانة؟", "muscle:calves"),
    ("عايز تمارين مقعدة", "muscle:glutes"),
    ("ازاي العب السكوات صح؟", "say:ركب|بطن|ضهر|كعب|رجل"),
    ("ازاي أعمل الديدليفت الروماني؟", "say:ضهر|ورك|حوض|ركب|بار"),
    ("ازاي العب بنش برس صح؟", "say:صدر|كتف|كوع|بار"),
    ("ازاي اعمل بلانك؟", "say:بطن|جسم|كوع|مقعده|وسط"),
    ("السكوات بيشغل عضلات ايه؟", "say:quad|كوادز|امامي|مقعده|glute"),
    ("العقلة بتشغل ايه؟", "say:ضهر|lat|لاتس|باي"),
    ("ايه بديل البنش برس؟", "muscle:chest"),
    ("ايه بديل العقلة لو مش قادر عليها؟", "muscle:back"),
    ("أرتاح قد ايه بين المجموعات التقيلة؟", "say:(2|دقيقتين).{0,12}5"),
    ("كام مجموعة للعضلة في الأسبوع؟", "say:10.{0,12}20"),
]


def score(question: str, target: str, answer: str, kb: KnowledgeBase) -> dict:
    names = list(dict.fromkeys(n for n, _ in exercises_in(answer, kb)))
    about = list(dict.fromkeys(n for n, _ in exercises_in(question, kb)))
    problems = [p for p in check_answer(question, answer, "", names or about, kb) if not p.startswith("names")]
    kind, _, rest = target.partition(":")
    if kind == "say":
        hit = bool(re.search(rest, normalize(answer.lower())))
    else:
        groups, _, kit = rest.partition(":")
        facts = {e["name"]: e for e in kb.exercises.values()}
        hit = any(set(groups.split(",")) & {GROUPS.get(m) for m in facts[n]["muscles"][:2]}
                  and (not kit or can_do(facts[n], parse_equipment(kit))) for n in names if n not in about)
    return {"language": not any("language" in p for p in problems), "facts": not any(p.startswith(("says", "calls")) for p in problems),
            "on_target": hit, "good": hit and not problems, "problems": problems}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--writer", choices=list(WRITERS.values()), default="popeye")
    p.add_argument("--only", type=int, nargs="*", help="question numbers, counted from 0")
    a = p.parse_args()
    kb, out = KnowledgeBase(), Path(a.out)
    rows = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    done = {r["question"] for r in rows}
    spec, mixed = config_for(f"{a.writer}-qwen")
    _, alone = config_for("qwen")
    qwen, small = build_adapter(spec), build_adapter(mixed.writer)
    for i in a.only if a.only is not None else range(len(QUESTIONS)):
        q, target = QUESTIONS[i]
        if q in done:
            continue
        row = {"question": q, "target": target, "answers": {}}
        t = time.time()
        text = small.generate(writer_prompt(q, "", mixed.writer_template, small.chat_template), GenParams(max_new_tokens=256, temperature=0, repetition_penalty=1.2, penalize_prompt=False)).strip()
        row["answers"]["alone"] = {"text": text, "seconds": round(time.time() - t, 1)}
        s = Harness(qwen, mixed, kb=kb, store=WorkoutStore(":memory:"), writer=small).session()
        r = s.send(q)
        row["answers"]["with context"] = {"text": r.reply, "seconds": round(r.latency_s, 1), "source": r.source, "log": s.writer_log}
        r = Harness(qwen, alone, kb=kb, store=WorkoutStore(":memory:")).session().send(q)
        row["answers"]["qwen"] = {"text": r.reply, "seconds": round(r.latency_s, 1)}
        for v in row["answers"].values():
            v["score"] = score(q, target, v["text"], kb)
        rows.append(row)
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        mix = row["answers"]["with context"]
        print(f"{len(rows)}. {q} | " + " ".join(f"{k}={'ok' if v['score']['good'] else 'BAD'}" for k, v in row["answers"].items())
              + f" | written by {mix['source']}, small model tries {[t['problems'] for x in mix['log'] for t in x['tries']]}", flush=True)
    summary = defaultdict(dict)
    for name in ("alone", "with context", "qwen"):
        got = [r["answers"][name] for r in rows]
        for k in ("good", "on_target", "facts", "language"):
            summary[name][k] = f"{sum(g['score'][k] for g in got)}/{len(got)}"
        summary[name]["seconds"] = round(sum(g["seconds"] for g in got) / len(got), 1)
    mix = [r["answers"]["with context"] for r in rows]
    tries = [t for m in mix for x in m["log"] for t in x["tries"]]
    summary["with context"].update(asked_small_model=sum(bool(m["log"]) for m in mix), small_model_wrote=sum(m["source"] == "writer" for m in mix),
                                  attempts_passed=f"{sum(not t['problems'] for t in tries)}/{len(tries)}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
