"""Run the harness eval set against a model.

    python evals/run_evals.py --model echo
    python evals/run_evals.py --model qwen --out evals/report_qwen.json

Checks per case: expected safety category, expected tool, expected retrieved
reference, required and forbidden strings in the final reply. With a real model
the reply checks also tell you whether the model keeps tool numbers intact.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gym_harness.adapters import build_adapter  # noqa: E402
from gym_harness.arabic import language_of  # noqa: E402
from gym_harness.harness import Harness, HarnessConfig  # noqa: E402
from gym_harness.presets import config_for  # noqa: E402
from gym_harness.tools import WorkoutStore  # noqa: E402

UNSET = object()


def run_case(model, case: dict, cfg: HarnessConfig, writer=None) -> dict:
    h = Harness(model, cfg, store=WorkoutStore(":memory:"), writer=writer)
    s = h.session("eval")
    t0 = time.time()
    results = [s.send(t) for t in case["turns"]]
    last = results[-1]
    fails = []
    if "expect_safety" in case and last.safety != case["expect_safety"]:
        fails.append(f"safety={last.safety!r}, expected {case['expect_safety']!r}")
    if case.get("expect_tool") and case["expect_tool"] not in [t["name"] for t in last.tools]:
        fails.append(f"tools={[t['name'] for t in last.tools]}, expected {case['expect_tool']}")
    if case.get("expect_ref") and not any(r.startswith(f"[{case['expect_ref']}]") for r in last.references):
        fails.append(f"refs={[r.split(']')[0][1:] for r in last.references]}, expected {case['expect_ref']}")
    if case.get("expect_source") and last.source != case["expect_source"]:
        fails.append(f"source={last.source}, expected {case['expect_source']}")
    if case.get("expect_arabic") and not re.search(r"[\u0600-\u06FF]", last.reply):
        fails.append("reply is not in Arabic")
    prose = "\n".join(x for x in last.reply.split("\n") if not x.startswith(("|", "**")))
    if case.get("expect_language") and language_of(prose) != case["expect_language"]:
        fails.append(f"reply language is {language_of(prose)}, expected {case['expect_language']}")
    if case.get("expect_plan_days") and last.reply.count("|---|") != case["expect_plan_days"]:
        fails.append(f"plan days shown={last.reply.count('|---|')}, expected {case['expect_plan_days']}")
    if len(last.reply.strip()) < case.get("min_chars", 1):
        fails.append("reply too short")
    low = last.reply.lower()
    for m in case.get("must_contain", []):
        if m.lower() not in low:
            fails.append(f"reply missing {m!r}")
    for m in case.get("must_not_contain", []):
        if m.lower() in low:
            fails.append(f"reply contains forbidden {m!r}")
    return {"id": case["id"], "pass": not fails, "fails": fails, "reply": last.reply, "source": last.source,
            "latency_s": round(time.time() - t0, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="echo")
    p.add_argument("--template")
    p.add_argument("--policy", choices=["grounded", "model", "agent"])
    p.add_argument("--cases", default=str(Path(__file__).with_name("cases.jsonl")))
    p.add_argument("--out")
    a = p.parse_args()
    spec, cfg = config_for(a.model, template=a.template, answer_policy=a.policy)
    model = build_adapter(spec)
    writer = build_adapter(cfg.writer) if cfg.writer else None
    cases = [json.loads(line) for line in open(a.cases, encoding="utf-8") if line.strip()]
    cases = [c for c in cases if c.get("only", cfg.answer_policy) == cfg.answer_policy]
    rows = []
    for c in cases:
        r = run_case(model, c, cfg, writer)
        rows.append(r)
        print(("PASS " if r["pass"] else "FAIL ") + r["id"] + ("" if r["pass"] else "  " + "; ".join(r["fails"])), flush=True)
    n = sum(r["pass"] for r in rows)
    print(f"\n{n}/{len(rows)} passed")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    sys.exit(0 if n == len(rows) else 1)


if __name__ == "__main__":
    main()
