"""Tools the harness can run for the model: workout logging, lookups and calculators."""
from __future__ import annotations

import inspect
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .arabic import is_arabic
from .plans import can_do, check_plan, format_plan, parse_equipment
from .retrieval import KnowledgeBase, kinds_in, short_entry, steps_of


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]

    def signature(self) -> str:
        params = ", ".join(p for p in inspect.signature(self.fn).parameters if p != "user_id")
        return f"{self.name}({params}): {self.description}"

    def param_types(self) -> dict[str, str]:
        """JSON type of each argument the model may set."""
        kinds = {"int": "integer", "float": "number"}
        return {n: kinds.get(str(p.annotation).split(" ")[0], "string")
                for n, p in inspect.signature(self.fn).parameters.items() if n != "user_id"}

    def schema(self) -> dict:
        """OpenAI-style function schema, the shape chat templates expect."""
        params = inspect.signature(self.fn).parameters
        types = self.param_types()
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": {n: {"type": t} for n, t in types.items()},
                           "required": [n for n in types if params[n].default is inspect.Parameter.empty]}}}


class WorkoutStore:
    """SQLite workout log. Use ``":memory:"`` for tests."""

    def __init__(self, path: str | Path = "workouts.db"):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS sets (
                id INTEGER PRIMARY KEY, user_id TEXT, ts REAL, exercise_id TEXT, exercise TEXT,
                sets INTEGER, reps INTEGER, weight_kg REAL)"""
        )
        self.db.execute("CREATE TABLE IF NOT EXISTS profiles (user_id TEXT PRIMARY KEY, data TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS drafts (user_id TEXT PRIMARY KEY, data TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS plans (id INTEGER PRIMARY KEY, user_id TEXT, ts REAL, data TEXT)")
        self.db.execute("""CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, user_id TEXT, session_id TEXT,
                           ts REAL, user TEXT, reply TEXT, turn TEXT)""")
        self.db.commit()

    def add(self, user_id, exercise_id, exercise, sets, reps, weight_kg, ts=None):
        self.db.execute("INSERT INTO sets (user_id, ts, exercise_id, exercise, sets, reps, weight_kg) VALUES (?,?,?,?,?,?,?)",
                        (user_id, ts or time.time(), exercise_id, exercise, sets, reps, weight_kg))
        self.db.commit()

    def history(self, user_id, exercise_id=None, since=0.0):
        q = "SELECT ts, exercise, sets, reps, weight_kg FROM sets WHERE user_id=? AND ts>=?"
        args: list = [user_id, since]
        if exercise_id:
            q += " AND exercise_id=?"
            args.append(exercise_id)
        return self.db.execute(q + " ORDER BY ts", args).fetchall()


    # -- profile and plans --
    def profile(self, user_id) -> dict:
        row = self.db.execute("SELECT data FROM profiles WHERE user_id=?", (user_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    def set_profile(self, user_id, data: dict):
        self.db.execute("INSERT OR REPLACE INTO profiles VALUES (?,?)", (user_id, json.dumps(data, ensure_ascii=False)))
        self.db.commit()

    def draft(self, user_id) -> list[dict] | None:
        row = self.db.execute("SELECT data FROM drafts WHERE user_id=?", (user_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_draft(self, user_id, sessions: list[dict] | None):
        self.db.execute("DELETE FROM drafts WHERE user_id=?", (user_id,))
        if sessions:
            self.db.execute("INSERT INTO drafts VALUES (?,?)", (user_id, json.dumps(sessions, ensure_ascii=False)))
        self.db.commit()

    def plans(self, user_id) -> list[list[dict]]:
        """Saved versions, newest first."""
        return [json.loads(r[0]) for r in
                self.db.execute("SELECT data FROM plans WHERE user_id=? ORDER BY id DESC", (user_id,))]

    def add_plan(self, user_id, sessions: list[dict]):
        self.db.execute("INSERT INTO plans (user_id, ts, data) VALUES (?,?,?)",
                        (user_id, time.time(), json.dumps(sessions, ensure_ascii=False)))
        self.db.execute("DELETE FROM plans WHERE user_id=? AND id NOT IN (SELECT id FROM plans WHERE user_id=? "
                        "ORDER BY id DESC LIMIT 5)", (user_id, user_id))
        self.db.commit()

    # -- chats --
    def add_message(self, user_id, session_id, user: str, reply: str, turn: list[dict]):
        self.db.execute("INSERT INTO messages (user_id, session_id, ts, user, reply, turn) VALUES (?,?,?,?,?,?)",
                        (user_id, session_id, time.time(), user, reply, json.dumps(turn, ensure_ascii=False)))
        self.db.commit()

    def messages(self, user_id, session_id, last: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT user, reply, turn FROM messages WHERE user_id=? AND session_id=? ORDER BY id DESC LIMIT ?",
                               (user_id, session_id, last)).fetchall()
        return [{"user": u, "reply": r, "turn": json.loads(t)} for u, r, t in reversed(rows)]

    def delete_chat(self, user_id, session_id):
        self.db.execute("DELETE FROM messages WHERE user_id=? AND session_id=?", (user_id, session_id))
        self.db.commit()


LB_PER_KG = 2.20462


def epley_1rm(weight: float, reps: int) -> float:
    return weight if reps <= 1 else weight * (1 + reps / 30)


class Toolbox:
    def __init__(self, kb: KnowledgeBase, store: WorkoutStore, default_unit: str = "kg"):
        self.kb, self.store, self.unit = kb, store, default_unit
        self.tools: dict[str, Tool] = {}
        for name, desc in [
            ("log_workout", "Save a set to the user's workout log. weight in the unit given (kg or lb)."),
            ("workout_history", "List what the user logged, optionally for one exercise, over the last N days."),
            ("personal_best", "Best estimated one-rep max the user has logged for an exercise."),
            ("exercise_info", "How to do an exercise: muscles, cues, mistakes, alternatives."),
            ("one_rep_max", "Estimate a one-rep max from a weight lifted for some reps (Epley formula)."),
            ("find_exercises", "List library exercises. muscle e.g. chest, back, quads. equipment is what the user has, e.g. "
                               "'dumbbells and a bench'. level is beginner, intermediate or advanced. day is push, pull, legs, "
                               "anterior, posterior or core. kind is only for stretching, cardio, plyometrics, olympic or strongman."),
            ("find_plans", "Get the closest example plan to adapt. split e.g. full body, upper lower, push pull legs, "
                           "anterior posterior. equipment is what the user has."),
            ("draft_plan", "Check a plan before showing it to the user. plan has a title line per day, then one line per "
                           "exercise: exercise | sets | reps | rest seconds. days is how many days the user wants."),
            ("swap_exercise", "Replace one exercise in the plan with a different one. The old one is removed, so never use this to add."),
            ("add_exercise", "Add one exercise to a day of the plan and keep everything else. Says so if it is already there. "
                             "repeat is 'yes' only if the user wants it a second time."),
            ("remove_exercise", "Remove one exercise from the plan, or from one day of it."),
            ("save_plan", "Save the last checked draft as the user's plan, once they accept it."),
            ("get_plan", "Open the user's saved plan."),
            ("restore_plan", "Go back to an earlier saved plan; versions_back is 1 for the previous one."),
            ("save_profile", "Remember the user's goal, days per week, equipment, level or injuries. Use 'none' to clear one."),
            ("search_notes", "Search the gym notes (training, nutrition, recovery, exercises). Write the query in English."),
            ("maintenance_calories", "Estimate daily maintenance calories (Mifflin-St Jeor). sex is 'male' or 'female'. "
                                     "activity is sedentary, light, moderate, active or very_active."),
        ]:
            self.tools[name] = Tool(name, desc, getattr(self, name))

    # ---- dispatch ----
    def describe(self) -> str:
        return "\n".join(t.signature() for t in self.tools.values())

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def call_text(self, name: str, args: dict[str, str], user_id: str = "default") -> str:
        """Like ``call``, for arguments that arrive as text; the model can't set ``user_id``."""
        tool = self.tools.get(name)
        types = tool.param_types() if tool else {}
        clean = {}
        for k, v in args.items():
            if k not in types:
                continue
            try:
                clean[k] = int(float(v)) if types[k] == "integer" else float(v) if types[k] == "number" else v
            except (ValueError, OverflowError):
                return f"Error calling {name}: {k} must be a number, got '{v}'."
        return self.call(name, clean, user_id)

    def call(self, name: str, args: dict, user_id: str = "default") -> str:
        tool = self.tools.get(name)
        if not tool:
            return f"Error: unknown tool '{name}'."
        params = inspect.signature(tool.fn).parameters
        clean = {k: v for k, v in args.items() if k in params}
        if "user_id" in params:
            clean["user_id"] = user_id
        try:
            return str(tool.fn(**clean))
        except (TypeError, ValueError) as e:
            return f"Error calling {name}: {e}"

    # ---- tools ----
    def _to_kg(self, weight: float, unit: str | None) -> float:
        unit = (unit or self.unit).lower()
        return float(weight) / LB_PER_KG if unit.startswith("lb") else float(weight)

    def _fmt(self, kg: float) -> str:
        return f"{kg * LB_PER_KG:.1f} lb" if self.unit.startswith("lb") else f"{kg:g} kg"

    def log_workout(self, exercise: str, sets: int, reps: int, weight: float = 0, unit: str | None = None,
                    user_id: str = "default") -> str:
        ex = self.kb.find_exercise(exercise)
        ex_id, ex_name = (ex["id"], ex["name"]) if ex else (exercise.lower().replace(" ", "-"), exercise)
        kg = round(self._to_kg(weight, unit), 2)
        self.store.add(user_id, ex_id, ex_name, int(sets), int(reps), kg)
        w = f" at {self._fmt(kg)}" if kg else ""
        return f"Logged {int(sets)}x{int(reps)} {ex_name}{w}."

    def workout_history(self, exercise: str | None = None, days: int = 30, user_id: str = "default") -> str:
        ex_id = None
        if exercise:
            ex = self.kb.find_exercise(exercise)
            ex_id = ex["id"] if ex else exercise.lower().replace(" ", "-")
        rows = self.store.history(user_id, ex_id, since=time.time() - int(days) * 86400)
        if not rows:
            return "No workouts logged in that period."
        lines = [f"{time.strftime('%Y-%m-%d', time.localtime(ts))}: {name} {s}x{r}" + (f" @ {self._fmt(w)}" if w else "")
                 for ts, name, s, r, w in rows[-20:]]
        return "\n".join(lines)

    def personal_best(self, exercise: str, user_id: str = "default") -> str:
        ex = self.kb.find_exercise(exercise)
        ex_id = ex["id"] if ex else exercise.lower().replace(" ", "-")
        rows = self.store.history(user_id, ex_id)
        rows = [r for r in rows if r[4]]
        if not rows:
            return f"No weighted sets logged for {exercise} yet."
        best = max(rows, key=lambda r: epley_1rm(r[4], r[3]))
        return (f"Best {best[1]} set: {best[2]}x{best[3]} @ {self._fmt(best[4])}, "
                f"estimated 1RM {self._fmt(round(epley_1rm(best[4], best[3]), 1))}.")

    def exercise_info(self, name: str) -> str:
        e = self.kb.find_exercise(name)
        if not e:
            return f"I don't have '{name}' in the exercise library."
        alts = [self.kb.exercises[a]["name"] for a in e["alternatives"] if a in self.kb.exercises]
        avoid = f"Avoid: {e['mistakes']} " if e["mistakes"] else ""
        return (f"{e['name']} works the {', '.join(e['muscles'])}. Cues: {' '.join(steps_of(e, limit=900))} "
                f"{avoid}Alternatives: {', '.join(alts) or 'none listed'}. "
                f"In Arabic call it {' or '.join([a for a in e['aliases'] if is_arabic(a)][:2])}. "
                f"Steps in Egyptian Arabic: {' / '.join(steps_of(e, arabic=True))}.")

    def find_exercises(self, muscle: str | None = None, equipment: str | None = None, level: str | None = None,
                       day: str | None = None, kind: str | None = None) -> str:
        kit = parse_equipment(equipment) if equipment else None
        want = {"back": ("lats", "upper back"), "quads": ("quadriceps",), "shoulders": ("front delts", "side delts", "rear delts"),
                "legs": ("quadriceps", "hamstrings", "glutes", "calves"), "arms": ("biceps", "triceps"),
                "chest": ("chest", "upper chest")}.get((muscle or "").lower().strip(), ((muscle or "").lower().strip(),))
        day = (day or "").lower().split(" ")[0]
        kinds = kinds_in(kind or "")
        found = [e for e in self.kb.exercises.values()
                 if e["category"] in kinds and can_do(e, kit) and (not muscle or e["muscles"][0] in want)
                 and (not level or level.lower() == "advanced" or e["level"] == "beginner" or e["level"] == level.lower())
                 and (not day or day in (e["ppl"], e["side"]))]
        turns: dict[str, int] = {}
        ranked = []
        for e in found:  # muscles take turns, so a list for legs isn't twenty squats
            turns[e["muscles"][0]] = turns.get(e["muscles"][0], 0) + 1
            ranked.append((turns[e["muscles"][0]] if len(want) > 2 or not muscle else 0, e))
        found = [e for _, e in sorted(ranked, key=lambda x: x[0])]
        more = f"\n(and {len(found) - 20} more; add equipment, level or day to narrow it)" if len(found) > 20 else ""
        return "\n".join(f"{short_entry(e)}, {e['level']}" for e in found[:20]) + more or "No exercises match."

    def find_plans(self, split: str | None = None, days: int | None = None, equipment: str | None = None,
                   level: str | None = None, user_id: str = "default") -> str:
        words = set(self.kb.tokens(split or ""))
        kit = parse_equipment(equipment) if equipment else None

        def score(p):
            names = set(self.kb.tokens(" ".join([p["split"], p["title"], *p["aliases"]])))
            usable = all(can_do(self.kb.exercises[x["exercise"]], kit) for s in p["sessions"] for x in s["exercises"])
            home = kit is not None and p["equipment"] != ["full gym"]
            return (4 * usable + 3 * len(words & names) / max(len(words), 1) + 2 * (p["days"] == days) + home
                    + 0.5 * (p["level"] == (level or "").lower()))

        best = max(self.kb.plans, key=score)
        named = [{**s, "exercises": [{**x, "exercise": self.kb.exercises[x["exercise"]]["name"]} for x in s["exercises"]]}
                 for s in best["sessions"]]
        note = f"\nNote: {best['note']}" if best.get("note") else ""
        text = f"{best['title']} (example, {best['level']})\n{format_plan(named)}{note}"
        checked = self.draft_plan(format_plan(named), days or best["days"], equipment, user_id) if equipment or \
            self.store.profile(user_id).get("equipment") else ""
        if checked.startswith("Plan checked"):
            warnings = checked[checked.find("\nWarnings"):] if "\nWarnings" in checked else ""
            return (f"{text}\n\nThis plan fits and is checked. If it needs no changes, reply now and write {{plan}} "
                    f"where the plan goes.{warnings}")
        return text + "\n\nAdapt this to the user, then call draft_plan."

    def draft_plan(self, plan: str, days: int, equipment: str | None = None, user_id: str = "default") -> str:
        profile = self.store.profile(user_id)
        equipment = equipment or profile.get("equipment")
        self.store.set_draft(user_id, None)
        if not equipment:
            return "Plan rejected. Ask the user what equipment they have first."
        errors, warnings, sessions = check_plan(plan, int(days), equipment, profile.get("injuries", ""), self.kb)
        if errors:
            return "Plan rejected. Fix all of these and draft it again:\n- " + "\n- ".join(errors)
        self.store.set_draft(user_id, sessions)
        notes = "\nWarnings to fix or tell the user about:\n- " + "\n- ".join(warnings) if warnings else ""
        return f"Plan checked, not saved yet. Write {{plan}} in your reply where the plan should appear.{notes}"

    def _open_plan(self, user_id: str) -> list[dict] | None:
        """The draft being edited, or else the saved plan."""
        return self.store.draft(user_id) or next(iter(self.store.plans(user_id)), None)

    def _name(self, exercise: str) -> str:
        found = self.kb.find_exact(exercise)
        return found["name"] if found else exercise

    @staticmethod
    def _where(plan: list[dict], name: str) -> str:
        return ", ".join(f"{d['name']} ({x['sets']} x {x['reps']})" for d in plan for x in d["exercises"] if x["exercise"] == name)

    def _already(self, plan: list[dict], name: str) -> str:
        return (f"Error: {name} is already in the plan on {self._where(plan, name)}, so nothing was changed. Tell the user "
                "where it is and ask if they want it on another day too. Use repeat='yes' only if they say so.")

    def _keep_edit(self, plan: list[dict], done: str, user_id: str) -> str:
        profile = self.store.profile(user_id)
        errors, warnings, sessions = check_plan(format_plan(plan), len(plan), profile.get("equipment") or "full gym",
                                                profile.get("injuries", ""), self.kb)
        if errors:
            return "Error: " + "; ".join(errors)
        self.store.set_draft(user_id, sessions)
        return (f"{done} Checked, not saved yet. Write {{plan}} in your reply where the plan should appear."
                + ("\nWarnings:\n- " + "\n- ".join(warnings) if warnings else ""))

    def add_exercise(self, exercise: str, day: str | None = None, sets: int = 3, reps: str = "8-12", rest: int = 90,
                     repeat: str | None = None, user_id: str = "default") -> str:
        plan, name = self._open_plan(user_id), self._name(exercise)
        if not plan:
            return "Error: there is no plan yet."
        if self._where(plan, name) and (repeat or "").lower() != "yes":
            return self._already(plan, name)
        key = (day or "").lower().strip()
        target = next((d for d in plan if key and (d["name"].lower() == key or d["name"].lower().split()[-1] == key)), None) or \
            next((d for d in plan if key and key in d["name"].lower()), None)
        if not target:
            return f"Error: say which day: {', '.join(d['name'] for d in plan)}."
        if any(x["exercise"] == name for x in target["exercises"]):
            return f"Error: {name} is already on {target['name']}, so nothing was changed. Change its sets instead."
        target["exercises"].append({"exercise": name, "sets": int(sets), "reps": reps, "rest": int(rest)})
        return self._keep_edit(plan, f"Added {name} to {target['name']}.", user_id)

    def remove_exercise(self, exercise: str, day: str | None = None, user_id: str = "default") -> str:
        plan, name = self._open_plan(user_id), self._name(exercise)
        if not plan:
            return "Error: there is no plan yet."
        days = [d for d in plan if not day or day.lower().strip() in d["name"].lower()]
        if not self._where(days, name):
            return f"Error: {name} isn't in the plan" + (f" on {day}." if day else ".")
        for d in days:
            d["exercises"] = [x for x in d["exercises"] if x["exercise"] != name]
        return self._keep_edit(plan, f"Removed {name}.", user_id)

    def swap_exercise(self, old: str, new: str, repeat: str | None = None, user_id: str = "default") -> str:
        plan, before, after = self._open_plan(user_id), self._name(old), self._name(new)
        if not plan:
            return "Error: there is no plan yet."
        if not self._where(plan, before):
            return f"Error: {before} isn't in the plan."
        if self._where(plan, after) and (repeat or "").lower() != "yes":
            return self._already(plan, after)
        for d in plan:
            for x in d["exercises"]:
                if x["exercise"] == before:
                    x["exercise"] = after
        return self._keep_edit(plan, f"Swapped {before} for {after}.", user_id)

    def save_plan(self, user_id: str = "default") -> str:
        draft = self.store.draft(user_id)
        if not draft:
            return "Error: there is no checked draft. Use draft_plan first."
        self.store.add_plan(user_id, draft)
        self.store.set_draft(user_id, None)
        return "Plan saved."

    def get_plan(self, user_id: str = "default") -> str:
        plans = self.store.plans(user_id)
        return format_plan(plans[0]) if plans else "No plan saved yet."

    def restore_plan(self, versions_back: int = 1, user_id: str = "default") -> str:
        plans, n = self.store.plans(user_id), int(versions_back)
        if not 1 <= n < len(plans):
            return f"Error: there are only {max(len(plans) - 1, 0)} earlier versions."
        self.store.add_plan(user_id, plans[n])
        return "Restored this plan:\n" + format_plan(plans[n])

    def save_profile(self, goal: str | None = None, days: int | None = None, equipment: str | None = None,
                     level: str | None = None, injuries: str | None = None, user_id: str = "default") -> str:
        data = self.store.profile(user_id)
        for k, v in dict(goal=goal, days=days, equipment=equipment, level=level, injuries=injuries).items():
            if v is None:
                continue
            if str(v).strip().lower() in ("none", "") and k != "equipment":
                data.pop(k, None)
            else:
                data[k] = v
        self.store.set_profile(user_id, data)
        return "Profile saved."

    def search_notes(self, query: str) -> str:
        return "\n".join(f"[{d.title}] {d.text}" for d, _ in self.kb.search(query, k=3)) or "No notes found."

    def one_rep_max(self, weight: float, reps: int, unit: str | None = None) -> str:
        reps = int(reps)
        if reps < 1:
            raise ValueError("reps must be at least 1")
        est = epley_1rm(float(weight), reps)
        u = unit or self.unit
        note = " Estimates get less reliable above 10 reps." if reps > 10 else ""
        return f"Estimated 1RM: {est:.1f} {u} ({weight:g} {u} x {reps}).{note}"

    def maintenance_calories(self, weight_kg: float, height_cm: float, age: int, sex: str,
                             activity: str = "moderate") -> str:
        factors = {"sedentary": 1.2, "light": 1.375, "moderate": 1.55, "active": 1.725, "very_active": 1.9}
        if activity not in factors:
            raise ValueError(f"activity must be one of {', '.join(factors)}")
        bmr = 10 * float(weight_kg) + 6.25 * float(height_cm) - 5 * int(age) + (5 if sex.lower().startswith("m") else -161)
        tdee = bmr * factors[activity]
        return (f"Estimated maintenance: about {round(tdee, -1):.0f} kcal/day (BMR {bmr:.0f}). "
                f"For fat loss try {round(tdee - 400, -1):.0f}, for lean gain {round(tdee + 250, -1):.0f}.")


def parse_function_calls(text: str) -> list[dict]:
    """Find Qwen-style ``<tool_call><function=name><parameter=key>value</parameter>...`` blocks."""
    return [{"name": name, "args": dict(re.findall(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", body, re.S))}
            for name, body in re.findall(r"<tool_call>\s*<function=([^>]+)>(.*?)</function>\s*</tool_call>", text, re.S)]


def parse_tool_calls(text: str) -> list[dict]:
    """Find ``<tool>{"name": ..., "args": {...}}</tool>`` blocks in model output."""
    calls = []
    start = 0
    while True:
        i = text.find("<tool>", start)
        if i == -1:
            break
        j = text.find("</tool>", i)
        if j == -1:
            break
        try:
            obj = json.loads(text[i + 6:j])
            if isinstance(obj, dict) and "name" in obj:
                calls.append({"name": obj["name"], "args": obj.get("args", {}) or {}})
        except json.JSONDecodeError:
            pass
        start = j + 7
    return calls
