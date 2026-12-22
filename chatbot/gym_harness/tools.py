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

from .retrieval import KnowledgeBase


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
        return (f"{e['name']} works the {', '.join(e['muscles'])}. Cues: {e['cues']} "
                f"Avoid: {e['mistakes']} Alternatives: {', '.join(alts) or 'none listed'}.")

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
