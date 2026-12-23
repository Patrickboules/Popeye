"""Reading, checking and showing workout plans.

A plan is text the model can write and read back::

    Day 1 - Push
    Bench press | 3 | 8-12 | 120

Each exercise line is name | sets | reps | rest in seconds.
"""
from __future__ import annotations

import re

from .arabic import normalize
from .retrieval import LIFTING, KnowledgeBase

ALL = None  # a full gym: every exercise is possible

_KIT = [  # (words, equipment names used in exercises.json)
    (r"smith|barbell|\bbar\b|(?<!\w)(ال)?بار(?!\w)", {"barbell"}), (r"rack|راك", {"rack"}),
    (r"dumb ?bell|\bdbs?\b|دمبل", {"dumbbell"}), (r"kettle ?bell|كيتل", {"kettlebell"}), (r"trap bar|hex bar", {"trap bar"}),
    (r"\bbench\b|بنش", {"bench"}), (r"cable|كيبل|كابل", {"cable machine", "cable"}), (r"machine|جهاز|اجهزه", {"machine"}),
    (r"pull ?-?up bar|عقله", {"pull-up bar"}), (r"dip bars?|متوازي", {"dip bars"}),
    (r"barbell|\bez\b|curl bar|(?<!\w)(ال)?بار(?!\w)", {"ez bar"}), (r"\bbands?\b|استك", {"bands"}), (r"medicine ball|كوره طبيه", {"medicine ball"}),
    (r"(exercise|swiss|stability) ball|كوره (ال)?تمرين", {"exercise ball"}), (r"foam roll|فوم", {"foam roller"}), (r"plates?\b|طاره|طارات", {"weight plate"}),
    (r"\btrx\b|suspension", {"suspension straps"}), (r"\brings\b", {"rings"}), (r"\bbox\b|صندوق", {"box"}), (r"jump rope|ropes?\b|حبل", {"ropes"}), (r"\bsled\b", {"sled"}),
]
_FULL = r"full(y equipped)? gym|commercial gym|^(a |the )?gym$|everything|all equipment|^(ال)?جيم$|جيم كامل"
_NONE = r"\bno equipment|^none$|body ?weight|nothing|بدون معدات|من غير ادوات|وزن الجسم"

GROUPS = {"chest": "chest", "upper chest": "chest", "lats": "back", "upper back": "back", "front delts": "shoulders",
          "side delts": "shoulders", "rear delts": "shoulders", "quadriceps": "quads", "hamstrings": "hamstrings",
          "glutes": "glutes", "biceps": "biceps", "brachialis": "biceps", "triceps": "triceps", "calves": "calves",
          "abs": "abs", "core": "abs", "obliques": "abs"}
MUST_TRAIN = ("chest", "back", "shoulders", "quads", "hamstrings", "glutes")
MAX_WEEK, MAX_DAY = 24, 14
MAX_WEEK_BIG = {"back": 32, "shoulders": 32}  # several separate muscles

_INJURIES = [  # area, words, movement patterns and exercise ids that often load it
    ("knee", r"knee|ركب", {"squat", "lunge", "jump", "olympic"}, r"leg-extension|trap-bar"),
    ("lower back", r"(lower )?back|disc|hernia|sciatic|ضهر|ظهر|غضروف|ديسك", {"hinge", "olympic", "carry"},
     r"barbell-(full-)?squat|barbell-row|bent-over.*row|long-bar-row|t-bar-row-with|good-morning|sit-up|zercher|back-squat"),
    ("shoulder", r"shoulder|rotator|كتف", {"vertical push", "horizontal push", "olympic"}, r"lateral|raise|pull-?up|chin|upright|behind-the-neck|dip|pullover|muscle-up"),
    ("elbow", r"elbow|كوع|مرفق", set(), r"dip|triceps?-(extension|press)|skull|close-grip.*(bench|press)|preacher|jm-press|tate"),
    ("wrist", r"wrist|رسغ|معصم", {"horizontal push", "olympic"}, r"front-(barbell-)?squat|handstand|wrist"),
    ("hip", r"\bhips?\b|ورك|حوض", {"squat", "lunge", "hinge", "jump", "olympic"}, r"hip-(ad|ab)duct|thigh"),
    ("ankle", r"ankle|كاحل", {"squat", "lunge", "jump", "olympic"}, r"calf"),
]


_LEG_AREAS = {"knee", "lower back", "hip", "ankle"}


def _loads(area, e: dict) -> bool:
    return e["pattern"] in area[2] or bool(re.search(area[3] or "$^", e["id"])) and e["category"] != "stretching"


def injury_areas(text: str) -> list[tuple]:
    t = normalize(text.lower())
    return [a for a in _INJURIES if re.search(a[1], t)]


def injury_note(text: str, kb: KnowledgeBase) -> str:
    """Which library exercises often bother the sore joint, and which usually don't."""
    out = []
    for area in injury_areas(text):
        lifting = [e for e in kb.exercises.values() if e["category"] in LIFTING]
        near = [e for e in lifting if (e["ppl"] == "legs") == (area[0] in _LEG_AREAS)]
        avoid = [e["name"] for e in lifting if _loads(area, e)]
        fine = [e["name"] for e in near if not _loads(area, e) and e["ppl"] != "core"]
        out.append(f"Often bother a sore {area[0]}: {', '.join(avoid[:12])}, and others like them. Don't suggest these now.\n"
                   f"Usually easier on it: {', '.join(fine[:10])}. Suggest two or three of these, pain-free only.")
    return "\n".join(out)


def parse_equipment(text: str) -> set[str] | None:
    """Equipment names from free text, or ``ALL`` for a full gym."""
    t = normalize(text.lower()).strip()
    if re.search(_FULL, t):
        return ALL
    if re.search(r"\bno equipment|^none$", t):
        return {"bodyweight"}
    kit = {"bodyweight"}
    for rx, names in _KIT:
        if re.search(rx, t):
            kit |= names
    return kit


def equipment_understood(text: str) -> bool:
    return parse_equipment(text) != {"bodyweight"} or bool(re.search(_NONE, normalize(text.lower())))


def can_do(exercise: dict, kit: set[str] | None) -> bool:
    return kit is ALL or any(set(s) <= kit for s in exercise["setups"])


def parse_plan(text: str) -> tuple[list[dict], list[str]]:
    days, errors = [], []
    for line in filter(None, (x.strip(" -*#\t") for x in text.splitlines())):
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) == 1:
            days.append({"name": re.sub(r"[*#:]+", "", line).strip(), "exercises": []})
            continue
        if set("".join(parts)) <= set("-: ") or parts[0].lower() in ("exercise", "تمرين", "التمرين"):
            continue  # table furniture
        nums = [re.search(r"\d+", normalize(p)) for p in parts[1:4]]
        if len(nums) < 3 or not all(nums) or not 1 <= int(nums[0][0]) <= 10:
            errors.append(f"can't read '{line}'; write: exercise | sets | reps | rest seconds")
            continue
        if not days:
            days.append({"name": "Day 1", "exercises": []})
        days[-1]["exercises"].append({"exercise": parts[0], "sets": int(nums[0][0]), "reps": re.sub(r"\s*(reps?|عدات|تكرارات|تكرار)\b", "", normalize(parts[2]), flags=re.I), "rest": int(nums[2][0])})
    return [d for d in days if d["exercises"]], errors


def before_typed_plan(text: str, kb: KnowledgeBase) -> str | None:
    """The part of a reply before the model began typing a plan, if the text was cut at its first row."""
    lines = text.rstrip().split("\n")
    last = lines[-1].strip(" -*|\t")
    if "{plan}" in text or not (kb.find_exact(last) or last.lower() in ("exercise", "التمرين", "تمرين")):
        return None
    lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and not re.search(r"[.!?؟،:]\s*$", lines[-1]) and len(lines[-1]) < 60:
        lines.pop()  # the first day's title
    return "\n".join(lines).rstrip()


def drop_repeats(reply: str, sessions: list[dict]) -> str:
    """Remove lines that list the plan's days or sets again next to {plan}."""
    days = tuple(d["name"].lower() for d in sessions)
    names = [x["exercise"].lower() for d in sessions for x in d["exercises"]]

    def repeats(line):
        t = line.strip(" -*#|\t").lower()
        return t.startswith(days) or (t.startswith(tuple(names)) and bool(re.search(r"\d", t)))

    return "\n".join(x for x in reply.split("\n") if not repeats(x))


def typed_plan(reply: str) -> tuple[str, str] | None:
    """A plan the model typed into its reply, and the reply with {plan} in its place."""
    lines = reply.split("\n")
    rows = [i for i, x in enumerate(lines) if x.strip(" -*|").count("|") >= 3 and re.search(r"\d", x)]
    if len(rows) < 4:
        return None
    start = rows[0]
    while start and (not lines[start - 1].strip() or lines[start - 1].count("|") >= 3):
        start -= 1  # table header
    if start and not re.search(r"[.!?؟،]\s*$", lines[start - 1]) and len(lines[start - 1]) < 60:
        start -= 1  # the first day's title
    return "\n".join(lines[start:rows[-1] + 1]), "\n".join([*lines[:start], "{plan}", *lines[rows[-1] + 1:]])


def check_plan(text: str, days: int, equipment: str, injuries: str, kb: KnowledgeBase) -> tuple[list[str], list[str], list[dict]]:
    """(problems that reject the plan, warnings, the plan with library names)."""
    sessions, errors = parse_plan(text)
    warnings: list[str] = []
    if len(sessions) != days:
        errors.append(f"the plan has {len(sessions)} days but the user wants {days} days")
    kit = parse_equipment(equipment)
    if not equipment_understood(equipment):
        errors.append(f"equipment '{equipment}' isn't clear; use words like full gym, dumbbells, bench, barbell, rack, "
                      "cables, machines, pull-up bar or no equipment")
    areas = injury_areas(injuries)
    clash: dict[str, list[str]] = {}
    week: dict[str, float] = {}
    for day in sessions:
        today: dict[str, float] = {}
        if len(day["exercises"]) > 9:
            warnings.append(f"{day['name']} has {len(day['exercises'])} exercises, which is a lot for one day")
        for x in day["exercises"]:
            e = kb.find_exact(x["exercise"])
            if not e:
                close = [d.title for d, _ in kb.search(x["exercise"], k=5) if d.kind == "exercise"][:3]
                errors.append(f"'{x['exercise']}' isn't in the library" + (f"; similar: {', '.join(close)}" if close else ""))
                continue
            x["exercise"] = e["name"]
            if [y["exercise"] for y in day["exercises"]].count(e["name"]) > 1:
                errors.append(f"{e['name']} is on {day['name']} twice; list it once")
            if not can_do(e, kit):
                errors.append(f"{e['name']} needs {' or '.join(' + '.join(s) for s in e['setups'])}")
            for area in areas:
                if _loads(area, e) and e["name"] not in clash.setdefault(area[0], []):
                    clash[area[0]].append(e["name"])
            seen: set[str] = set()
            for i, m in enumerate(e["muscles"]):
                g = GROUPS.get(m)
                if g and g not in seen:
                    seen.add(g)
                    share = x["sets"] * (1 if i == 0 else 0.5)
                    today[g], week[g] = today.get(g, 0) + share, week.get(g, 0) + share
        warnings += [f"{day['name']} has about {n:g} sets for {g}, a lot for one day" for g, n in today.items() if n > MAX_DAY]
    missing = [g for g in MUST_TRAIN if not week.get(g)]
    if missing:
        warnings.append(f"nothing trains {', '.join(missing)}")
    warnings += [f"about {n:g} weekly sets for {g} is very high" for g, n in week.items() if n > MAX_WEEK_BIG.get(g, MAX_WEEK)]
    warnings += [f"may bother the user's {a} injury: {', '.join(n)}" for a, n in clash.items() if n]
    return list(dict.fromkeys(errors)), warnings, sessions


def format_plan(sessions: list[dict]) -> str:
    """The text form, for the model."""
    return "\n".join("\n".join([d["name"], *(f"{x['exercise']} | {x['sets']} | {x['reps']} | {x['rest']}" for x in d["exercises"])])
                     for d in sessions)


def show_plan(sessions: list[dict], arabic: bool = False) -> str:
    """The table form, for the user."""
    head = "| التمرين | مجموعات | عدات | راحة |" if arabic else "| Exercise | Sets | Reps | Rest |"
    unit = "ث" if arabic else "s"
    return "\n\n".join("\n".join([f"**{d['name']}**", "", head, "|---|---|---|---|",
                                  *(f"| {x['exercise']} | {x['sets']} | {x['reps']} | {x['rest']} {unit} |" for x in d["exercises"])])
                       for d in sessions)
