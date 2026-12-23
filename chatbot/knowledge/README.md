# Knowledge base

What the chatbot knows about training. The helper model reads it through the tools (`find_exercises`, `exercise_info`,
`search_notes`, `find_plans`) and writes the small model's context from it.

| File | What it holds | Edit it? |
|---|---|---|
| `exercises.json` | The 897-exercise library the chatbot uses, in English and Egyptian Arabic | No, it is built from the next three |
| `free_exercise_db.json` | The English source exercises from [free-exercise-db](https://github.com/yuhonas/free-exercise-db) (public domain) | Only to update the source |
| `free_exercise_db_ar.json` | The Egyptian Arabic name and steps for each of them | Yes, to fix the Arabic |
| `common_exercises.json` | The popular exercises in the order lists show them, with everyday names and common mistakes | Yes |
| `guides.json` | Training notes: volume, rest, splits, nutrition, recovery | Yes |
| `plans.json` | 8 example workout plans | Yes |

After changing one of the three source files, rebuild the library and run the tests from the `chatbot/` folder:

```bash
python -m gym_harness.library_builder
python -m pytest tests/test_knowledge.py tests/test_big_library.py
```

Restart the chatbot to load the changes.

## One exercise in `exercises.json`

| Field | Meaning |
|---|---|
| `id`, `name` | The name is the source's own, which POPEYE was trained on |
| `aliases` | Everyday names in both languages, such as "squat", "RDL" or "سكوات" |
| `muscles` | Main muscle first, then the helpers |
| `equipment`, `setups` | What it needs; each entry in `setups` is one complete way to do it |
| `level` | beginner, intermediate or advanced |
| `cues`, `cues_ar` | The steps in English and Egyptian Arabic, one per line |
| `mistakes` | Common mistakes; empty for most, because the source has none |
| `alternatives` | Up to three exercises for the same muscle |
| `pattern`, `ppl`, `side` | The movement, and its day in push/pull/legs and anterior/posterior plans |
| `category` | strength, powerlifting, stretching, cardio, plyometrics, olympic weightlifting or strongman |
| `common` | Whether it is in `common_exercises.json` |

`library_builder.py` works out `muscles` details, `setups`, `pattern`, `ppl`, `side` and `alternatives` by rules, so a
wrong one is fixed there or in `common_exercises.json`.

## Common edits

- **Fix an Arabic name or step:** edit the exercise in `free_exercise_db_ar.json`. Write Egyptian Arabic, without Latin letters.
- **Add an everyday name:** add it to `aliases` in `common_exercises.json`. A name can belong to only one exercise.
- **Add a plan:** use exercise `id`s from `exercises.json`. The tests check that every plan passes the plan checker,
  and expect 8 plans, so update that number in `tests/test_knowledge.py`.

## Limits

- The Arabic has only had automatic checks. A fluent speaker who trains should review it.
- The source has no steps for Iron Cross and Side Jackknife, so ours were written by hand.
- The muscles come from the source, and the movement patterns from rules. A qualified trainer should review both.
