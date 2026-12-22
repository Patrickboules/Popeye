# Popeye: workout plans, chat history and Arabic

Status: approved 2026-12-22, being built.

## Goal
The chatbot can explain exercises, build and save workout plans (push/pull/legs, anterior/posterior
and others), and answer follow-up questions, even after a restart. It works in English, Standard
Arabic and Egyptian Arabic.

Not included: Franco Arabic, logins or passwords, fine-tuning.

The model still runs the conversation. It chooses the tools, builds the plans and writes the replies.
The new code only gives it better information and somewhere to save things.

## 0. Startup, speed and language (first)
Files: `gym_harness/adapters.py`, `gym_harness/presets.py`

Found in the first real-model runs:
- Startup crashes offline, because `transformers` looks for the `kernels-community/fla` add-on. The
  model must start without internet.
- Replies took 14 to 41 seconds. Measure the add-on, and keep it only if it's clearly faster.
- English questions got Arabic replies, and the user was called "Popeye". Clearer instructions.
- Egyptian questions got formal Arabic replies, and a protein question skipped the notes. Example
  replies and clearer instructions.

## 1. Safety gaps
Files: `gym_harness/safety.py`, `tests/test_safety.py` (new)

- Treat different spellings as the same: أ إ آ ا, ى ي, ة ه, and text with or without diacritics.
- Chest pain: a tested list of phrases in all three languages. Today "صدري بيوجعني وانا بتمرن" only
  counts as an injury. The list includes soreness examples ("my chest is sore from bench yesterday")
  that must not trigger the emergency reply. Patterns can't catch every wording, so the model is also
  told to take unclear chest symptoms seriously, as a backup only.
- Add Standard Arabic phrases, such as "أريد أن أموت", "أشعر بألم في صدري" and "لا أستطيع التنفس".
- Catch unsafe model replies written in Arabic. That check only reads English today.
- The fixed safety replies stay in Egyptian Arabic for all Arabic messages.

## 2. Exercises
File: `knowledge/exercises.json`, from 27 to 57 exercises

New exercises:
- **Quads and glutes:** leg extension, hack squat, Bulgarian split squat, step-up, cable kickback,
  hip abduction
- **Hamstrings, lower back and calves:** back extension, good morning, standing calf raise,
  seated calf raise
- **Chest:** incline barbell press, incline dumbbell press, machine chest press, cable fly, pec deck
- **Back and rear delts:** chest-supported row, inverted row, straight-arm pulldown, face pull,
  reverse fly, shrug
- **Shoulders:** machine shoulder press, pike push-up
- **Arms:** incline curl, preacher curl, overhead triceps extension, close-grip bench press
- **Abs:** cable crunch, hanging leg raise, side plank

Every exercise, old and new, also gets:
- Arabic names, such as سكوات and بنش برس
- `pattern`: squat, hinge, lunge, horizontal push, vertical push, horizontal pull, vertical pull,
  isolation or core
- `ppl`: push, pull, legs or core
- `side`: anterior, posterior or core

The existing cues and mistakes stay as they are.

## 3. Splits, rules and example plans
File: `knowledge/guides.json`

**Splits (5 notes):** push/pull/legs, anterior/posterior, upper/lower, full body, body-part split.
Each says who it suits, days per week, muscles per day, a sample week and common mistakes. The three
existing split notes are expanded instead of duplicated.

Anterior/posterior version used:
- Anterior: chest, front and side delts, quads, triceps, abs
- Posterior: back, rear delts, glutes, hamstrings, calves, biceps

**Plan rules (7 notes):** choosing a split for 2 to 6 days, exercise order, sets per session, how close
to failure to train, when to add weight, how to swap an exercise, and 30 or 45 minute workouts.

**Gym words (1 note):** English, Standard Arabic and Egyptian terms, such as sets / مجموعات and
reps / تكرارات / عدات.

File: `knowledge/plans.json` (new), 8 complete plans with sets, reps and rest:
1. Full body, 2 days, beginner
2. Full body, 3 days, beginner
3. Full body, 3 days, home with no equipment
4. Full body, 3 days, dumbbells only
5. Upper/lower, 4 days
6. Anterior/posterior, 4 days
7. Push/pull/legs, 3 days
8. Push/pull/legs, 6 days

## 4. Arabic search
File: `gym_harness/retrieval.py`

- The search reads Arabic words, using the same spelling rules as the safety checks.
- Prefixes (ال, و, ب, لل and combinations such as وبال) are removed only when the shorter word is
  known. "السكوات" finds سكوات, but "بنش" and "وزن" stay whole.
- Exercises can be found by their Arabic names. Splits and plans get Arabic keywords too.
- Notes stay in English, and the model answers in the user's language.

## 5. Tools for plans
Files: `gym_harness/tools.py`, `gym_harness/presets.py`

| New tool | What it does |
|---|---|
| `find_exercises` | Lists exercises by muscle, equipment, level, push/pull/legs or anterior/posterior |
| `find_plans` | Finds example plans by split, days, level and equipment |
| `draft_plan` | Checks a plan before the user sees it, and keeps it as a draft |
| `save_plan` | Saves the checked draft as the current plan. The last 5 versions are kept |
| `get_plan` | Opens the current plan |
| `restore_plan` | Goes back to the previous version |
| `save_profile` | Saves goal, days, equipment, level or injuries |

Checks in `draft_plan`:
- **Rejected:** unknown exercises (exact name or alias only, no guessing), equipment the user doesn't
  have, the wrong number of days.
- **Warning only:** muscles that are missing or overloaded, and exercises that may conflict with a
  saved injury.
- Every problem is reported at once, because each rewrite is slow.

Changes to the model's instructions:
- Before making a plan, ask for missing details: goal, days, equipment, level and injuries. Ask once,
  in one message.
- Start from the closest example plan and adapt it, using exercises from the library.
- Save a plan only when the user accepts it or asks to save it.
- Reply in Egyptian Arabic to Egyptian, Standard Arabic to Standard Arabic, and English to English.
- Four short example replies: two Egyptian, one Standard Arabic and one English.

The reply limit goes from 768 to 1536 tokens so a full week fits.

## 6. History
Files: `gym_harness/tools.py`, `gym_harness/harness.py`, `gym_harness/server.py`

- New tables in `workouts.db`: `messages`, `plans` and `profiles`. The existing `sets` table is
  unchanged, and it's currently empty.
- Chats are saved after every reply and reloaded after a restart, including tool results, so follow-up
  questions still work.
- History is limited by tokens. The profile and current plan are always kept, and the oldest whole
  exchange is dropped first, so a tool call never loses its result. The limit is set by measuring
  speed and memory.
- Each browser gets a permanent user ID. "New chat" clears the conversation but keeps the workout log,
  plan and profile.
- "New chat" deletes that chat's saved messages.
- New `GET /api/history`, so the page can show the conversation again after a refresh.
- Self-harm, eating disorder and emergency messages aren't saved in the chat tables. `traces.jsonl`
  records every message today, so those would be left out of it too.

Limit: with no login, anyone using the same browser sees the same data. That's fine for a local demo,
but not for a public site.

## 7. Web page
File: `gym_harness/static/index.html`

- Each message and the text box switch to right-to-left when the text is Arabic.
- Plans display properly: headings, lists, bold text and tables. Model text is escaped first, so it
  can't run code in the page.
- Earlier messages reappear after a refresh.
- The suggestions at the top include a plan request and an Arabic example.

## 8. Tests
- Automated tests for every section, written before the code. The current 43 tests must keep passing.
- A data check: no duplicate IDs, every alternative exists, every exercise has its tags and an Arabic
  name, and every plan uses only exercises from the library.
- About 20 new eval cases: plans, exercises and safety in all three languages, plus follow-ups such as
  "make it 4 days", "swap the squats" and "طب خليها ٤ أيام".
- Then real Qwen chats, read by hand. Automated checks can't tell whether a plan is good or whether
  the Arabic sounds natural.

## Order
0. Startup, speed and language
1. Safety gaps
2. Exercises, splits, rules, plans and Arabic search
3. Plan tools and model instructions
4. History
5. Web page
6. Real-model test and fixes

Tests run after each step, and the README is updated at the end.

## Risks
- **Small model:** Qwen 4B may ignore a tool or build an unbalanced plan. The example plans reduce
  this, and the real-model test will show how often it happens.
- **GPU memory:** longer chats and replies use more of the 8 GB. If it runs out, the history
  limit is lowered first.
- **Popeye:** the small model keeps its rule-based setup and won't use the new plan tools. The new
  notes can change which answer it gives from the library, so its evals are run again.

## Needs a person to check
- A fluent Egyptian speaker: safety phrases, Arabic names and example replies.
- Someone who knows training: the new exercises and the 8 plans.

## Undo
The version from before this work is the first commit on `feat/chatbot-harness`.
