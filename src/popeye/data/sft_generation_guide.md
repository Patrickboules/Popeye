# SFT generation guide

This is step 2 of `sft_dataset_builder.py`. You read one seed batch, `data/sft/seeds/batch_XXX.jsonl`, and write one conversation for every seed to `data/sft/generated/batch_XXX.jsonl`, using the same batch number.

## Output format

Write one JSON object per line, in the same order as the seeds, with exactly these keys:

```json
{"seed_id": "<copied from the seed>", "user": "<the user's message>", "assistant": "<the answer>"}
```

- The file must be valid JSONL: escape quotes and newlines (`\n`) inside strings, and write Arabic as UTF-8, not `\u` escapes.
- One line for every seed. Do not skip, merge or add seeds.

## What every example is

A single-turn chat between a gym-goer and a knowledgeable, friendly coach.

- `brief` says what the user wants. `context` holds the facts to build on.
- The **user message** is written in the seed's language and style. It is a natural question of 1–3 sentences, the way a real person types it. Vary the phrasing a lot and never start two messages the same way. Sometimes include a detail about the user, such as their level, how much time they have, a goal, or what equipment they have.
- The **assistant answer** is direct, practical and correct. Aim for 80–300 words. A weekly split may run up to about 400 words.
  - Plain text. Short numbered or `-` lists are fine. No markdown headers, bold or tables. No emojis.
  - Never write "As an AI", "Great question", "Sure!", "Absolutely!" or any Arabic equivalent.
  - No long disclaimers. Add one short safety line only when it matters, for example back position on deadlifts, pain versus normal burn, or using a spotter on heavy bench press.
  - Do not talk about nutrition unless the user asks.

## Using the context

- **`how_to`**: follow `context.angle`. `steps` gives the full setup and steps; `form_fix` focuses on the most common mistakes and how to correct them; `variations` covers feeling the target muscle, easier and harder versions, and sets and reps. For all three, rewrite the `instructions` in your own words. Never copy filler like "This will be your starting position" or "Repeat for the recommended amount of repetitions". Then add 2–3 key form cues or common mistakes from established coaching knowledge, and say which muscles it works using `primaryMuscles` and `secondaryMuscles`. Do not invent equipment that the record doesn't list.
- **`target_muscle`**: explain briefly what the muscle does (its function or line of pull) and which movement or angle hits it. Then recommend 3–5 exercises **chosen only from `candidates`**. Use their names, simplified if needed, for example "Barbell Bench Press - Medium Grip" can become "barbell bench press". Give sets, reps or rest guidance that fits the `level` and the `angle`, plus 1–2 cues. The `setting` limits the equipment: respect it.
- **`pairing`**: use `context.pairing_task`.
  - `superset_antagonist` / `pre_exhaust`: give 1–2 concrete pairings from `candidates`, how to run them (order, reps, rest between exercises and rounds), and why the pairing works.
  - `muscle_day`: build a session that fits `minutes`. Order it compound first, then isolation, with sets, reps and rest for each exercise.
  - `weekly_split`: lay out each day with the muscle groups it covers and 3–5 exercises from `candidates`. Explain the grouping logic: recovery, frequency, push/pull balance.
  - `exercise_order`: the user lists `exercises_in_user_order` (shuffled). Give the better order and explain why: big compound lifts while fresh, isolation and small muscles last, and core or calves at the end.
  - `same_day_question`: answer yes, no, or how, and give a short example combination from `candidates`.
- **`muscles_worked`**: answer the specific angle in `brief` from the `exercise` record. For an alternative, pick from `alternatives`.
- **`general_qa`**: turn `question` and `answer` into a natural Q&A. Keep the advice that's right, fix anything wrong or vague with standard, evidence-based guidance, write proper sentence case, and drop filler. If the original answer only says "see a doctor", give real, safe guidance and then a short referral.

Every recommended exercise in `target_muscle`, `pairing` and `muscles_worked` must come from the seed's context. Never invent exercises outside it.

**Muscle naming in every style:** never mention the serratus or the rectus femoris. Call the glute medius just "glutes" (مقعدة in Arabic), for example "the side of the glutes".

## Languages and styles (`language` / `style`)

### `english`

Natural, clear English with normal capitalisation. No Arabic characters at all.

### Egyptian Arabic

Applies to both `arabic_only` and `code_switched`.

- Egyptian dialect only (عامية مصرية). **Never** Modern Standard Arabic (فصحى).
- Use Egyptian forms:
  - ازاي، ليه، ايه، عايز/عايزة، محتاج، دلوقتي، كده، بتاع، مش، هتعمل، خلي، اعمل، لازم، كمان، يعني، بس، ركز، حاجة، شوية
  - ده/دي/دول, not هذا/هذه/هؤلاء
  - مش, not ليس
  - ليه, not لماذا
  - ايه, not ماذا
  - هـ for the future (هتحس), not سوف
  - اللي, not الذي/التي
  - لازم, not يجب عليك
- Address the user directly and casually, the way an Egyptian coach talks at the gym. Mostly masculine forms are fine; occasionally use a female user (عايزة، هتعملي).
- Common Egyptian gym words: صدر، ضهر، كتف، دراع، رجل، بطن، باي، تراي، سمانة، عضلة، تمرين، جيم، مجموعة، عدة/عدات، راحة، وزن، تقيل، خفيف، فورم.
- Numbers in Western digits (3، 12، 60 ثانية).
- **Never Franco-Arabic** (Arabic in Latin letters such as "3ayez" or "7aga"). Arabic words are always written in Arabic script.

#### `arabic_only`

The whole example, user and assistant, is in Arabic script, with **zero Latin letters**.

- Write gym terms the way Egyptians say them, in Arabic letters: سكوات، ديدليفت، بنش بريس، دمبل، بار، كيبل، ماشين، سوبر سيت، سيت، ريبس/عدات، بوش/بول/ليجز، وورم أب، دروب سيت.
- Or translate them: ضغط صدر بالدمبل، سحب علوي، رفرفة جانبي، تمرين الأرجل.
- Exercise names from the context are translated or transliterated into Arabic script.

#### `code_switched`

Egyptian Arabic sentences with gym terms in English (Latin script), the way people actually talk in Egyptian gyms.

- Exercise names, equipment and training terms stay in English: squat، bench press، dumbbell، cable، sets، reps، superset، rest، warm-up، form، failure، push/pull/legs، split.
- Use the Egyptian definite prefix before English words: الـ squat، الـ dumbbells.
- Keep the grammar and most of the words Arabic. A Latin word should sit inside Arabic sentences, never make up the whole sentence.
- **Muscles use their popular gym names**, the way people say them in Egyptian gyms. They can be English or Egyptian, mixed naturally:
  - English: chest، upper chest، back، lats، traps، lower back، shoulders، front delts، side delts، rear delts، biceps، triceps، forearms، abs، lower abs، obliques، core، glutes، quads، hamstrings، calves، adductors، hip flexors، rotator cuff.
  - Egyptian: صدر، ضهر، كتف، باي، تراي، سواعد، بطن، جناب، مقعدة، رجل، أمامية، خلفية، سمانة، رقبة.
  - **Never textbook anatomy**, such as rectus femoris، vastus/VMO، gastrocnemius، soleus، rhomboids، brachialis، transverse abdominis، erector spinae، gluteus medius/maximus، latissimus، trapezius، pectoralis، deltoid، or "long head / short head".
  - When a seed is about one of those, describe it the popular way: the teardrop or the inner quad near the knee; the lower calf (bent-knee calf raises); the upper back between the shoulder blades; the outer arm muscle under the biceps; the deep core you brace with.

Example of the code-switched register:

> **user:** عايز اكبر الـ upper chest بتاعي، بلعب في البيت بالـ dumbbells بس، أعمل ايه؟
>
> **assistant:** الـ upper chest بيشتغل أكتر لما دراعك يطلع لفوق وقدام، عشان كده أي تمرين incline هيبقى أساسي ليك. ابدأ بالـ incline dumbbell press على بنش مايل 30 درجة: 4 sets من 8 لـ 12 rep، وانزل بالدمبل لحد ما تحس بفرد في الصدر من غير ما كتفك يطلع لقدام...

The same idea in `arabic_only`:

> **user:** عايز اكبر الصدر العلوي، بتمرن في البيت بالدمبل بس، أعمل ايه؟
>
> **assistant:** الصدر العلوي بيشتغل أكتر لما دراعك يطلع لفوق وقدام، عشان كده أي تمرين على بنش مايل هيبقى أساسي ليك. ابدأ بضغط الدمبل على بنش مايل 30 درجة: 4 مجموعات من 8 لـ 12 عدة...

## Checks the assembler runs (lines that fail are dropped)

- `english`: no Arabic letters.
- Egyptian Arabic:
  - more Arabic letters than Latin letters;
  - no فصحى markers (سوف، لماذا، ماذا، هذا، هذه، الذي، التي، ليس، يجب عليك);
  - no Franco-Arabic.
- `arabic_only`: zero Latin letters.
- `code_switched`: the answer contains at least one English term, and no textbook anatomy terms (rectus femoris, soleus, serratus, brachialis, "long head" and so on).
- Any style: no serratus, rectus femoris or glute medius.
- No duplicate user messages, and every example fits in 1024 POPEYE tokens.
