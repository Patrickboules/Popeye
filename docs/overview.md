# How the whole program works

A short tour for the team. For setup and settings, see the [main README](../README.md) and the
[chatbot README](../chatbot/README.md).

## What it is

A gym coach you chat with in English, Egyptian Arabic or Standard Arabic. The project has two parts:

- **The POPEYE model** (`src/popeye/`, `tokenizer/`, `notebooks/`): our own 125.8M-parameter language model, trained from
  scratch and then fine-tuned on fitness questions.
- **The chatbot** (`chatbot/`): the web app around it, with the exercise library, workout plans, workout log and checks.

## Who does what

| Part | Job |
|---|---|
| **Helper model** (larger) | Follows the chat, chooses tools, reads the knowledge base and writes the context. Also writes the replies about plans, logs, food, injuries and anything in Standard Arabic |
| **Small model** (POPEYE, Qwen2.5 0.5B or JAIS) | Writes the answers to exercise questions, using only the question and that context |
| **Code** | Handles safety, runs the tools, checks the work of both models, and saves data. It doesn't choose the facts |

## What happens to a message

```mermaid
flowchart TD
    U[You send a message] --> S{Safety rules}
    S -->|crisis, emergency, steroids| F[Fixed safe reply]
    S -->|anything else| H[Helper model]
    H <-->|reads and saves| T[Tools: exercises, notes,<br>plans, log, calculators]
    H -->|exercise question| X{Is the context right?}
    X -->|no, at most twice| H
    X -->|yes| W[Small model writes]
    W --> C{Is the answer right?}
    C -->|no, one more try| W
    C --> R[Reply]
    H -->|everything else| R
    F --> R
```

Example: **عايز تمارين كتف**

1. **Safety** (`safety.py`) finds nothing dangerous, so the message goes on.
2. **Reading:** the helper model calls `find_exercises` for shoulders and sees up to 4 exercises.
3. **Context:** it writes the facts, for example `- Side Lateral Raise: shoulders (dumbbell), beginner`, and hands them
   over with the question through the `ask_popeye` tool.
4. **Context check:** code sends it back if nothing was read first, or if it is empty, too long, has more than 6
   exercises, names one that isn't in the library, or has the wrong muscle. After two returns it goes through anyway.
5. **Answer:** the small model gets the question and the context, and writes the reply.
6. **Answer check:** code looks for the wrong language, exercises that weren't in the context, wrong muscles and
   repetition. If that passes, the helper model says YES or NO. A failed answer gets one more try.
7. **Reply:** if both tries fail, the better one is shown anyway, and the problem is saved in `traces.jsonl`. With `--fallback`, the helper
   model answers instead. This is off by default.

## The files

**`chatbot/gym_harness/`**

| File | What it does |
|---|---|
| `__main__.py` | Starts the chatbot and reads the command-line options |
| `server.py`, `static/index.html` | The web server and the chat page |
| `harness.py` | Runs the conversation: the steps above, in order |
| `writer.py` | The hand-off to the small model, and the context and answer checks |
| `tools.py` | The tools the helper model can call, and the database |
| `plans.py` | Reads, checks and shows workout plans; knows what may bother an injury |
| `retrieval.py` | Loads and searches the knowledge base |
| `safety.py` | Safety rules for messages and replies |
| `presets.py` | The list of models and their settings |
| `prompt.py` | The prompt format each model was trained on |
| `adapters.py` | Loads and runs the models |
| `arabic.py` | Arabic spelling rules and language detection |
| `router.py` | Simple rules that pick tools when a small model runs without the helper |
| `library_builder.py` | Builds `exercises.json` from its source files |

**`chatbot/knowledge/`** ([details](../chatbot/knowledge/README.md))

| File | What it holds |
|---|---|
| `exercises.json` | The 897 exercises the chatbot uses. Built, so don't edit it by hand |
| `free_exercise_db.json`, `free_exercise_db_ar.json` | The English source, and our Egyptian Arabic names and steps |
| `common_exercises.json` | Popular exercises, with everyday names and common mistakes |
| `guides.json` | 23 training notes, such as sets, rest, splits and protein |
| `plans.json` | 8 example workout plans |

`chatbot/tests/` checks the code without a real model. `chatbot/evals/` runs example conversations.

## What is saved

Both files are created in the folder you start the chatbot from, and are never uploaded to GitHub.

- **`workouts.db`:** the workout log, profile, chats, and plans (the last five versions).
- **`traces.jsonl`:** each turn, for debugging: the message, tools used, context and reply. Look here first when an answer is wrong.

Messages about self-harm, eating disorders or emergencies are never written to either file.

## Run it

```bash
cd chatbot
pip install -r requirements.txt
python -m gym_harness serve              # then open http://localhost:8000
python -m gym_harness serve --fallback   # the helper model answers when the small one fails
```

## Known limits

- **The small models are often wrong.** They can ignore the context, mix up names or describe unsafe technique, and the
  checks miss some of it. More training is the real fix.
- **It is slow.** Exercise answers took about 60 to 80 seconds on an 8 GB laptop GPU.
- **The Arabic steps and safety phrases** still need a fluent speaker, and the exercises and plans a qualified trainer.
- **It isn't medical advice,** and there is no login, so use it only on your own computer.
