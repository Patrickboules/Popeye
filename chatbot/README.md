# Popeye chatbot harness

A gym chatbot harness with three small fine-tuned models to choose from: POPEYE 125M, Qwen2.5 0.5B and JAIS 256M.
A larger helper model runs behind each of them: it follows the chat, reads the knowledge base and writes the context, and
the small model writes the coaching answers. The harness itself uses only the Python standard library; the packages in
`requirements.txt` are for running real models.

## Switching models

Pick a model from the menu in the web page, or start with `--model <name>` (or `GYM_MODEL=<name>`). Chats, the workout
log and plans stay when you switch. The default is `DEFAULT` in `gym_harness/presets.py`.

| Menu | `--model` | The small model on its own |
|---|---|---|
| POPEYE 125M (default) | `popeye-qwen` | `popeye` |
| Qwen2.5 0.5B | `qwen-gym-qwen` | `qwen-gym` |
| JAIS 256M | `jais-gym-qwen` | `jais-gym` |

Not in the menu: `popeye-lora` (the older POPEYE from the three-model comparison; private, so you need access and
`hf auth login`).

How a coaching question is answered:

1. The helper model reads the knowledge base, rewrites the message as a full question and writes the context for it. Code checks that
   context against the library and sends mistakes back, at most twice. A search it already made is refused.
2. Code puts that context, unchanged, in the small model's own training format (`writer.py`). Only
   POPEYE was trained with a context block; the other two get the facts after the question.
3. The small model writes the answer. If the checks find a problem it tries once more, and the better answer is shown
   anyway. What the checks found is saved in `traces.jsonl`, not shown on the page. `--fallback` lets the helper model answer instead.

The context each answer was written from is saved in `traces.jsonl`.

The helper model writes the replies about plans, logging, calculations, food, injuries, greetings and off-topic messages,
and anything in Standard Arabic, because the small models weren't trained for those.

JAIS's code predates transformers 5, so `JaisAdapter` loads its weights itself. On the 460 test questions the losses
match the training notebooks: JAIS 2.881 (2.882), Qwen2.5 1.948 (1.947).

With `--policy agent` (the menu models use it) the helper model runs the conversation: it decides when to log a workout,
calculate something or search the notes, and words every reply itself. The code only
steps in where a small model isn't reliable:

* **Safety:** self-harm, medical emergencies, eating disorders and steroid dosing get a set safe
  reply, and unsafe model output is replaced. For injuries the model writes the advice, using a list
  of exercises that usually load that joint.
* **Plans** (`plans.py`): every plan is checked before the user sees it. Unknown exercises, missing
  equipment or the wrong number of days are rejected; unbalanced volume and injury conflicts are
  warnings. The checked plan is inserted into the reply, so what is shown is what was checked.
* **Saving:** if the model says something was saved and it wasn't, it has to fix that first.

## What is saved

`workouts.db` holds the workout log, chats, profile and the last five versions of each plan. Chats
survive a restart. "New chat" deletes that chat and keeps the rest. Self-harm, eating-disorder and
emergency messages are never written to it or to `traces.jsonl`. There is no login: each browser gets
its own ID, so don't use this on a public site as it is.

## Languages

English, Standard Arabic and Egyptian Arabic. The notes are in English; every exercise, split and
plan also has Arabic names, so Arabic searches work. The Arabic safety phrases, names and example
replies in `presets.py` need checking by a fluent speaker, and the exercises and plans by someone who
knows training.

## What testing the Popeye model showed

* **Prompt format.** The harness uses the exact training prompt from
  `notebooks/popeye_excercise_pretraining2_finetuning.ipynb` (cell 35):
  `### System:\n<system prompt>\n\n### User:\n<question>\n\n### Assistant:\n`, with the
  same system prompt. On 40 validation examples it gives the lowest answer loss of the
  formats tried (2.947, against 2.963 without the system prompt and up to 3.036 for others).
* **Decoding** matches the evaluation notebook: temperature 0.7, top-p 0.9, repetition
  penalty 1.2, up to 256 new tokens.
* **Single turn.** Training examples are one question and one answer, so by default the
  model sees no chat history and no tool or knowledge text (`--history N` and
  `--context-in-prompt` turn those on).
* **Context.** 1024 tokens. The prompt is capped at about 700 tokens and the adapter
  never lets prompt plus reply run past the window. Tool descriptions are not sent to
  the model by default (`--model-tools` turns them on) because it wasn't trained on them.
* **Injected context doesn't help.** Adding knowledge-base notes or a system prompt to the
  prompt didn't lower answer loss, so the model doesn't use them yet.
* **Reply quality.** The model has the right tone and format (lists, sets and reps,
  Egyptian Arabic), but the content is often wrong or off topic. See
  `evals/report_popeye_v2.json`. That's why the default `--policy grounded` answers from
  tools and the knowledge base whenever they cover the question, and only uses the model
  for everything else.
* **Speed.** About 3 to 30 seconds per model reply on a 4-core CPU, depending on length.
  Tool and knowledge answers are instant.

## How a message flows with Popeye's settings

1. **Input guardrails** (`safety.py`, English and Egyptian Arabic; have a native speaker
   review the Arabic patterns and replies). Self-harm, medical emergencies, eating-disorder
   behaviour and steroid/SARM dosing are answered with a fixed safe reply, and the model
   never sees them. Injuries and medical conditions are allowed through with a caution note.
2. **Router + tools** (`router.py`, `tools.py`). A small model is unlikely to call
   functions reliably, so clear intents are detected with rules and the tool runs first:
   workout logging (SQLite), history, personal bests, exercise info, 1RM and maintenance
   calories. If the model can emit `<tool>{"name": ..., "args": {...}}</tool>`, those
   calls run too (up to 2 rounds).
3. **Retrieval** (`retrieval.py`). BM25 over `knowledge/exercises.json` and
   `knowledge/guides.json`. Example plans are in `knowledge/plans.json`. Add your own guides and plans in the same shape.
   `exercises.json` is built, so don't edit it by hand. Its sources are `free_exercise_db.json` (897 English exercises from
   [free-exercise-db](https://github.com/yuhonas/free-exercise-db), public domain), `free_exercise_db_ar.json` (their Egyptian
   Arabic names and steps) and `common_exercises.json` (the popular ones, listed first, with everyday names and common mistakes).
   After changing one of them, run `python -m gym_harness.library_builder`.
   See [knowledge/README.md](knowledge/README.md) for the format of each file.
4. **Prompt** (`prompt.py`). Uses the tokenizer's chat template if it has one, otherwise
   a `### System / ### User / ### Assistant` format. **Match this to your SFT format.**
5. **Model** (`adapters.py`). LoRA, plain HF checkpoint, HTTP server, or any Python function.
6. **Grounding and output checks.** If the model drops the numbers from a tool result,
   the tool result is appended. Unsafe output (drug doses, crash diets, "train through
   pain") is replaced.

Every turn is written to `traces.jsonl` for debugging.

## Run it

Run these from the `chatbot/` folder.

```bash
pip install -r requirements.txt

# terminal chat (the first run downloads about 9 GB)
python -m gym_harness chat

# web UI + API at http://127.0.0.1:8000
python -m gym_harness serve

# try the pipeline with no model at all
python -m gym_harness serve --model echo
```

Other model options: the names above, `lora:<path>`, `hf:<path>`, `hf-4bit:<path>`, `http:<openai-compatible /v1/completions url>`,
`http-simple:<url>` (`{"prompt"}` in, `{"text"}` out), `py:my_module:generate`.

Flags worth knowing: `--policy model` to let the model write every reply,
`--model-tools` to let the model emit `<tool>` calls, `--template chat` for a model with a
chat template, `--history`, `--max-new-tokens`, `--temperature`, `--repetition-penalty`. Anything
you leave out comes from the model's preset; raw specs like `lora:<path>` use Popeye's settings.

If downloads fail with a `xethub` error behind a proxy, set `HF_HUB_DISABLE_XET=1`.

## API

`POST /api/chat` with `{"message": "...", "session_id": "optional", "user_id": "optional"}`
returns `{"reply", "session_id", "safety", "tools", "references", "latency_s"}`.
`POST /api/reset` with `{"session_id", "user_id"}`. `GET /api/history?session_id=...&user_id=...`.
`GET /api/health`.

## Tests and evals

```bash
python -m pytest tests                     # unit tests, no model needed
python evals/run_evals.py --model echo     # harness behaviour
python evals/run_evals.py --model popeye-qwen --out evals/report_popeye_qwen.json
```

The eval set (`evals/cases.jsonl`, 31 cases, plus 29 that only run with `--policy agent`) checks safety routing,
tool selection, retrieval, answer source, reply language and whether the final reply keeps
the right numbers. It does not grade the quality of free-form model replies; read those in
the report. Run it against the real model after
each retrain to catch regressions.
