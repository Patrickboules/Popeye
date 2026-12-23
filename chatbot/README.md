# Popeye chatbot harness

A gym chatbot harness. For now it runs on a larger ready-made model, `Qwen/Qwen3.5-4B` in
4-bit, until the small Popeye model is good enough to take over. `--model popeye` runs Popeye v2
(`PatrickBLB/popeye-125m-gym-context-sft`, public: a full fine-tune that answers from retrieved exercise
context, with context-aware decoding); `--model popeye-v1` runs the earlier LoRA
(`AhmedYasserEssam/popeye-fitness-sft-v2-lora` on `AhmedYasserEssam/popeye-base-125m`). The harness itself uses only
the Python standard library; the packages in `requirements.txt` are for running a real model.

## Switching models

Each model has a preset in `gym_harness/presets.py` with the settings that suit it.

| | `qwen` (default) | `popeye` |
|---|---|---|
| Runs on | NVIDIA GPU | CPU |
| Prompt | the model's chat template | Popeye's training format |
| Sees chat history | yes | no |
| Who picks tools and looks up notes | the model | fixed rules (`router.py`) |
| Who writes replies | the model | tools and the library first, then the model |
| Workout plans | yes | no |

* One run: `--model popeye`, or set `GYM_MODEL=popeye`.
* For good: set `DEFAULT = "popeye"` in `presets.py`. If you've retrained it, also point
  `MODELS["popeye"]` at the new version.
* If the new Popeye can use notes, add `--policy model --context-in-prompt` to try that.

With `qwen` (`--policy agent`) the model runs the conversation: it decides when to log a workout,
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
   `knowledge/guides.json`. Example plans are in `knowledge/plans.json`. Add your own entries in the same shape.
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

Other model options: `popeye`, `popeye-v1`, `cad:<path>[@revision]`, `lora:<path>`, `hf:<path>`, `hf-4bit:<path>`, `http:<openai-compatible /v1/completions url>`,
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
python evals/run_evals.py --model qwen --out evals/report_qwen.json
```

The eval set (`evals/cases.jsonl`, 31 cases, plus 29 that only run with `--policy agent`) checks safety routing,
tool selection, retrieval, answer source, reply language and whether the final reply keeps
the right numbers. It does not grade the quality of free-form model replies; read those in
the report. Run it against the real model after
each retrain to catch regressions.
