# POPEYE

A bilingual gym coach in English and Arabic, with a focus on Egyptian Arabic. This repo holds both
parts of the project:

1. **The POPEYE model:** a 125.8M-parameter language model trained from scratch on about 2 billion
   tokens, then fine-tuned to answer fitness questions.
2. **The chatbot:** a web app that explains exercises, builds and saves workout plans, logs workouts
   and answers follow-up questions.

## Try the chatbot

You need Python 3.11 or newer and an NVIDIA GPU. It was tested on an RTX 4060 laptop GPU (8 GB) with
WSL 2, where replies take about 5 to 50 seconds.

```bash
git clone https://github.com/Patrickboules/Popeye.git
cd Popeye/chatbot
pip install -r requirements.txt
python -m gym_harness serve
```

Open http://localhost:8000. The first run downloads about 9 GB; later runs use the saved copy.

Some things to ask:

- `Give me a 4 day anterior posterior plan. Full gym, intermediate, build muscle, no injuries.`
- `swap the leg press for something else`
- `I squatted 100kg for 3 sets of 5 today`
- `عايز جدول تمرين ٣ أيام في الجيم، مبتدئ وعايز اضخم ومعنديش إصابات`

No GPU? `python -m gym_harness serve --model popeye` runs the small POPEYE model (v2, public weights) on
the CPU, without workout plans. `--model popeye-v1` runs the earlier LoRA version, whose weights are
private, so it needs access from the team and `hf auth login`.
See [chatbot/README.md](chatbot/README.md) for settings, the API and how it works.

## How the chatbot works

The language model runs the conversation: it chooses the tools and writes the replies. Code checks
the parts where a small model makes mistakes.

```mermaid
flowchart LR
    U[User message] --> S{Safety rules}
    S -->|crisis or emergency| F[Fixed safe reply]
    S -->|everything else| M[Language model]
    M <--> T[Tools: notes, plans,<br>workout log, calculators]
    T <--> D[(Gym notes and SQLite)]
    M --> C{Checks: plan, saved claims,<br>unsafe advice}
    C -->|problem| M
    C -->|ok| R[Reply]
```

It includes 57 exercises with English and Arabic names, 5 training splits and 8 example plans.

## The POPEYE model

A GPT-style decoder with rotary positions (RoPE), grouped-query attention, RMSNorm and SwiGLU. It has
12 layers, 12 heads, 768-wide embeddings, a 1,024-token context and its own 32,768-token bilingual
tokenizer.

| Stage | What was done |
|---|---|
| Data | About 1B tokens of English and 1B of Arabic (485M Egyptian, 557M Standard) from FineWeb and FineWeb-2 |
| Pretraining | 3,800 steps, just under one pass over the data, on Colab GPUs |
| Fitness training | Continued pretraining on exercise text, then LoRA fine-tuning on [`gym_exercise_qa`](https://huggingface.co/datasets/PatrickBLB/gym_exercise_qa) |

**Pretraining results** on held-out text, about 1M tokens per language. Compare languages by bits per
character, because the tokenizer splits them differently.

| Language | Loss | Perplexity | Bits per character |
|---|---:|---:|---:|
| English | 3.46 | 31.7 | 1.27 |
| Standard Arabic | 3.83 | 46.1 | 1.47 |
| Egyptian Arabic | 3.71 | 40.7 | 1.52 |

**Fitness answers compared** on 100 held-out questions, after fine-tuning each model with LoRA on the same
dataset:

| Model | Size | ROUGE-1 | chrF | Muscle keyword F1 | Right language |
|---|---:|---:|---:|---:|---:|
| **POPEYE** | 126M | 0.210 | 0.203 | 0.405 | **91%** |
| JAIS | 256M | 0.235 | 0.266 | 0.492 | 83% |
| Qwen2.5 | 0.5B | **0.291** | **0.323** | **0.517** | 81% |

POPEYE is the smallest of the three. It matches the user's language best, and scores lowest on answer
quality. Fine-tuning helped it a lot: its language match rose from 49% to 91%, and its chrF from 0.075
to 0.203. These scores measure overlap with one reference answer, not whether the advice is correct.

More detail: [pretraining run](docs/pretraining_run.md), [comparison
notebook](notebooks/model_comparison_experiments.ipynb), [result files](reports/).

## Repository layout

| Folder | Contents |
|---|---|
| `chatbot/` | The chatbot: app, gym notes, tests and evals |
| `src/popeye/` | The model: data pipeline, tokenizer, architecture, training and publishing |
| `tokenizer/` | The trained tokenizer |
| `notebooks/` | Data exploration, pretraining, fine-tuning and the model comparison |
| `reports/` | Comparison results and charts |
| `docs/` | Notes on the pretraining run |
| `tests/` | Tests for the model code |

## Work on the code

The model and the chatbot are separate: each has its own `requirements.txt` and tests.

```bash
# model code, from the repo root
pip install -r requirements.txt
pip install -e .
python -m pytest

# chatbot, no GPU or model needed
cd chatbot
pip install pytest
python -m pytest tests
python evals/run_evals.py --model echo
```

To pretrain the model, follow [`notebooks/pretrain.ipynb`](notebooks/pretrain.ipynb).

## Models and data

| | Hugging Face | Access |
|---|---|---|
| Fitness base model | `AhmedYasserEssam/popeye-base-125m` | private |
| Fitness LoRA | `AhmedYasserEssam/popeye-fitness-sft-v2-lora` | private |
| Fitness model v2 (answers from retrieved context) | [`PatrickBLB/popeye-125m-gym-context-sft`](https://huggingface.co/PatrickBLB/popeye-125m-gym-context-sft) | public |
| Pretraining data | [`PatrickBLB/2B_Arabic_english`](https://huggingface.co/datasets/PatrickBLB/2B_Arabic_english) | public |
| Fitness questions | [`PatrickBLB/gym_exercise_qa`](https://huggingface.co/datasets/PatrickBLB/gym_exercise_qa) | public |
| Fitness questions with retrieved context | [`PatrickBLB/gym_exercise_qa_context`](https://huggingface.co/datasets/PatrickBLB/gym_exercise_qa_context) | public |

## Limits

- **This is not medical advice.** The chatbot can be wrong. See a doctor or physiotherapist about pain
  or injuries.
- The Arabic safety phrases still need checking by a fluent speaker, and the exercises and plans by a
  qualified trainer.
- There is no login, so the chatbot is for local use, not a public website.
