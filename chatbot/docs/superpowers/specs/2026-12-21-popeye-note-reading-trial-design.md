# Popeye note-reading trial: design

Status: on hold since 2026-12-22. The chatbot uses the larger model (approach 3) for now; Popeye
replaces it later if it becomes good enough. The training trial below is not built.

## Why
The chatbot should answer in the model's own words, using the gym notes as context, instead of
pasting library entries. `PatrickBLB/popeye-125m-gym-context-sft` uses its context only weakly, so
decoding settings alone don't make it reliable. This trial finds out whether a short, mixed
fine-tune makes Popeye read notes accurately without getting worse at general coaching.

## Goals
- Measure note-reading and general coaching separately, before and after training.
- Reach a clear go / no-go on building the full dataset.
- Handle greetings with fixed replies (user's decision).

## Non-goals
- A finished chatbot. Expanding the notes and the reply checker follow only if the trial works.
- Strong open-ended answers, such as full training plans.
- Uploading a model or dataset anywhere.

## Failure even if it runs
- Note scores rise because the model memorised training facts, not because it reads the note.
- General coaching or Egyptian Arabic gets clearly worse.

## Approaches considered
1. **Decoding settings only.** Cheapest, but in a 10-question probe it still changed facts
   ("weeks" became "days"). Its settings are kept as part of the setup.
2. **Fine-tune Popeye on mixed data (proposed).** Targets the actual weakness; needs new data and a
   check for forgetting.
3. **Larger ready-made model (e.g. Qwen3.5-4B in 4-bit).** Likely the best answers, untested here,
   but no longer Popeye. This is the fallback if the trial fails.

## Training data (about 600 examples)
| Share | Content |
|---|---|
| 55% | Question + note -> answer containing only what the note says |
| 35% | Original `PatrickBLB/gym_exercise_qa` training examples, unchanged, including motivation |
| 10% | Missing or irrelevant note -> says it doesn't have that information |

- Greetings, thanks and goodbyes are left out; the harness answers them.
- About a third of the note and missing-note examples are Egyptian Arabic questions with English notes.
- Numbers, units, muscles and equipment are varied between examples, so the answer can only come
  from the note. Altered facts are for training only and never enter `knowledge/`.
- Notes include tool results (1RM, calories, logged sets).
- Examples are script-built from many hand-written phrasings. Arabic phrasings need a review by a
  fluent speaker.
- Prompt format is exactly the one on the model card, with loss on answer tokens only.

## Training
- Start from revision `16ff4139c0a74c0bc8959a49f0faa73fedbd5456`; full fine-tune on the local RTX 4060.
- Low learning rate (start at 2e-5), at most 3 epochs, keep the checkpoint with the best mixed
  validation loss.
- Save to a new local folder. The current model stays untouched.

## Greetings
- Fixed English and Egyptian Arabic replies, used only when the whole message is a greeting, thanks
  or goodbye. "Hi, how do I squat?" still goes to the model.
- Safety checks run first, as they do now.

## Evaluation
The current and trained models get the same prompts and the same decoding.
- **Note questions:** 60 (40 English, 20 Arabic), using exercises and topics absent from training.
  A reply passes if it states the asked-for fact and contradicts nothing in the note.
- **Changed-note test:** the same question with an altered note must produce the altered answer. This
  catches memorisation.
- **Missing-note questions:** 15; a pass is admitting the information isn't there.
- **General questions:** 30 from the dataset's test split, compared on loss and by reading replies
  side by side without knowing which model wrote them.

**Go** if note-question passes rise by at least 20 percentage points, most changed-note cases
pass, and general loss is no more than 5% worse. Otherwise adjust the mix once, then
reconsider the larger model.

## If it's a go
Full dataset, more notes with Arabic names, the reply checker, and the harness switch to
model-written replies. Code keeps doing calculations, logging and safety.

## Left to the builder
File layout, batch size, exact phrasings and the script that scores note answers.
