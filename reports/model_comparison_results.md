# Model Comparison Results: JAIS-256m-chat vs Qwen2.5-0.5B-Instruct

Two small chat models were fine-tuned with LoRA on the same bilingual gym and exercise Q&A dataset
(`PatrickBLB/gym_exercise_qa`), then compared on its held-out test split of 460 questions: 230 in English and
230 in Egyptian Arabic (116 Arabic-only, 114 code-switched, i.e. English gym terms inside Arabic sentences).

**Headline:** fine-tuned Qwen2.5-0.5B-Instruct beats fine-tuned JAIS-256m-chat on every quality metric, by
about 18–20% overall, while JAIS answers about 19% faster. Qwen's lead is large in English and small in Arabic,
where JAIS names the right muscles as often as Qwen and keeps Arabic-only answers free of English more often.
Fine-tuning improved both models a lot, most of all in Arabic. Both models still often give wrong exercise
advice.

Source notebooks: `lora_sft_jais_256m_chat.ipynb`, `lora_sft_qwen2_5_0_5b_instruct.ipynb` (training) and
`model_comparison_experiments.ipynb` (evaluation). Every generated answer and its scores are in
`reports/comparison_answers.csv` (2,760 rows).

## 1. Models and training

Both models were trained with identical settings so that differences come from the models, not the setup.

| | JAIS-256m-chat | Qwen2.5-0.5B-Instruct |
|---|---|---|
| Base model | `inception42/jais-family-256m-chat` | `Qwen/Qwen2.5-0.5B-Instruct` |
| Pretraining focus | Arabic and English | Multilingual |
| Parameters | 296M | 503M |
| LoRA layers | all attention and MLP projections | all attention and MLP projections |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 | 16 / 32 / 0.05 |
| Trainable parameters | 4.15M (1.40%) | 8.80M (1.75%) |
| Training | 3 epochs, learning rate 2e-4, cosine schedule, effective batch 32 | same |
| Training data | 3,679 examples, stratified by task × language × style | same |
| Training time (Apple M5, 16 GB) | 24 min | 59 min |
| Validation loss, epochs 1 / 2 / 3 | 3.05 / 2.88 / 2.86 | 2.10 / 1.96 / 1.94 |
| Test loss | 2.88 | 1.95 |

Loss values can't be compared between the models, because each model splits text into tokens differently.
Within each model, test loss is close to validation loss, so neither overfit, and the small gain from epoch 2
to 3 shows training had mostly converged.

## 2. Performance evaluation

### 2.1 Metrics and why they were chosen

The task is open-ended text generation: each model writes a free-text answer, and the dataset has one
reference answer per question. Following the guidance for text generation, the models are compared with
quantitative metrics and a qualitative review.

| Metric | What it measures | Why it suits this task |
|---|---|---|
| **ROUGE-1 (F1)** | Words shared with the reference answer, in any order | Checks whether the answer covers the same content (exercises, muscles, sets) without demanding the same wording |
| **ROUGE-L (F1)** | The longest sequence of words shared with the reference, in order | Also rewards similar structure, which matters for step-by-step instructions and workout lists |
| **chrF** | Character sequences shared with the reference | Arabic attaches prefixes and suffixes to words (و "and", ال "the"), so a correct word with a different prefix is a miss for ROUGE but a near-match for chrF; this keeps the English–Arabic comparison fair |
| **Muscle-keyword F1** | Whether the answer names the same muscle groups as the reference (11 groups, English and Egyptian Arabic terms) | A direct correctness check on the `target_muscle` and `muscles_worked` questions, where the right answer is a specific set of muscles |
| **Language-match rate** | Share of answers in the question's style: English with no Arabic, Arabic with no Latin letters, or mostly Arabic with some English terms | The dataset is bilingual and code-switched, so answering in the wrong language or style is a failure that overlap scores don't catch |
| **Seconds per answer** | Generation time per question on the same hardware | The models differ about 1.7× in size, so a quality gain should be weighed against its cost |

All 460 reference answers pass the language-match check, and every metric scores 1.0 when a reference is
compared with itself. Muscle-keyword F1 covers the 148 muscle-task questions whose reference names at least one
muscle group (5 of the 153 don't). The `rouge-score` package's default tokenizer deletes all non-Latin
characters, so a Unicode word tokenizer was used to score Arabic. Overlap scores are low in absolute terms
because answers are long and free-form with a single reference; they serve to compare two models under
identical conditions, not as absolute measures of quality.

All answers were generated with greedy decoding (always the most likely next token, so results are
reproducible), up to 256 new tokens and repetition penalty 1.2, unless an experiment says otherwise.

### 2.2 Overall comparison

| Metric | JAIS | Qwen | Difference |
|---|---|---|---|
| ROUGE-1 | 0.2451 | **0.2952** | Qwen +20% |
| ROUGE-L | 0.1215 | **0.1441** | Qwen +19% |
| chrF | 0.2687 | **0.3175** | Qwen +18% |
| Muscle-keyword F1 | 0.4795 | **0.5664** | Qwen +18% |
| Language match | 77.8% | **79.8%** | Qwen +2.0 points |
| Seconds per answer | **0.71** | 0.87 | JAIS 19% faster |

**Interpretation.** Qwen is better on all five quality metrics, and the overlap metrics and the correctness
check (muscle-keyword F1) agree on a lead of about 18–20%. The language-match difference is small. JAIS is
faster, as expected from a model with 41% fewer parameters, but its speed advantage (19%) is about the same
size as its quality deficit, so Qwen is the better choice wherever quality matters most.

### 2.3 English and Arabic separately

| Metric | English: JAIS | English: Qwen | Arabic: JAIS | Arabic: Qwen |
|---|---|---|---|---|
| ROUGE-1 | 0.2853 | **0.3650** | 0.2049 | **0.2253** |
| ROUGE-L | 0.1256 | **0.1661** | 0.1175 | **0.1221** |
| chrF | 0.2985 | **0.3729** | 0.2389 | **0.2622** |
| Muscle-keyword F1 | 0.4773 | **0.6535** | **0.4817** | 0.4745 |
| Language match | 100% | 100% | 55.7% | **59.6%** |

**Interpretation.**
- **English:** Qwen leads clearly on every metric: +28% ROUGE-1, +32% ROUGE-L, +25% chrF and +37% muscle-keyword
  F1. Both models always answer English questions in English.
- **Arabic:** the gap shrinks to +10% ROUGE-1, +4% ROUGE-L and +10% chrF, and on muscle-keyword F1 JAIS is
  marginally ahead (0.482 vs 0.475). All of Qwen's overall lead in naming the right muscles comes from English.
- Both models score lower in Arabic than in English, and they answer 44% (JAIS) and 40% (Qwen) of Arabic
  questions in the wrong style (Section 3, Experiment 1, shows which kind). JAIS loses less from English to Arabic, which fits its
  Arabic-focused pretraining.

### 2.4 Qualitative evaluation

Six test questions, two per language style, picked at random (seed 42), read with both fine-tuned models'
greedy answers. The full answers are in the last table of `model_comparison_experiments.ipynb`.

| # | Style / task | Question (short) | JAIS | Qwen |
|---|---|---|---|---|
| 1 | Arabic-only / target_muscle | Side delts lagging, only resistance bands at home | Vague; never names a clear exercise; some advice wrong | Recommends upright rows on a bench and machine, ignoring the bands-only constraint |
| 2 | Arabic-only / target_muscle | Quick glute workout, experienced lifter | Wrong muscle: answers as if it were a biceps exercise; repetitive 10-step list | Partly relevant (squat, glute bridge) but adds calf raises and writes exercise names in English in an Arabic-only answer |
| 3 | Code-switched / target_muscle | Weekly sets for the outer biceps head | Lists 12 unrelated exercises (squats, deadlifts, cable crunches) | Relevant curls, but also bench press and flyes; never answers "how many sets" |
| 4 | Code-switched / how_to | Donkey calf raises: feel it more, easier/harder versions, sets | Right structure, but contradicts itself ("harder version: reduce the weight") and repeats sections | Right structure and set count (3 × 12–15), but form cues copied from other exercises (elbows, shoulders) |
| 5 | English / general_qa | Does walking help weight loss, or is HIIT needed? | Incoherent; doesn't answer the question | Correct gist (both work, calorie deficit matters) with some false claims |
| 6 | English / target_muscle | Lagging rear delts, full gym | Vague; no exercises | Fluent but wrong: recommends dumbbell press and triceps pushdowns |

**Observations.**
- **Format and fluency:** both models answer in the requested dialect and copy the dataset's answer format
  (numbered exercises with sets and reps). Qwen follows that format more consistently, which matches its higher
  overlap scores.
- **Correctness:** this is the main weakness of both. JAIS often drifts off-topic or repeats itself, for
  example answering a glute question with a biceps exercise. Qwen stays on topic more often, but frequently
  recommends plausible-sounding wrong exercises, such as pressing movements for rear delts. Qwen's errors are
  more convincing, and so more likely to mislead a user.
- **Language style:** both slip English words into Arabic-only answers. JAIS writes "sets" and "rep"
  (example 1). Qwen writes "rest" (example 1) and whole exercise names in English (example 2), so its slips are
  heavier, consistent with its lower Arabic-only language match in Experiment 1.
- **Safety:** none of the six answers is clearly dangerous, but wrong form cues and "use very heavy weight"
  advice (Qwen, example 4) could lead to poor technique.

## 3. Experimental evaluation

Four experiments investigate what affects the two models' performance. Experiments 1 and 2 analyse the greedy
answers from Section 2; Experiments 3 and 4 each generate one new set of 920 answers.

### Experiment 1: Effect of language and code-switching

**Objective.** JAIS was pretrained mainly for Arabic and English, while Qwen covers many languages. Test
whether either model handles English, Arabic-only or code-switched questions clearly better, and whether
each answers in the right style.

**Setup.** The greedy answers from Section 2, grouped by the question's style.

**Results.**

| Style | n | JAIS ROUGE-L | Qwen ROUGE-L | JAIS chrF | Qwen chrF | JAIS language match | Qwen language match |
|---|---|---|---|---|---|---|---|
| English | 230 | 0.1256 | **0.1661** | 0.2985 | **0.3729** | 100% | 100% |
| Code-switched | 114 | 0.1175 | **0.1280** | 0.2314 | **0.2666** | 64.9% | **86.8%** |
| Arabic-only | 116 | **0.1174** | 0.1163 | 0.2462 | **0.2578** | **46.6%** | 32.8% |

![chrF by language style](figures/chrf_by_style.png)

**Interpretation.**
- Qwen's lead is largest in English, smaller on code-switched questions, and gone on Arabic-only questions,
  where JAIS is marginally ahead on ROUGE-L and Qwen marginally ahead on chrF.
- The language-match rate shows each model leaning toward a different style. JAIS keeps Arabic-only answers
  free of English more often (46.6% vs 32.8%). Qwen mixes in English gym terms readily, which suits
  code-switched questions (86.8% vs 64.9%) but breaks Arabic-only ones.
- Neither model reliably tells Arabic-only and code-switched questions apart: both get Arabic-only answers
  wrong most of the time, usually by inserting English terms such as "sets" or exercise names.

### Experiment 2: Effect of task type

**Objective.** The five task types ask for different kinds of answers. Test whether one model is better at
specific tasks or across the board.

**Setup.** The greedy answers from Section 2, grouped by task. Muscle-keyword F1 applies to the two muscle
tasks only.

**Results.**

| Task | JAIS ROUGE-L | Qwen ROUGE-L | JAIS chrF | Qwen chrF | JAIS keyword F1 | Qwen keyword F1 |
|---|---|---|---|---|---|---|
| how_to (how to do an exercise) | 0.1326 | **0.1540** | 0.2882 | **0.3396** | – | – |
| pairing (supersets, splits, workout days) | 0.1261 | **0.1764** | 0.2543 | **0.3062** | – | – |
| target_muscle (how to train a muscle) | 0.1228 | **0.1448** | 0.2600 | **0.3100** | 0.4630 | **0.5680** |
| muscles_worked (what an exercise trains) | 0.1196 | **0.1341** | 0.2742 | **0.3181** | 0.4964 | **0.5648** |
| general_qa (general gym questions) | 0.1015 | **0.1096** | 0.2546 | **0.3001** | – | – |

![chrF by task](figures/chrf_by_task.png)

**Interpretation.**
- Qwen wins every task on all three metrics, so its advantage is general rather than tied to one kind of
  question.
- Its largest lead is on `pairing` (ROUGE-L +0.050, +40%). These answers are structured workout lists with
  exercises, sets and reps, and Qwen reproduces that format much more closely.
- On the muscle tasks, both models name the right muscle groups only about half the time (keyword F1
  0.46–0.57), confirming the correctness problems seen in the qualitative review.
- `general_qa` has the lowest ROUGE-L for both models, since its open-ended answers have the most valid
  phrasings; `how_to` has the highest chrF for both, since its answers follow a predictable step-by-step
  pattern.

### Experiment 3: Effect of decoding strategy

**Objective.** Test whether the decoding setting changes answer quality, and whether it changes which model
wins.

**Setup.** The same fine-tuned models and questions, answered again with sampling (temperature 0.7, top-p 0.9,
seed 42), compared with the greedy answers.

**Results.**

| Metric | JAIS greedy | JAIS sampling | Qwen greedy | Qwen sampling |
|---|---|---|---|---|
| ROUGE-1 | **0.2451** | 0.2295 | **0.2952** | 0.2810 |
| ROUGE-L | **0.1215** | 0.1084 | **0.1441** | 0.1320 |
| chrF | **0.2687** | 0.2661 | 0.3175 | **0.3177** |
| Muscle-keyword F1 | **0.4795** | 0.4394 | **0.5664** | 0.5228 |
| Language match | 77.8% | **78.7%** | 79.8% | **80.0%** |

**Interpretation.**
- Sampling lowers both ROUGE scores (by 0.012–0.016) and muscle-keyword F1 (by about 0.04) for both models,
  while chrF and language match barely move.
- So sampled answers use similar vocabulary and the same language, but in a different order, and they name
  the right muscles less often. Random choices sometimes swap in a wrong muscle or exercise.
- The ranking doesn't change: Qwen leads under both settings by a similar margin.
- Greedy decoding is the better choice for this task: it scores higher on the content and correctness metrics
  and is reproducible. The sampling run was done once, so differences as small as the chrF and language-match
  changes are within noise.

### Experiment 4: Effect of fine-tuning

**Objective.** Measure how much LoRA fine-tuning improved each model, and whether the ranking already holds
before fine-tuning.

**Setup.** Both models answer all 460 questions again with greedy decoding and the same prompts, but with the
LoRA adapter switched off, i.e. the original `jais-family-256m-chat` and `Qwen2.5-0.5B-Instruct`.

**Results (all 460 questions).**

| Metric | JAIS base | JAIS fine-tuned | Qwen base | Qwen fine-tuned |
|---|---|---|---|---|
| ROUGE-1 | 0.1427 | **0.2451** (+72%) | 0.1875 | **0.2952** (+57%) |
| ROUGE-L | 0.0759 | **0.1215** (+60%) | 0.0903 | **0.1441** (+60%) |
| chrF | 0.2056 | **0.2687** (+31%) | 0.2673 | **0.3175** (+19%) |
| Muscle-keyword F1 | 0.2515 | **0.4795** (+91%) | 0.3618 | **0.5664** (+57%) |
| Language match | **78.7%** | 77.8% | 79.6% | **79.8%** |

**Results by language (ROUGE-L / chrF).**

| | JAIS base | JAIS fine-tuned | Qwen base | Qwen fine-tuned |
|---|---|---|---|---|
| English | 0.1100 / 0.2613 | **0.1256 / 0.2985** | 0.1264 / 0.3481 | **0.1661 / 0.3729** |
| Arabic | 0.0417 / 0.1498 | **0.1175 / 0.2389** | 0.0541 / 0.1864 | **0.1221 / 0.2622** |

**Interpretation.**
- Fine-tuning is the single biggest factor in this study. It raised ROUGE-L by about 60% and muscle-keyword F1
  by 57–91% for both models, which is a larger effect than the choice between the two models.
- The gain is concentrated in Arabic: ROUGE-L grew 2.8× for JAIS (0.042 → 0.118) and 2.3× for Qwen
  (0.054 → 0.122), against +14% and +31% in English. Neither base model had learned to answer gym questions
  in the dataset's Egyptian Arabic style; fine-tuning taught both.
- JAIS gains relatively more on ROUGE-1, chrF and muscle-keyword F1, which narrows its relative gap to Qwen
  (for example, Qwen's chrF lead falls from 30% to 18%). But Qwen is already ahead on every quality metric
  before fine-tuning, so the ranking is the same with or without it.
- Language match didn't improve: the base models already answer in the right language about 79% of the time,
  and fine-tuning didn't fix their Arabic-only failures. A possible cause is the training set itself: about a
  quarter of its examples are code-switched, which may teach both models to insert English gym terms even
  when the question is Arabic-only.

## 4. Conclusions

1. Fine-tuned Qwen2.5-0.5B-Instruct outperforms fine-tuned JAIS-256m-chat by about 18–20% on content and
   correctness metrics, on every task and with both decoding settings. JAIS is 19% faster.
2. The gap depends on language: it is large in English and small in Arabic, where JAIS matches Qwen at naming
   the right muscles and keeps Arabic-only answers free of English more often. JAIS's Arabic pretraining
   partly makes up for its smaller size.
3. LoRA fine-tuning was essential. It multiplied Arabic ROUGE scores by 2.3–3.6× for both models and
   improved muscle-keyword F1 by 57–91%.
4. Greedy decoding scores better than sampling on content and correctness and is reproducible, so it is the
   better setting for this task.
5. Overlap scores and fluency overstate quality. Both models name the right muscles only about half the time
   and often give wrong exercise advice, so neither is reliable enough to coach users without further work,
   such as more or higher-quality training data, larger base models, or retrieval from a verified exercise
   database.

## 5. Limitations

- Each question has one reference answer, so correct answers worded differently score lower.
- ROUGE and chrF measure overlap, not correctness. Muscle-keyword F1 checks which muscles are named, not whether
  the exercises are right. The qualitative review covers six questions, enough to show clear problems but not
  to measure how often they occur.
- Each model was trained once with one seed, and the sampling run was done once. Small differences, such as
  the Arabic muscle-keyword F1 tie or the chrF changes in Experiment 3, may not hold across runs.
- Timing was measured on an Apple M5 laptop and varies by a few percent between runs; the relative speed of
  the two models is more reliable than the absolute numbers.
