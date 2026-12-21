# POPEYE

POPEYE is a ~125.8M-parameter bilingual LLaMA-style language model (English / Arabic, with a focus on Egyptian Arabic) trained from scratch, then fine-tuned as a gym and exercise advisor. The project also fine-tunes two existing small chat models (JAIS-256m-chat, Qwen2.5-0.5B-Instruct) on the same gym dataset and compares all three.

## Status (2026-12-19)

| Stage | State | Where |
|---|---|---|
| Raw download, Type A cleaning, tokenizer, training windows | Done | `data/` (local), `tokenizer/metaspace/` |
| Model architecture | Done | `src/popeye/modeling/` |
| Pretraining (first run) | Done: 3,800 steps, ~2B tokens, val ppl 36.96 | `docs/pretraining_run.md`; checkpoints on Drive |
| Gym/exercise SFT dataset | Done: 4,599 examples, train/validation/test 3,679/460/460 | `PatrickBLB/gym_exercise_qa` |
| LoRA SFT: JAIS-256m-chat, Qwen2.5-0.5B-Instruct | Done | `notebooks/lora_sft_*.ipynb`; adapters `PatrickBLB/jais-256m-chat-gym-lora`, `PatrickBLB/qwen2.5-0.5b-instruct-gym-lora` |
| POPEYE continued pretraining + LoRA SFT | Done | `notebooks/popeye_excercise_pretraining2_finetuning.ipynb`; continued-pretrained base `AhmedYasserEssam/popeye-base-125m`, adapter `AhmedYasserEssam/popeye-fitness-sft-v2-lora` |
| Three-model comparison (JAIS, Qwen, POPEYE) | Done | `notebooks/model_comparison_experiments.ipynb`, outputs in `reports/` |

Open items:
- `src/popeye/data/sft_dataset_builder.py` and `sft_generation_guide.md` exist only locally; they were never committed (an older `.gitignore` rule, `data/`, silently ignored everything under `src/popeye/data/`; `main` now uses `/data/`). Commit them.
- The SFT dataset was re-split 80/10/10 after `assemble` ran (see SFT dataset below). `SFTDatasetAssembler` still writes the old 90/10 `train`/`val` split, so re-running `assemble` would overwrite the published split.
- The comparison notebook's interpretation cells may still need writing up for the course report.

Do NOT start new training or fine-tuning runs unless asked.

## Data pipeline

### Environment
- Check where we're running (local / Colab / GPU server), free disk space (need ~15 GB), RAM, and Python version.
- Data pipeline installs: `datasets`, `huggingface_hub`, `tokenizers`, `pyarrow`, `tqdm`, `torch`, `pandas`.
- If not logged in to Hugging Face, ask the user to run `hf auth login`. Do not ask for or handle tokens directly.
- **SFT and comparison notebooks need `transformers==4.46.3`, `peft==0.13.2`, `accelerate<1.2`** (plus `rouge-score`, `sacrebleu` for the comparison). JAIS ships custom model code (`trust_remote_code`) that imports helpers removed in transformers 5.x, and its model class has no `GenerationMixin`, so `.generate()` breaks from 4.50 on. The notebooks pip-install these only on Colab.
- **Local Mac environment:** `~/.venvs/popeye-sft` (Python 3.13, the pinned versions above, papermill), registered as the Jupyter kernel "Python 3.13 (popeye-sft)". The project's own `../.venv` (Python 3.14, transformers 5.x) can't run JAIS.

### Token budget
Budgets are in POPEYE tokens (final tokenizer in `tokenizer/metaspace/`), counted on the prepared corpus in `data/clean/`.

| Source           | Target | Prepared tokens | Docs      | Dataset                    | Config        |
|------------------|--------|-----------------|-----------|----------------------------|---------------|
| Egyptian Arabic  | all of it | 485.3M       | 823,237   | `HuggingFaceFW/fineweb-2`  | `arz_Arab`    |
| Standard Arabic  | fills Arabic to ~1B | 557.5M | 654,477 | `HuggingFaceFW/fineweb-2` | `arb_Arab`    |
| **Arabic total** | ~1B    | 1,042.8M        |           |                            |               |
| English          | 1B (capped) | 1,000.0M   | 1,291,461 | `HuggingFaceFW/fineweb`    | `sample-10BT` |

Egyptian Arabic has only one ~1.1 GB file, so it cannot grow. English is cut to 1B by `TOKEN_CAPS` in `corpus_cleaner.py` (`data/clean/en_fineweb/cap.json`); the raw shards keep the rest.
The first plan (600M / 400M / 1B) was measured with Qwen2.5's tokenizer, which overstated Arabic by ~45%.

### Tokenizer (final)
`tokenizer/metaspace/`: `models.BPE(byte_fallback=True)`, 32,768 vocab, Metaspace + Punctuation(isolated) + Digits pre-tokenizer, ByteFallback + Metaspace decoder, special tokens `[EOS]` (id 0) and `[PAD]` (id 1), the Type B normaliser inside `tokenizer.json`. No `[UNK]` (byte fallback handles unseen text) and no `[BOS]` (`[EOS]` also acts as the separator between documents). Trained on 1.2B characters (15% of the prepared corpus) in the corpus mix (23% Egyptian / 27% Standard / 50% English). Round-trips 100% on held-out text.

### Training windows
- `training_shards.py` packed the corpus into `data/tokens/<source>/{train,val}_*.npy`: long documents split at paragraph, then sentence, clause and word boundaries; pieces packed best-fit-decreasing into 1024-token windows (`[PAD]` filler); val is a 0.5% split by hash of the document id. Totals: arz 476,969 / arb 550,209 / en 984,608 train windows, ~10K val windows (`data/tokens/report.json`).
- Pretraining actually reads `train.bin` / `eval.bin` produced by `pack_corpus.py` from `PatrickBLB/2B_Arabic_english` (2.0B train tokens, 41.7M eval tokens), through `PackedDataset`.

### Model (LLaMA-style, ~125.8M parameters)
`src/popeye/modeling/`: `ModelConfig` (vocab 32,768, context 1,024, embedding 768, 12 layers, 12 attention heads, 4 KV heads for grouped-query attention, SwiGLU feed-forward, RMSNorm, RoPE theta 500,000, untied output layer), `Embeddings`, `MultiHeadAttention` (GQA + RoPE), `FeedForward` (SwiGLU), `RMSNorm`, `TransformerBlock`, `PopeyeForCausalLM` (full model, `num_parameters()`). `src/popeye/inference/generation.py` does autoregressive generation with top-k/top-p filtering and the KV cache.

### Pretraining (first run)
Full details in `docs/pretraining_run.md`.
- `src/popeye/training/`: `Trainer` (gradient accumulation, bf16/fp16/fp32, AdamW, cosine schedule, eval, atomic checkpoints, exact resume), `StepSampler` (data order depends only on the step), `TrainConfig`, `eval_by_source.py` (per-source held-out loss). CLI: `python -m popeye.training.train --data-dir data/processed/pretraining --out-dir runs/popeye`.
- 3,800 steps × 512 windows × 1,024 tokens (~1.99B tokens, just under one epoch), peak lr 6e-4 cosine to 6e-5, on Colab (T4, then L4/A100, resumed across GPUs).
- Final val loss 3.61, perplexity 36.96, no overfitting. Per source (bits per character): English 1.267, Standard Arabic 1.474, Egyptian Arabic 1.521.
- Checkpoints (`best.pt`, `ckpt_0003800.pt`) are on Drive, not in git. `src/popeye/inference/publish_to_hub.py` publishes weights-only packages (private by default).

### SFT dataset: gym and exercise Q&A
`src/popeye/data/sft_dataset_builder.py` (local only, see Status) builds a bilingual instruction-tuning dataset from `yuhonas/free-exercise-db` (GitHub, Unlicense) and `its-myrto/fitness-question-answers` (HF). Published at `PatrickBLB/gym_exercise_qa`.

- **Classes:** `SFTSourceDownloader` (fetches the two raw sources), `ExerciseCatalog` (the 251 popular, effective exercises in `POPULAR`, cleaned of typos/HTML debris/duplicates), `FitnessQACleaner` (filters and topic-tags fitness-qa, nutrition excluded), `SeedPlanner` (plans ~4.6K seeds with context), `SFTDatasetAssembler` (validates generated conversations and writes the splits), `SFTDatasetBuilder` (runs `prepare` / `assemble`).
- **Tasks and shares** (`SeedPlanner.TASK_SHARES`): how to do an exercise 30%, targeting a specific muscle 17%, pairing/grouping exercises (supersets, muscle days, weekly splits, exercise order) 17%, muscles worked by an exercise 16%, general gym Q&A 20%.
- **Language:** half English, half Egyptian Arabic. Egyptian seeds split evenly between `arabic_only` (zero Latin letters) and `code_switched` (gym terms in English inside Egyptian sentences). Muscle names use popular gym terms (chest, lats, rear delts, glutes, quads, or their Egyptian equivalents), never textbook anatomy.
- **Generation workflow:** `prepare` writes seed batches to `data/sft/seeds/batch_*.jsonl`; an LLM (subagents, following `sft_generation_guide.md`) writes one conversation per seed to `data/sft/generated/batch_*.jsonl`; `assemble` validates (language/dialect/length/duplicates) and writes `stats.json` plus a 90/10 split by question group.
- **Final split:** the assembled 4,599 examples were re-split 80/10/10, stratified on `task|language|style` (15 strata, proportions preserved in every split): train 3,679 / validation 460 / test 460. This split is on the Hub and in `data/sft/{train,validation,test}.jsonl`; the old `val.jsonl` was removed.
- Lengths: median 231 / max 741 POPEYE tokens; with the prompt template, max 688 JAIS tokens and 884 Qwen tokens.
- **Context version (for RAG-style SFT):** `sft_dataset_builder.py context` (`SFTContextAdder`) reads the published split and writes `data/sft/context/{train,validation,test}.jsonl` + `stats.json`: each row gets a `context` string with the facts its answer was written from (catalog entries as `- Name: main muscles + helpers (equipment)` lines, plus level/mechanic/steps for single-exercise tasks; the original fitness-qa answer for `general_qa`). 15% of rows keep an empty context (retrieval found nothing); 30% of single-exercise rows get one unrelated distractor entry. Contexts that don't fit 1,024 tokens keep the candidates the answer names; arabic_only ones can't be matched and are dropped. Result: 3,606 / 455 / 451 rows (87 dropped), context median ~190 / max ~750 tokens. ~100 seeds have empty candidate lists (a `SeedPlanner._enforce_equipment` bug when no exercise matches the named equipment), so those rows have no context (`none_seed_empty`).

### LoRA SFT
Shared settings for JAIS, Qwen and POPEYE: LoRA r=16, alpha 32, dropout 0.05 on all attention and MLP projections; 3 epochs, lr 2e-4 cosine, 3% warmup, effective batch 32; prompt tokens masked out of the loss. The JAIS and Qwen notebooks batch training with `StratifiedBatchSampler`: every 32-example optimizer step is a proportional sample of the 15 `task|language|style` strata, fed to the GPU as consecutive micro-batches with gradient accumulation.

| | JAIS-256m-chat | Qwen2.5-0.5B-Instruct | POPEYE |
|---|---|---|---|
| Notebook | `lora_sft_jais_256m_chat.ipynb` | `lora_sft_qwen2_5_0_5b_instruct.ipynb` | `popeye_excercise_pretraining2_finetuning.ipynb` |
| Target modules | `c_attn`, `c_proj`, `c_fc`, `c_fc2` (`fan_in_fan_out=True`: JAIS layers are `Conv1D`) | `q/k/v/o_proj`, `gate/up/down_proj` | See the notebook |
| Prompt format | JAIS's own `### Instruction ... [|Human|] ... [|AI|] ... ### Response :` template, Arabic preamble for Arabic questions | Tokenizer chat template + fitness-coach system prompt | See the notebook |
| `MAX_SEQ_LEN` | 768 | 1,024 | — |
| Trainable params | 4.15M (1.40%) | 8.80M (1.75%) | — |
| Adapter | `PatrickBLB/jais-256m-chat-gym-lora` | `PatrickBLB/qwen2.5-0.5b-instruct-gym-lora` | `AhmedYasserEssam/popeye-fitness-sft-v2-lora` (on the continued-pretrained base `AhmedYasserEssam/popeye-base-125m`) |
| Result | val loss 3.05 / 2.88 / 2.86, test 2.88 (local Mac run, 24 min) | val loss 2.10 / 1.96 / 1.94, test 1.95 (local Mac run, 59 min) | test loss 3.97 → 2.95 with the adapter (ppl 52.9 → 19.1) |

- POPEYE was first continued-pretrained on exercise text, then LoRA-fine-tuned on `PatrickBLB/gym_exercise_qa`. The notebook's SFT preparation step also enriches the data with WGER exercises.
- Losses can't be compared between models, because each model tokenizes differently.
- The `PatrickBLB/*` adapters are public (the `push_to_hub` default).
- Locally trained adapters and checkpoints live in `notebooks/jais-256m-chat-gym-lora/` and `notebooks/qwen2.5-0.5b-instruct-gym-lora/` (~450 MB, untracked). Don't commit them.
- **JAIS gotcha:** never enable JAIS's built-in gradient checkpointing. Its checkpointed path drops the ALiBi `position_bias`, so the model would train with no position information.
- **Running on a 16 GB Mac (MPS):** bf16 weights; JAIS 2 examples per pass × 16 accumulation, Qwen 1 × 32; `torch_empty_cache_steps=1` (Qwen also clears the cache after every pass via a callback); `PYTORCH_MPS_HIGH_WATERMARK_RATIO` 0.6 (JAIS) / 0.75 (Qwen), so a memory spike errors out instead of swapping. Without these, MPS's cache of freed memory grows until the machine swaps.

### Context SFT (full fine-tune, local)
`src/popeye/training/context_sft.py` (`ContextPrompt`, `ContextSFTData`, `ContextSFT`, `AnswerMetrics`): full fine-tune on `data/sft/context/`, prompt `### System / ### Context (omitted when empty) / ### User / ### Assistant`, 3 epochs, effective batch 32 (1 x 32 on a 16 GB Mac; 2 x 16 ran out of memory), lr 1e-4 cosine, best checkpoint by validation loss. Trained model: `release` = `popeye-125m-release@f9d2acf`. A second base, `stage2` = `popeye-base-125m@c7374aa`, was tried and dropped (tied on chrF, worse Arabic-only language match); its model was deleted, results kept in `reports/context_sft/`. Outputs: `runs/context-sft/<name>/final`, `reports/context_sft/` (both untracked).
- Gotchas: POPEYE's `forward(**kwargs)` makes HF Trainer skip dividing the loss by gradient accumulation (set `trainer.model_accepts_loss_kwargs = False`); `model.generate()` fails on transformers 5.23 (Cache object vs POPEYE's tuple cache), so evaluation uses its own greedy loop with repetition penalty 1.2.
- Results on the comparison's 100 test questions (85 with context): release chrF 0.277 / keyword F1 0.478 / language match 0.88; stage2 0.284 / 0.480 / 0.84 (old POPEYE LoRA 0.203 / 0.405 / 0.91, Qwen 0.323 / 0.517 / 0.81). Best validation loss 2.308 / 2.314, flat after epoch 2. Arabic-only language match: release 0.92, stage2 0.72. Grounding is still weak: test loss with vs without context 2.277 vs 2.334, and only 19-23 of 51 answers name an exercise from the context (references: 32).

`notebooks/model_comparison_experiments.ipynb` compares the three fine-tuned models (JAIS, Qwen, POPEYE) on a 100-question subset of `test`, stratified by `task|language|style` (seed 42, run on a Colab L4). The notebook writes its tables and charts to `reports/` (`performance_*.csv`, `fine_tuning_effect.csv`, `sampling_comparison.csv`, `qualitative_examples.csv`, `popeye_token_loss_comparison.csv`, `runtime_info.json`, chrF charts).

- **Performance evaluation (rubric section 3):** ROUGE-1 and ROUGE-L (with a Unicode word tokenizer, since `rouge-score`'s default tokenizer deletes Arabic), chrF (fairer to Arabic word forms), muscle-keyword F1 (on the muscle tasks), language-match rate (answer in the question's style), seconds per answer, plus a qualitative review of six answers. It also reports overall, by-language and POPEYE next-token-loss tables.
- **Experimental evaluation (rubric section 2):** four experiments, on language and code-switching, task type, decoding (greedy vs sampling) and the effect of fine-tuning (adapter on vs off).

Overall results (100 questions, greedy):

| Model | ROUGE-1 | ROUGE-L | chrF | Keyword F1 | Language match | s/answer |
|---|---|---|---|---|---|---|
| JAIS | 0.235 | 0.119 | 0.266 | 0.492 | 0.83 | 0.94 |
| Qwen | **0.291** | **0.145** | **0.323** | **0.517** | 0.81 | 2.20 |
| POPEYE | 0.210 | 0.109 | 0.203 | 0.405 | **0.91** | 1.10 |

- Qwen is best on the overlap metrics and keyword F1.
- POPEYE scores lowest on overlap but best on language match, especially Arabic-only questions (0.92, vs 0.56 for JAIS and 0.32 for Qwen).
- Fine-tuning helps all three a lot, POPEYE most (chrF 0.075 → 0.203).
- All three often give wrong exercise advice despite fluent answers.
- An earlier two-model run on all 460 test questions (JAIS vs Qwen, same metrics) produced `reports/model_comparison_results.md`. A later commit on `main` (`de502ac`) removed that report; it's recoverable from commit `8439102`.

## Repository layout
- `notebooks/`: `english_pipeline_EDA.ipynb`, `exercise_db_EDA.ipynb` (EDA); `colab_pretrain.ipynb` (pretraining on Colab); `lora_sft_jais_256m_chat.ipynb`, `lora_sft_qwen2_5_0_5b_instruct.ipynb`, `popeye_excercise_pretraining2_finetuning.ipynb` (fine-tuning); `model_comparison_experiments.ipynb` (three-model comparison).
- `src/popeye/data/`: `dataset_downloader.py` (streams the token budgets into `data/raw/<source>/`), `corpus_cleaner.py` (Type A: `TypeAPreparation` + `CorpusCleaner`), `normalization_pipeline.py` (Type B `NormalizationPipeline`, lives inside the tokenizer), `noise_profiler.py` (noise/cleaning impact reports), `training_shards.py` (`.npy` windows), `pack_corpus.py` + `packed_dataset.py` (pretraining `train.bin`/`eval.bin`), `sft_dataset_builder.py` + `sft_generation_guide.md` (SFT dataset; local only).
- `src/popeye/tokenization/`: `bilingual_tokenizer.py` (`BilingualTokenizer`, the interface to `tokenizer/metaspace/tokenizer.json`), `tokenizer_trainer.py`.
- `src/popeye/modeling/`: `model_config.py`, `embeddings.py`, `attention.py`, `feedforward.py`, `rms_norm.py`, `rope.py`, `transformer_block.py`, `model.py`.
- `src/popeye/training/`: `trainer.py`, `train_config.py`, `train.py`, `step_sampler.py`, `lr_schedule.py`, `checkpointing.py`, `eval_by_source.py`.
- `src/popeye/inference/`: `generation.py`, `publish_to_hub.py`.
- `tests/unit/`, `tests/integration/`: pytest suites (`pyproject.toml` sets `testpaths` and `--import-mode=importlib`).
- `docs/pretraining_run.md`: pretraining run record.
- `reports/`: generated outputs. The folder is in `.gitignore`; committed report files were force-added.
- `pyproject.toml`: packages `src/` as `popeye-gym-advisor` (so Colab can install the cloned repo) and configures pytest.

## Conventions
- Every task the user gives is delegated to a sub-agent (Agent tool); do not do the task manually in the main conversation.
- Type A vs Type B: anything destructive or corpus-only goes in Type A. Character-level rules that must match at inference go in Type B, written only with HF `normalizers` (no back-references, so one rule per character where needed).
- All code is class-based: put logic in classes. A `__main__` block only instantiates a class and calls it.
- Token counts for the pretraining corpus are estimated as `ceil(chars / chars_per_token)` with a fixed ratio per source (see `SourceConfig` in `dataset_downloader.py`); the SFT dataset's exact lengths are measured with the real tokenizer.
- This folder is its own git repo, nested inside the `NLP` course repo. The parent `../pyproject.toml` (uv, Python >= 3.14) manages the local data-pipeline dependencies, so add packages there with `uv add`. Fine-tuning and evaluation use the pinned environment described under Environment.
- Model weights, adapters, checkpoints and `/data/` stay out of git; share them through the Hub or Drive.
- Commits are made in the user's name only. Do not add a Claude co-author line.
