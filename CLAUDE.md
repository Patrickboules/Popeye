# POPEYE

POPEYE is a ~100M-parameter bilingual GPT-style model (English / Arabic, with a focus on Egyptian Arabic) trained from scratch.

## Data pipeline

Done so far: raw download, Type A preparation, and the tokenizer (see below).
Do NOT tokenize into training shards or write model training code unless asked.

### Environment
- Check where we're running (local / Colab / GPU server), free disk space (need ~15 GB), RAM, and Python version.
- Install only: `datasets`, `huggingface_hub`, `tokenizers`, `pyarrow`, `tqdm`.
- If not logged in to Hugging Face, ask the user to run `huggingface-cli login`. Do not ask for or handle tokens directly.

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
`tokenizer/metaspace/`: `models.BPE(byte_fallback=True)`, 32,768 vocab, Metaspace + Punctuation(isolated) + Digits pre-tokenizer, ByteFallback + Metaspace decoder, special tokens `[EOS]` and `[PAD]`, the Type B normaliser inside `tokenizer.json`. Trained on 1.2B characters (15% of the prepared corpus) in the corpus mix (23% Egyptian / 27% Standard / 50% English). Round-trips 100% on held-out text.

## Repository layout
- `notebooks/`: exploratory notebooks.
  - `english_pipeline_EDA.ipynb`: EDA and preprocessing of a FineWeb sample.
  - `exercise_db_EDA.ipynb`: EDA of the free-exercise-db dataset.
- `src/`: Python source code.
  - `dataset_downloader.py`: streams the token budgets from the Hub into `data/raw/<source>/` shards.
  - `corpus_cleaner.py`: Type A (run once, offline, on the raw corpus). `TypeAPreparation` removes URLs/emails/@mentions, Franco-Arabic, boilerplate lines and repeated emoji, and drops documents with mojibake and Arabic documents with >= 20% Latin letters (`prepare_document()`, `clean_dataframe()`). `CorpusCleaner` runs it over `data/raw/` into `data/clean/` and applies `TOKEN_CAPS` (English 1B). Run the file to prepare the corpus.
  - `normalization_pipeline.py`: `NormalizationPipeline`, Type B (training AND inference). Character normalisation as a Hugging Face `normalizers.Sequence`, attached to the tokenizer so it ships inside `tokenizer.json` (`build_normalizer()`, `normalize_text()`).
  - `tokenizer_trainer.py`: trains the BPE tokenizer on a sample of `data/clean/` and writes `tokenizer/metaspace/`.
  - `training_shards.py`: encodes `data/clean/`, splits long documents at paragraph/sentence boundaries, and packs whole pieces into 1024-token windows in `data/tokens/<source>/{train,val}_*.npy`.
  - `popeye_tokenizer.py`: `PopeyeTokenizer`, the interface to `tokenizer/metaspace/tokenizer.json` (`encode`, `encode_batch`, `decode`, `normalize`, `tokens`, `eos_id`, `pad_id`, `vocab_size`).
  - `training/`: pre-training loop. `Trainer` (gradient accumulation, bf16/fp16/fp32, AdamW, cosine schedule, eval, atomic checkpoints, exact resume), `StepSampler` (data order depends only on the step), `TrainConfig`, and `train.py` (CLI: `python -m popeye.training.train --data-dir data/processed/pretraining --out-dir runs/popeye`). Reads `train.bin` / `eval.bin` from `data/pack_corpus.py` through `PackedDataset`.
  - `model_config.py`: `ModelConfig`, the model's sizes (vocab 32,768, context 1,024, embedding 768, 12 layers, 12 heads; about 125.8M parameters with a separate, untied output layer), with validation, `num_parameters()`, `save()` / `load()`.
  - `noise_profiler.py`: measures noise and the Type A + B impact on samples, and writes `reports/noise_profile.{md,json}`.

## Conventions
- Type A vs Type B: anything destructive or corpus-only goes in Type A. Character-level rules that must match at inference go in Type B, written only with HF `normalizers` (no back-references, so one rule per character where needed).
- All code is class-based: put logic in classes. A `__main__` block only instantiates a class and calls it.
- Token counts are estimated as `ceil(chars / chars_per_token)` with a fixed ratio per source (see `SourceConfig` in `src/dataset_downloader.py`). Do not download a tokenizer to count tokens.
- This folder is its own git repo, nested inside the `NLP` course repo. The parent `../pyproject.toml` (uv, Python >= 3.14) manages dependencies, so add packages with `uv add`.
- Commits are made in the user's name only. Do not add a Claude co-author line.
