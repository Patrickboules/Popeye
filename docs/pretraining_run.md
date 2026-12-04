# POPEYE pretraining run (first run)

- Model: `PopeyeForCausalLM`, 125.8M parameters, context 1,024, vocab 32,768.
- Data: `PatrickBLB/2B_Arabic_english` revision `d5b7ac761714001d57df217b8a2266a969e1285a`, packed with `pack_corpus.py`.
  Train 2,713,116 docs / 2,002,827,716 tokens; eval 55,754 docs / 41,726,627 tokens.
- Settings: 3,800 steps x 512 windows x 1,024 tokens (about 1.99B tokens, just under one epoch), warmup 200,
  peak lr 6e-4 cosine to 6e-5, AdamW (wd 0.1, betas 0.9/0.95), grad clip 1.0, seed 1337.
- Hardware: Colab (T4 test, then L4 and A100). Runs were resumed from checkpoints across GPUs; bf16 on L4/A100.
  Throughput: about 27,000 tokens/s on L4, about 101,000 tokens/s on A100.

## Results (validation: 512 fixed windows, 524,288 tokens)

| step | val_loss | val_ppl |
|-----:|---------:|--------:|
| 2750 | 3.6803 | 39.66 |
| 3500 | 3.6214 | 37.39 |
| 3750 | 3.6111 | 37.01 |
| 3800 | 3.6099 | 36.96 |

Final train loss about 3.57 to 3.60 (no overfitting). `grad_norm` stayed about 0.2 to 0.3.

## Results per source (best.pt = step 3,800; about 1M held-out tokens per source)

Run with `python -m popeye.training.eval_by_source`. Held-out documents use the same hash bucket as `pack_corpus.py`.

| source | documents | tokens | val_loss | val_ppl | bits per char | chars per token |
|---|---:|---:|---:|---:|---:|---:|
| English (`en_fineweb`) | 1,307 | 1,001,472 | 3.4568 | 31.72 | 1.267 | 3.94 |
| Standard Arabic (`arb_standard`) | 942 | 1,011,712 | 3.8297 | 46.05 | 1.474 | 3.75 |
| Egyptian Arabic (`arz_egyptian`) | 1,854 | 1,010,688 | 3.7069 | 40.73 | 1.521 | 3.51 |

- Compare languages by bits per character: the tokenizer splits them differently (3.5 to 3.9 characters per token).
- English is easiest. Egyptian Arabic has the highest bits per character, so it is the weakest source per character
  even though its per-token loss is lower than Standard Arabic. It also has the shortest tokens (3.51 characters per token).
- Bits per character uses raw document characters, so it is approximate for Arabic (the tokenizer normalizes text first).
- Same caveats as above: about 1M tokens per source, and tokenizer/eval independence is unverified.

## Caveats

- The eval set is small (524,288 tokens), so values are noisy.
- The tokenizer was trained on a random sample of the prepared corpus; whether it overlapped the eval split is unverified,
  so the effect on eval cleanliness is unknown (probably negligible).
- Samples at step 3,800 are fluent Arabic (including Egyptian dialogue) and English, but repeat, drift and are unreliable
  on facts. This is a base model, not instruction-tuned.

## Artifacts

Checkpoints (`best.pt`, `ckpt_0003800.pt`) are on Drive (`popeye/runs/pretrain-t4`); not stored in git.
