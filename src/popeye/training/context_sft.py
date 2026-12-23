"""Full fine-tuning of POPEYE on the gym SFT set with retrieved context, and evaluation of the result.

Reads ``data/sft/context/{train,validation,test}.jsonl`` (written by ``sft_dataset_builder.py context``).
Each prompt carries the facts the answer was written from in a ``### Context:`` block; rows with an empty
context leave the block out, so the model also learns to answer without retrieval.

The model is trained from one base:
    release   AhmedYasserEssam/popeye-125m-release   pretraining stage 1 only
A second base, popeye-base-125m (stage 1 + continued pretraining on English exercise text), was also tried and
dropped: tied on chrF, worse Arabic-only language match (0.72 vs 0.92).

Evaluation scores each model on the 100 test questions of ``reports/evaluation_subset.csv`` (the subset of the
three-model comparison), with the same decoding and metrics as that notebook (greedy, repetition penalty 1.2,
256 new tokens; sentence chrF, muscle keyword F1, language match), plus test loss with and without the context.

Usage (from Popeye/):
    ../.venv/bin/python -m src.popeye.training.context_sft train release
    ../.venv/bin/python -m src.popeye.training.context_sft evaluate release
    ../.venv/bin/python -m src.popeye.training.context_sft compare
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.75")  # error out instead of swapping on a 16 GB Mac
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.5")

import pandas as pd
import torch
from sacrebleu.metrics import CHRF
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


@dataclass(frozen=True)
class BaseModel:
    repo: str
    revision: str


class ContextPrompt:
    """The SFT prompt; the same text must be built at inference, with the retriever's entries as context."""

    SYSTEM = ("You are a helpful, bilingual (English / Egyptian Arabic) gym and fitness coach. "
              "Answer clearly, safely, and in the same language and style as the question.")

    @classmethod
    def build(cls, question: str, context: str) -> str:
        block = f"### Context:\n{context}\n\n" if context else ""
        return f"### System:\n{cls.SYSTEM}\n\n{block}### User:\n{question}\n\n### Assistant:\n"


class ContextSFTData:
    """Tokenizes the context splits; only the answer and its [EOS] count towards the loss."""

    MAX_TOKENS = 1024

    def __init__(self, data_dir: Path, tokenizer) -> None:
        self.data_dir = data_dir
        self.tokenizer = tokenizer

    def rows(self, split: str) -> list[dict]:
        return [json.loads(line) for line in (self.data_dir / f"{split}.jsonl").read_text().splitlines()]

    def encode(self, row: dict, drop_context: bool = False) -> dict:
        prompt = ContextPrompt.build(row["messages"][0]["content"], "" if drop_context else row["context"])
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = self.tokenizer.encode(row["messages"][1]["content"], add_special_tokens=False)
        ids = (prompt_ids + answer_ids + [self.tokenizer.eos_token_id])[:self.MAX_TOKENS]
        labels = ([-100] * len(prompt_ids) + ids[len(prompt_ids):])[:len(ids)]
        return {"input_ids": ids, "labels": labels}

    def split(self, name: str, drop_context: bool = False) -> list[dict]:
        return [self.encode(r, drop_context) for r in self.rows(name)]

    def collate(self, batch: list[dict]) -> dict:
        width = max(len(b["input_ids"]) for b in batch)
        pad = self.tokenizer.pad_token_id
        return {
            "input_ids": torch.tensor([b["input_ids"] + [pad] * (width - len(b["input_ids"])) for b in batch]),
            "labels": torch.tensor([b["labels"] + [-100] * (width - len(b["labels"])) for b in batch]),
            "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (width - len(b["input_ids"])) for b in batch]),
        }


class ContextSFT:
    """Trains and evaluates one base model; outputs go to runs/context-sft/<name>/ and reports/context_sft/."""

    BASES = {
        "release": BaseModel("AhmedYasserEssam/popeye-125m-release", "f9d2acfd5d648ea24f15a1a3f49fdd7f10b989b2"),
    }
    # full fine-tune: 3 epochs, effective batch 32 (1 x 32 accumulation: 2 x 16 ran out of memory on a 16 GB Mac),
    # lr 1e-4 cosine with 3% warmup
    EPOCHS = 3
    MICRO_BATCH = 1
    ACCUMULATION = 32
    EVAL_BATCH = 2
    LR = 1e-4
    WARMUP_SHARE = 0.03
    WEIGHT_DECAY = 0.01
    SEED = 42
    # decoding of the three-model comparison
    MAX_NEW_TOKENS = 256
    REPETITION_PENALTY = 1.2
    # which tokens the repetition penalty applies to: "all" (prompt + generated, as in the comparison notebook; the
    # prompt includes the context, so copying exercise names and muscles from it is penalised) or "generated"
    PENALTY_SCOPE = "all"
    # context-aware decoding (Shi et al. 2023): logits (1 + alpha) * with context - alpha * without; 0 turns it off
    CAD_ALPHA = 0.0
    # named decoding configs for evaluate_decoding: (penalty scope, CAD alpha)
    DECODING = {
        "base_all": ("all", 0.0),
        "pen_gen": ("generated", 0.0),
        "cad05": ("generated", 0.5),
        "cad10": ("generated", 1.0),
    }

    def __init__(self, name: str, root: Path | None = None, run_name: str | None = None,
                 train_data_subdir: str = "context", test_data_subdir: str = "context") -> None:
        self.base = self.BASES[name]
        self.name = run_name or name  # labels run_dir and every report/metrics file, so a variant never collides
        self.root = root or Path(__file__).resolve().parents[3]
        self.run_dir = self.root / "runs" / "context-sft" / self.name
        self.report_dir = self.root / "reports" / "context_sft"
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        # train() reads train/validation from this subdir of data/sft/.
        self.train_data_subdir = train_data_subdir
        # evaluate()/evaluate_decoding()/score_saved() read test from this subdir. Default "context" (v1, the
        # frozen benchmark: same questions/references for every model). A model trained on bilingual Arabic
        # context (train_data_subdir="context_v2") must also be EVALUATED against Arabic test context for
        # arabic_only rows, or it sees English context at test time and leaks English into Arabic answers
        # (measured: language_match 0.95 -> 0.32). "context_v2/test.jsonl" has the same frozen questions/
        # references with only arabic_only's context rebuilt in Arabic; everything else is untouched v1.
        self.test_data_subdir = test_data_subdir

    def _tokenizer(self, source: str, revision: str | None = None):
        return AutoTokenizer.from_pretrained(source, revision=revision, trust_remote_code=True)

    def train(self) -> None:
        tokenizer = self._tokenizer(self.base.repo, self.base.revision)
        model = AutoModelForCausalLM.from_pretrained(self.base.repo, revision=self.base.revision,
                                                     trust_remote_code=True, dtype=torch.float32)
        model.config.use_cache = False
        data = ContextSFTData(self.root / "data" / "sft" / self.train_data_subdir, tokenizer)
        train, validation = data.split("train"), data.split("validation")
        steps_per_epoch = math.ceil(len(train) / (self.MICRO_BATCH * self.ACCUMULATION))
        args = TrainingArguments(
            output_dir=str(self.run_dir / "checkpoints"),
            num_train_epochs=self.EPOCHS,
            per_device_train_batch_size=self.MICRO_BATCH,
            per_device_eval_batch_size=self.EVAL_BATCH,
            gradient_accumulation_steps=self.ACCUMULATION,
            learning_rate=self.LR,
            lr_scheduler_type="cosine",
            warmup_steps=round(self.WARMUP_SHARE * steps_per_epoch * self.EPOCHS),
            weight_decay=self.WEIGHT_DECAY,
            max_grad_norm=1.0,
            bf16=self.device in ("cuda", "mps"),
            eval_strategy="steps",
            eval_steps=steps_per_epoch // 2,
            save_strategy="steps",
            save_steps=steps_per_epoch // 2,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            logging_steps=10,
            report_to="none",
            seed=self.SEED,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
            torch_empty_cache_steps=1,  # MPS keeps freed memory cached until the Mac swaps otherwise
        )
        trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=validation,
                          data_collator=data.collate)
        # POPEYE's forward takes **kwargs but returns a plain mean loss; without this, Trainer skips dividing
        # by gradient accumulation and the loss and gradients come out ACCUMULATION times too large
        trainer.model_accepts_loss_kwargs = False
        checkpoints = self.run_dir / "checkpoints"
        trainer.train(resume_from_checkpoint=checkpoints.exists() and any(checkpoints.glob("checkpoint-*")))
        trainer.save_model(str(self.run_dir / "final"))
        tokenizer.save_pretrained(str(self.run_dir / "final"))
        summary = {"base": self.base.__dict__, "best_checkpoint": trainer.state.best_model_checkpoint,
                   "best_validation_loss": trainer.state.best_metric, "log": trainer.state.log_history}
        (self.run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))

    def evaluate(self) -> dict:
        final = str(self.run_dir / "final")
        tokenizer = self._tokenizer(final)
        model = AutoModelForCausalLM.from_pretrained(final, trust_remote_code=True, dtype=torch.float32).to(self.device)
        model.eval()
        data = ContextSFTData(self.root / "data" / "sft" / self.test_data_subdir, tokenizer)
        losses = {"test_loss_with_context": self._loss(model, data, data.split("test")),
                  "test_loss_context_removed": self._loss(model, data, data.split("test", drop_context=True))}
        rows = self._subset(data)
        predictions = [self._generate(model, tokenizer, r) for r in rows]
        scored = AnswerMetrics().score(rows, predictions)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        with open(self.report_dir / f"{self.name}_predictions.jsonl", "w") as f:
            for r, p, s in zip(rows, predictions, scored):
                f.write(json.dumps({"id": r["id"], "task": r["task"], "style": r["style"], "has_context": bool(r["context"]),
                                    "question": r["messages"][0]["content"], "prediction": p,
                                    "reference": r["messages"][1]["content"], **s}, ensure_ascii=False) + "\n")
        frame = pd.DataFrame(scored).assign(has_context=[bool(r["context"]) for r in rows])
        result = {"model": self.name, "base": self.base.__dict__, **losses,
                  "perplexity_with_context": math.exp(losses["test_loss_with_context"]),
                  "overall": frame[AnswerMetrics.COLUMNS].mean().round(4).to_dict(),
                  "with_context": frame[frame.has_context][AnswerMetrics.COLUMNS].mean().round(4).to_dict(),
                  "without_context": frame[~frame.has_context][AnswerMetrics.COLUMNS].mean().round(4).to_dict(),
                  "questions": len(rows), "questions_with_context": int(frame.has_context.sum())}
        (self.report_dir / f"{self.name}_metrics.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return result

    def evaluate_decoding(self, config: str) -> dict:
        """Generates the subset with one named decoding config (DECODING) and scores it, grounding included."""
        self.PENALTY_SCOPE, self.CAD_ALPHA = self.DECODING[config]
        final = str(self.run_dir / "final")
        tokenizer = self._tokenizer(final)
        model = AutoModelForCausalLM.from_pretrained(final, trust_remote_code=True, dtype=torch.float32).to(self.device)
        model.eval()
        rows = self._subset(ContextSFTData(self.root / "data" / "sft" / self.test_data_subdir, tokenizer))
        predictions = [self._generate(model, tokenizer, r) for r in rows]
        return self._decoding_report(config, rows, predictions)

    def score_saved(self, label: str, source: str = "") -> dict:
        """Scores answers already on disk under a new label: ``source`` is a predictions file in reports/context_sft
        without .jsonl (e.g. release_nocontext_predictions); empty scores the reference answers (the upper bound)."""
        rows = self._subset(ContextSFTData(self.root / "data" / "sft" / self.test_data_subdir, None))
        if source:
            saved = {p["id"]: p["prediction"] for p in map(json.loads, (self.report_dir / f"{source}.jsonl").read_text().splitlines())}
            predictions = [saved[r["id"]] for r in rows]
        else:
            predictions = [r["messages"][1]["content"] for r in rows]
        return self._decoding_report(label, rows, predictions)

    def _decoding_report(self, label: str, rows: list[dict], predictions: list[str]) -> dict:
        """Writes <name>_<label>_predictions.jsonl and _metrics.json: answer and grounding metrics, overall and per style."""
        scored = [{**a, **g} for a, g in zip(AnswerMetrics().score(rows, predictions), GroundingMetrics(self.root).score(rows, predictions))]
        self.report_dir.mkdir(parents=True, exist_ok=True)
        with open(self.report_dir / f"{self.name}_{label}_predictions.jsonl", "w") as f:
            for r, p, s in zip(rows, predictions, scored):
                f.write(json.dumps({"id": r["id"], "task": r["task"], "style": r["style"], "has_context": bool(r["context"]),
                                    "question": r["messages"][0]["content"], "context": r["context"], "prediction": p,
                                    "reference": r["messages"][1]["content"], **s}, ensure_ascii=False) + "\n")
        columns = AnswerMetrics.COLUMNS + GroundingMetrics.COLUMNS
        frame = pd.DataFrame(scored).assign(style=[r["style"] for r in rows])
        result = {"model": self.name, "config": label, "penalty_scope": self.PENALTY_SCOPE, "cad_alpha": self.CAD_ALPHA,
                  "overall": frame[columns].mean().round(4).to_dict(),
                  "by_style": {s: g[columns].mean().round(4).to_dict() for s, g in frame.groupby("style")},
                  "questions": len(rows), "questions_by_style": frame["style"].value_counts().to_dict()}
        (self.report_dir / f"{self.name}_{label}_metrics.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return result

    @torch.no_grad()
    def _loss(self, model, data: ContextSFTData, examples: list[dict]) -> float:
        total, count = 0.0, 0
        for start in range(0, len(examples), self.EVAL_BATCH):
            batch = {k: v.to(self.device) for k, v in data.collate(examples[start:start + self.EVAL_BATCH]).items()}
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
            labels = batch["labels"][:, 1:]
            total += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1),
                                                       ignore_index=-100, reduction="sum").item()
            count += (labels != -100).sum().item()
        return total / count

    def _subset(self, data: ContextSFTData) -> list[dict]:
        """The comparison's 100 test questions, by their index in the published test split."""
        published = [json.loads(line)["id"] for line in (self.root / "data" / "sft" / "test.jsonl").read_text().splitlines()]
        by_id = {r["id"]: r for r in data.rows("test")}
        indices = pd.read_csv(self.root / "reports" / "evaluation_subset.csv")["source_test_index"]
        return [by_id[published[i]] for i in indices if published[i] in by_id]

    @torch.no_grad()
    def _generate(self, model, tokenizer, row: dict) -> str:
        """Greedy decoding with HF's repetition penalty, over the model's own tuple KV cache.

        ``model.generate`` in transformers 5.x passes a Cache object that POPEYE's remote code does not accept.
        With CAD_ALPHA > 0 and a non-empty context, a second pass runs the same prompt without the context block,
        with its own cache and the same generated tokens, and its logits are subtracted.
        """
        question = row["messages"][0]["content"]
        prompt = ContextPrompt.build(question, row["context"])
        ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device=self.device)
        seen = ids.clone() if self.PENALTY_SCOPE == "all" else ids[:, :0]
        step_input, cache, new = ids, None, []
        cad = self.CAD_ALPHA > 0 and bool(row["context"])
        if cad:
            plain_input = torch.tensor([tokenizer.encode(ContextPrompt.build(question, ""), add_special_tokens=False)],
                                       device=self.device)
            plain_cache = None
        for _ in range(min(self.MAX_NEW_TOKENS, ContextSFTData.MAX_TOKENS - ids.shape[1])):
            out = model(input_ids=step_input, past_key_values=cache, use_cache=True)
            logits, cache = out.logits[0, -1].float(), out.past_key_values
            if cad:
                plain = model(input_ids=plain_input, past_key_values=plain_cache, use_cache=True)
                plain_cache = plain.past_key_values
                logits = (1 + self.CAD_ALPHA) * logits - self.CAD_ALPHA * plain.logits[0, -1].float()
            previous = logits[seen[0]]
            logits[seen[0]] = torch.where(previous > 0, previous / self.REPETITION_PENALTY, previous * self.REPETITION_PENALTY)
            token = int(logits.argmax())
            if token == tokenizer.eos_token_id:
                break
            new.append(token)
            step_input = plain_input = torch.tensor([[token]], device=self.device)
            seen = torch.cat([seen, step_input], dim=1)
        return tokenizer.decode(new, skip_special_tokens=True).strip()

    @classmethod
    def compare(cls, root: Path | None = None) -> pd.DataFrame:
        """One table of both models' metrics next to the old POPEYE (LoRA, no context) from reports/."""
        root = root or Path(__file__).resolve().parents[3]
        report_dir = root / "reports" / "context_sft"
        rows = []
        old = pd.read_csv(root / "reports" / "performance_overall.csv").set_index("model")
        for model in ("popeye", "qwen"):
            rows.append({"model": f"{model} (comparison notebook, no context)",
                         **{c: old.loc[model, c] for c in AnswerMetrics.COLUMNS}})
        for name in cls.BASES:
            path = report_dir / f"{name}_metrics.json"
            if path.exists():
                m = json.loads(path.read_text())
                rows.append({"model": f"{name} full FT + context", **m["overall"],
                             "test_loss_with_context": m["test_loss_with_context"],
                             "test_loss_context_removed": m["test_loss_context_removed"]})
        table = pd.DataFrame(rows)
        (report_dir / "comparison.md").write_text(table.to_markdown(index=False, floatfmt=".4f"))
        print(table.to_string(index=False))
        return table


class AnswerMetrics:
    """chrF, muscle keyword F1 and language match, defined as in model_comparison_experiments.ipynb."""

    COLUMNS = ["chrF", "keyword_f1", "language_match"]
    MUSCLE_TASKS = {"target_muscle", "muscles_worked"}
    MUSCLE_LEXICON = {
        "chest": (["chest", "pecs"], ["صدر"]),
        "back": (["back", "lats", "middle back", "lower back", "rhomboids"], ["ظهر"]),
        "shoulders": (["shoulder", "shoulders", "delt", "delts"], ["كتف", "كتاف"]),
        "biceps": (["bicep", "biceps"], ["بايسبس", "باي سبس"]),
        "triceps": (["tricep", "triceps"], ["ترايسبس", "تراي سبس"]),
        "forearms": (["forearm", "forearms", "grip"], ["ساعد"]),
        "abdominals": (["abs", "abdominal", "abdominals", "core"], ["بطن"]),
        "glutes": (["glute", "glutes", "butt"], ["جلوت", "مؤخرة"]),
        "legs": (["quad", "quads", "quadriceps", "hamstring", "hamstrings", "leg", "legs", "thigh"], ["رجل", "رجلين", "فخد", "فخذ"]),
        "calves": (["calf", "calves"], ["سمانة", "سمانه"]),
        "neck": (["neck"], ["رقبة"]),
    }
    ARABIC = re.compile(r"[؀-ۿ]")
    LATIN = re.compile(r"[A-Za-z]")

    def __init__(self) -> None:
        self.chrf = CHRF()

    def score(self, rows: list[dict], predictions: list[str]) -> list[dict]:
        return [{"chrF": self.chrf.sentence_score(p, [r["messages"][1]["content"]]).score / 100,
                 "keyword_f1": self.keyword_f1(p, r["messages"][1]["content"]) if r["task"] in self.MUSCLE_TASKS else float("nan"),
                 "language_match": float(self.language_match(p, r["style"]))}
                for r, p in zip(rows, predictions)]

    def groups(self, text: str) -> set[str]:
        lowered = text.lower()
        return {g for g, (en, ar) in self.MUSCLE_LEXICON.items()
                if any(t in lowered for t in en) or any(t in text for t in ar)}

    def keyword_f1(self, prediction: str, reference: str) -> float:
        predicted, expected = self.groups(prediction), self.groups(reference)
        if not expected:
            return float("nan")
        overlap = len(predicted & expected)
        if not overlap:
            return 0.0
        precision, recall = overlap / len(predicted), overlap / len(expected)
        return 2 * precision * recall / (precision + recall)

    def language_match(self, text: str, style: str) -> bool:
        arabic, latin = len(self.ARABIC.findall(text)), len(self.LATIN.findall(text))
        if style == "english":
            return arabic == 0 and latin > 0
        if style == "arabic_only":
            return latin == 0 and arabic > 0
        return arabic > latin and latin > 0


class GroundingMetrics:
    """How much an answer uses its retrieved context: its muscles, its exercise names, and catalog exercises it adds.

    Kept apart from AnswerMetrics so chrF / keyword F1 / language match stay comparable with the comparison notebook.
    The lexicon here adds the Egyptian spellings the dataset uses (ضهر, تراي, مقعدة, كوادز, ...); Arabic terms match at
    the start of a word, after an optional و/ف/ب/ل and ال, so ساعد does not match بيساعد.
    """

    COLUMNS = ["muscle_grounding", "name_grounding", "out_of_context_names"]
    NAME_STYLES = {"english", "code_switched"}
    # catalog muscle -> lexicon group
    CATALOG_GROUPS = {
        "quadriceps": "legs", "hamstrings": "legs", "adductors": "legs",
        "lats": "back", "middle back": "back", "lower back": "back", "traps": "back",
        "abductors": "glutes", "abdominals": "abdominals",
        **{m: m for m in ("chest", "shoulders", "biceps", "triceps", "forearms", "calves", "neck", "glutes")},
    }
    LEXICON = {
        "chest": (["chest", "pecs", "pec"], ["صدر"]),
        "back": (["back", "lats", "lat", "rhomboids", "traps", "trap", "trapezius"],
                 ["ظهر", "ضهر", "لاتس", "ترابيس", "ترابس"]),
        "shoulders": (["shoulder", "shoulders", "delt", "delts", "deltoids"], ["كتف", "كتاف", "اكتاف", "أكتاف", "دالية", "داليه", "دلتس"]),
        "biceps": (["bicep", "biceps"], ["بايسبس", "باي سبس", "باي"]),
        "triceps": (["tricep", "triceps"], ["ترايسبس", "تراي سبس", "تراي"]),
        "forearms": (["forearm", "forearms", "grip", "wrist", "wrists"], ["ساعد", "سواعد", "رسغ"]),
        "abdominals": (["abs", "abdominal", "abdominals", "core", "obliques"], ["بطن", "معدة"]),
        "glutes": (["glute", "glutes", "butt", "abductor", "abductors", "outer thigh", "outer thighs"],
                   ["جلوت", "مؤخرة", "مقعدة", "مقعده"]),
        "legs": (["quad", "quads", "quadriceps", "hamstring", "hamstrings", "leg", "legs", "thigh", "thighs",
                  "adductor", "adductors", "inner thigh", "inner thighs"],
                 ["رجل", "فخد", "فخذ", "كوادز", "كواد", "هامسترينج", "هامسترنج", "خلفية", "خلفيه"]),
        "calves": (["calf", "calves"], ["سمانة", "سمانه", "سمانات"]),
        "neck": (["neck"], ["رقبة", "رقبه"]),
    }
    ENTRY = re.compile(r"^- (?P<name>[^\n]+?): (?P<muscles>[a-z ,]+?)(?: \+ [a-z ,]+)? \([^\n]*\)$", re.MULTILINE)
    QUALIFIER = re.compile(r" - .*$")

    def __init__(self, root: Path) -> None:
        from ..data.sft_dataset_builder import ExerciseCatalog
        catalog = ExerciseCatalog(root / "data" / "raw" / "sft" / "exercises.json")
        names = {self.QUALIFIER.sub("", e["name"]).lower() for e in catalog.exercises}
        # longest first, so a name inside a longer one is not counted twice; 2+ words to avoid hits like "plank"
        self.catalog_names = sorted((n for n in names if len(n.split()) >= 2), key=len, reverse=True)
        self.patterns = {g: re.compile("|".join([rf"\b{re.escape(t)}\b" for t in en] +
                                                 [rf"(?<![؀-ۿ])(?:[وفبل]|وال|بال|فال|لل|ال)?{re.escape(t)}" for t in ar]))
                         for g, (en, ar) in self.LEXICON.items()}

    def score(self, rows: list[dict], predictions: list[str]) -> list[dict]:
        return [self.score_one(r["context"], r["style"], p) for r, p in zip(rows, predictions)]

    def entries(self, context: str) -> list[tuple[str, set[str]]]:
        """(name, primary-muscle groups) of each catalog entry in a context; general_qa text has none."""
        found = []
        for m in self.ENTRY.finditer(context):
            muscles = [x.strip() for x in m["muscles"].split(",")]
            if all(x in self.CATALOG_GROUPS for x in muscles):
                found.append((m["name"], {self.CATALOG_GROUPS[x] for x in muscles}))
        return found

    def groups(self, text: str) -> set[str]:
        lowered = text.lower()
        return {g for g, pattern in self.patterns.items() if pattern.search(lowered)}

    def score_one(self, context: str, style: str, answer: str) -> dict:
        entries = self.entries(context)
        nan = float("nan")
        muscle = float(bool(self.groups(answer) & set().union(*(g for _, g in entries)))) if entries else nan
        if style not in self.NAME_STYLES:
            return {"muscle_grounding": muscle, "name_grounding": nan, "out_of_context_names": nan}
        lowered = answer.lower()
        context_names = {n.lower() for n, _ in entries} | {self.QUALIFIER.sub("", n).lower() for n, _ in entries}
        named = [n for n in context_names if self._find(n, lowered)]
        # context names are blanked out first, so "barbell bench press" inside "close-grip barbell bench press" is not new
        rest = lowered
        for n in sorted(named, key=len, reverse=True):
            rest = re.sub(rf"(?<![a-z]){re.escape(n)}(?![a-z])", " ", rest)
        # a catalog name inside a context name ("lateral raise" in "side lateral raise") is a short form, not new
        extra = 0
        for n in self.catalog_names:
            if not any(n in c for c in context_names) and self._find(n, rest):
                extra += 1
                rest = re.sub(rf"(?<![a-z]){re.escape(n)}(?![a-z])", " ", rest)
        return {"muscle_grounding": muscle, "name_grounding": float(bool(named)) if entries else nan,
                "out_of_context_names": float(extra)}

    @staticmethod
    def _find(name: str, text: str) -> bool:
        return re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", text) is not None


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "compare":
        ContextSFT.compare()
    else:
        getattr(ContextSFT(sys.argv[2]), command)(*sys.argv[3:])
