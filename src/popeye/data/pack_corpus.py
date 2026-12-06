from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections.abc import Iterable
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from datasets import load_dataset
from pyarrow.dataset import ParquetFragmentScanOptions

from ..tokenization.bilingual_tokenizer import BilingualTokenizer


DATASET_ID = "PatrickBLB/2B_Arabic_english"
DATASET_REVISION = "d5b7ac761714001d57df217b8a2266a969e1285a"


# Row counts from the Parquet footers at DATASET_REVISION.
SOURCE_DOCUMENT_COUNTS = {
    "arz_egyptian": 823_237,
    "arb_standard": 654_477,
    "en_fineweb": 1_291_461,
}
CONFIGS = tuple(SOURCE_DOCUMENT_COUNTS)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "pretraining"
)

DTYPE = np.dtype("<u2")  # Little-endian uint16


def create_streams(
    seed: int,
    shuffle_buffer: int,
    max_docs_per_config: int | None,
    hf_token: str | None,
    snapshot_dir: Path | None = None,
):
    iterators = {}
    remaining = {}
    available_counts = {}
    requested_counts = {}

    for index, config in enumerate(CONFIGS):

        print(f"\nLoading configuration: {config}")

        count = SOURCE_DOCUMENT_COUNTS[config]
        available_counts[config] = count
        requested = min(count, max_docs_per_config) if max_docs_per_config is not None else count
        requested_counts[config] = requested

        if snapshot_dir is None:
            source = {"path": DATASET_ID, "name": config, "revision": DATASET_REVISION}
        else:
            files = sorted((snapshot_dir / "data" / config).glob("shard_*.parquet"))
            if not files:
                raise FileNotFoundError(f"No Parquet shards for {config} in {snapshot_dir}")
            source = {"path": "parquet", "data_files": {"train": [str(file) for file in files]}}

        dataset = load_dataset(
            **source,
            split="train",
            streaming=True,
            token=hf_token,
            columns=["text"],
            batch_size=1024,
            fragment_scan_options=ParquetFragmentScanOptions(
                pre_buffer=False, use_buffered_stream=True, buffer_size=1 << 20
            ),
        )

        shuffle_options = {"seed": seed + index, "buffer_size": shuffle_buffer}
        if "max_buffer_input_shards" in signature(dataset.shuffle).parameters:
            # Interleaving is already handled across the three source streams.
            shuffle_options["max_buffer_input_shards"] = 1
        dataset = dataset.shuffle(**shuffle_options)

        if max_docs_per_config is not None:
            dataset = dataset.take(requested)

        iterators[config] = iter(dataset)
        remaining[config] = requested

        print(f"  Available: {count:,}")
        print(f"  Requested: {requested:,}")

    return iterators, remaining, available_counts, requested_counts


def mixed_documents(iterators, remaining, seed):

    rng = random.Random(seed)

    while iterators:

        configs = list(iterators)

        weights = [
            max(remaining[config], 0)
            for config in configs
        ]

        if not any(weights):
            weights = [1] * len(configs)

        config = rng.choices(
            configs,
            weights=weights,
            k=1,
        )[0]

        try:
            row = next(iterators[config])

        except StopIteration:
            if remaining[config]:
                raise ValueError(f"{config} ended {remaining[config]:,} documents early.")
            del iterators[config]
            del remaining[config]
            continue

        if not remaining[config]:
            raise ValueError(f"{config} contains more documents than expected.")
        remaining[config] -= 1

        yield config, row


def validate_binary(path: Path, stats: dict, tokenizer: BilingualTokenizer) -> None:
    """Check the staged binary before publishing the run."""
    if path.stat().st_size != stats["tokens"] * DTYPE.itemsize:
        raise ValueError(f"{path.name} byte size disagrees with the token count.")
    if not stats["documents"]:
        raise ValueError(f"{path.name} has no documents. Use a larger corpus sample.")

    tokens = np.memmap(path, dtype=DTYPE, mode="r")
    eos_count = 0
    chunk_size = 1 << 20
    for start in range(0, len(tokens), chunk_size):
        chunk = tokens[start : start + chunk_size]
        if chunk.max() >= tokenizer.vocab_size or (chunk == tokenizer.pad_id).any():
            raise ValueError(f"{path.name} contains out-of-vocabulary IDs or PAD.")
        eos_count += int(np.count_nonzero(chunk == tokenizer.eos_id))
    if eos_count != stats["documents"] or tokens[-1] != tokenizer.eos_id:
        raise ValueError(f"{path.name} must contain one EOS per document and end with EOS.")


def pack_documents(
    documents: Iterable[tuple[str, dict]],
    tokenizer: BilingualTokenizer,
    out_dir: Path,
    *,
    eval_percent: int,
    batch_size: int,
    metadata: dict,
) -> dict:
    """Pack one copy of each distinct encoded document across all sources."""
    stats = {
        split: {
            "documents": 0,
            "content_tokens": 0,
            "tokens": 0,
            "by_config": {
                config: {"documents": 0, "content_tokens": 0, "tokens": 0}
                for config in CONFIGS
            },
        }
        for split in ("train", "eval")
    }
    skipped = {
        reason: dict.fromkeys(CONFIGS, 0)
        for reason in ("empty", "reserved_ids", "duplicate")
    }
    seen: set[bytes] = set()
    eos_bytes = np.asarray([tokenizer.eos_id], dtype=DTYPE).tobytes()
    vocab_size = tokenizer.vocab_size
    pending: list[tuple[str, str]] = []
    if not 1 <= vocab_size <= 65_536:
        raise ValueError("Vocabulary does not fit in uint16.")

    def flush(handles) -> None:
        if not pending:
            return
        texts = [text for _, text in pending]
        for (config, _), ids in zip(pending, tokenizer.encode_batch(texts), strict=True):
            if not ids:
                skipped["empty"][config] += 1
                continue
            if min(ids) < 0 or max(ids) >= vocab_size:
                raise ValueError("Tokenizer emitted an ID outside its vocabulary.")
            if tokenizer.eos_id in ids or tokenizer.pad_id in ids:
                skipped["reserved_ids"][config] += 1
                continue

            encoded = np.asarray(ids, dtype=DTYPE).tobytes()
            fingerprint = hashlib.blake2b(encoded, digest_size=16).digest()
            if fingerprint in seen:
                skipped["duplicate"][config] += 1
                continue
            seen.add(fingerprint)
            bucket = int.from_bytes(fingerprint, "big") % 100
            split = "eval" if bucket < eval_percent else "train"
            handles[split].write(encoded)
            handles[split].write(eos_bytes)
            for counts in (stats[split], stats[split]["by_config"][config]):
                counts["documents"] += 1
                counts["content_tokens"] += len(ids)
                counts["tokens"] += len(ids) + 1
        pending.clear()

    if out_dir.exists():
        raise FileExistsError(f"Output already exists: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent, prefix=f".{out_dir.name}-") as temporary:
        staging = Path(temporary) / "corpus"
        staging.mkdir()
        binaries = {split: staging / f"{split}.bin" for split in stats}
        with binaries["train"].open("wb") as train, binaries["eval"].open("wb") as evaluation:
            handles = {"train": train, "eval": evaluation}
            for index, (config, row) in enumerate(documents, start=1):
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    skipped["empty"][config] += 1
                else:
                    pending.append((config, text))
                    if len(pending) == batch_size:
                        flush(handles)
                if index % 10_000 == 0:
                    print(f"Read {index:,} documents", flush=True)
            flush(handles)

        for split, binary in binaries.items():
            validate_binary(binary, stats[split], tokenizer)
        metadata = {
            **metadata,
            "split": {
                "method": "blake2b_128_encoded_content_hash",
                "evaluation_percent": eval_percent,
                "tokenizer_training_independence": "unverified",
            },
            "deduplication": "first_encoded_copy_across_all_configurations",
            "skipped_empty_documents": skipped["empty"],
            "skipped_reserved_id_documents": skipped["reserved_ids"],
            "skipped_duplicate_documents": skipped["duplicate"],
            **stats,
        }
        (staging / "meta.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        staging.rename(out_dir)
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Pack POPEYE bilingual corpus into uint16 binaries."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--eval-percent", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--shuffle-buffer", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--snapshot-dir", type=Path, help="Read Parquet shards from the pinned Hub snapshot on disk."
    )
    parser.add_argument(
        "--max-docs-per-config", type=int, help="Limit documents per configuration for testing."
    )
    args = parser.parse_args()

    if not 1 <= args.eval_percent <= 99:
        parser.error("eval-percent must be between 1 and 99")
    for name in ("shuffle_buffer", "batch_size", "max_docs_per_config"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.out_dir.exists():
        parser.error(f"Output already exists: {args.out_dir}")
    if args.snapshot_dir is not None and args.snapshot_dir.name != DATASET_REVISION:
        parser.error(f"--snapshot-dir must point to the Hub snapshot directory for {DATASET_REVISION}")

    tokenizer = BilingualTokenizer()
    print(f"Packing {DATASET_ID} at {DATASET_REVISION}", flush=True)
    iterators, remaining, available, requested = create_streams(
        seed=args.seed,
        shuffle_buffer=args.shuffle_buffer,
        max_docs_per_config=args.max_docs_per_config,
        hf_token=os.getenv("HF_TOKEN"),
        snapshot_dir=args.snapshot_dir,
    )
    metadata = pack_documents(
        mixed_documents(iterators, remaining, args.seed),
        tokenizer,
        args.out_dir,
        eval_percent=args.eval_percent,
        batch_size=args.batch_size,
        metadata={
            "dataset": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "configurations": list(CONFIGS),
            "excluded_configuration": "default",
            "available_documents": available,
            "requested_documents": requested,
            "tokenizer": {
                "type": "POPEYE BilingualTokenizer",
                "path": str(tokenizer.path.relative_to(PROJECT_ROOT)),
                "sha256": hashlib.sha256(tokenizer.path.read_bytes()).hexdigest(),
                "vocab_size": tokenizer.vocab_size,
                "eos_token": tokenizer.EOS,
                "eos_id": tokenizer.eos_id,
                "pad_token": tokenizer.PAD,
                "pad_id": tokenizer.pad_id,
                "bos": None,
            },
            "shuffle": {
                "seed": args.seed,
                "buffer_size": args.shuffle_buffer,
                "max_buffer_input_shards": 1,
            },
            "dtype": "little-endian uint16",
        },
    )
    for split in ("train", "eval"):
        counts = metadata[split]
        print(f"{split}: {counts['documents']:,} documents, {counts['tokens']:,} tokens")
        for config, source in counts["by_config"].items():
            print(f"  {config}: {source['content_tokens']:,} content tokens")
    print(f"Metadata: {args.out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
