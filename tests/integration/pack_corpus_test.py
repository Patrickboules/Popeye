import json
from collections import Counter

import numpy as np
import pyarrow as pa
import pytest
from datasets import config as datasets_config
from pyarrow import parquet

from popeye.data.pack_corpus import CONFIGS, create_streams, mixed_documents, pack_documents
from popeye.tokenization.bilingual_tokenizer import BilingualTokenizer


def test_packs_distinct_documents_across_sources(tmp_path):
    tokenizer = BilingualTokenizer()
    arabic = "مصر دولة عربية."
    english = [f"Keep good form for set {index}." for index in range(40)]
    documents = [
        ("arz_egyptian", {"text": arabic}),
        ("arb_standard", {"text": "مصر                        دولة عربية."}),
        ("arb_standard", {"text": arabic}),
        ("arz_egyptian", {"text": "\u200b"}),
        ("arb_standard", {"text": "  "}),
        ("en_fineweb", {"text": "Reserved [PAD] token."}),
        ("en_fineweb", {"text": "Reserved [EOS] token."}),
        *(("en_fineweb", {"text": text}) for text in english),
    ]
    out_dir = tmp_path / "pretraining"
    pack_documents(documents, tokenizer, out_dir, eval_percent=50, batch_size=3, metadata={})

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["skipped_duplicate_documents"]["arb_standard"] == 2
    assert meta["skipped_empty_documents"]["arz_egyptian"] == 1
    assert meta["skipped_empty_documents"]["arb_standard"] == 1
    assert meta["skipped_reserved_id_documents"]["en_fineweb"] == 2
    splits = {}
    for split in ("train", "eval"):
        binary = out_dir / f"{split}.bin"
        tokens = np.fromfile(binary, dtype="<u2")
        eos_positions = np.flatnonzero(tokens == tokenizer.eos_id)
        assert tokens[-1] == tokenizer.eos_id
        assert tokenizer.pad_id not in tokens
        assert binary.stat().st_size == 2 * meta[split]["tokens"]
        assert len(eos_positions) == meta[split]["documents"]
        assert meta[split]["content_tokens"] == len(tokens) - len(eos_positions)
        assert sum(row["content_tokens"] for row in meta[split]["by_config"].values()) == (
            meta[split]["content_tokens"]
        )
        splits[split] = Counter(
            tuple(document[:-1]) for document in np.split(tokens, eos_positions[:-1] + 1)
        )

    assert not (splits["train"].keys() & splits["eval"].keys())
    assert splits["train"] + splits["eval"] == Counter(
        tuple(tokenizer.encode(text)) for text in [arabic, *english]
    )


def test_incomplete_pack_does_not_publish_output(tmp_path):
    out_dir = tmp_path / "pretraining"
    documents = [("en_fineweb", {"text": "Only one document."})]

    with pytest.raises(ValueError, match="has no documents"):
        pack_documents(
            documents, BilingualTokenizer(), out_dir, eval_percent=2, batch_size=2, metadata={}
        )

    assert not out_dir.exists()


def test_reads_only_text_from_cached_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_config, "HF_DATASETS_CACHE", tmp_path / "cache")
    for config in CONFIGS:
        folder = tmp_path / "data" / config
        folder.mkdir(parents=True)
        parquet.write_table(
            pa.table({"id": ["row-1"], "text": [config]}), folder / "shard_00000.parquet"
        )

    streams, remaining, _, requested = create_streams(
        seed=1234, shuffle_buffer=1, max_docs_per_config=1, hf_token=None, snapshot_dir=tmp_path
    )

    assert requested == dict.fromkeys(CONFIGS, 1)
    assert dict(mixed_documents(streams, remaining, seed=1234)) == {
        config: {"text": config} for config in CONFIGS
    }
