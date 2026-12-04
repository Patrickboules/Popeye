import math

import pytest
import torch
import torch.nn.functional as F

from popeye.modeling.model import PopeyeForCausalLM
from popeye.modeling.model_config import ModelConfig
from popeye.training.eval_by_source import HeldOutDocuments, SourceEvaluator

PAD, EOS, VOCAB, WINDOW = 1, 0, 64, 16


class FakeTokenizer:
    """Maps each character to an id in [2, VOCAB)."""

    eos_id = EOS

    def encode_batch(self, texts):
        return [[2 + ord(c) % (VOCAB - 2) for c in t] for t in texts]


def tiny_model():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=VOCAB, context_size=WINDOW, embedding_dim=32, n_layers=2,
                      n_heads=4, n_kv_heads=2, multiple_of=16, pad_id=PAD, eos_id=EOS)
    return PopeyeForCausalLM(cfg)


def docs(n=40, length=20):
    tok = FakeTokenizer()
    texts = [("abcdefghij" * 5)[i : i + length] + str(i) for i in range(n)]
    return [(t, ids) for t, ids in zip(texts, tok.encode_batch(texts))]


def test_loss_matches_manual_computation():
    model, pairs = tiny_model(), docs()
    result = SourceEvaluator(model, EOS, WINDOW, "cpu", micro_batch=3).evaluate(pairs)
    stream = [t for _, ids in pairs for t in ids + [EOS]]
    n = (len(stream) - 1) // WINDOW
    t = torch.tensor(stream[: n * WINDOW + 1])
    x = torch.stack([t[i * WINDOW : (i + 1) * WINDOW] for i in range(n)])
    y = torch.stack([t[i * WINDOW + 1 : (i + 1) * WINDOW + 1] for i in range(n)])
    with torch.no_grad():
        logits = model(x).logits
    expected = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1)).item()
    assert result["val_loss"] == pytest.approx(expected, rel=1e-5)
    assert result["tokens"] == n * WINDOW
    assert result["val_ppl"] == pytest.approx(math.exp(expected), rel=1e-4)
    assert result["bits_per_char"] > 0


def test_micro_batch_size_does_not_change_result():
    model, pairs = tiny_model(), docs()
    a = SourceEvaluator(model, EOS, WINDOW, "cpu", micro_batch=1).evaluate(pairs)
    b = SourceEvaluator(model, EOS, WINDOW, "cpu", micro_batch=7).evaluate(pairs)
    assert a["val_loss"] == pytest.approx(b["val_loss"], rel=1e-5)


def test_too_little_data_raises():
    with pytest.raises(ValueError):
        SourceEvaluator(tiny_model(), EOS, WINDOW, "cpu").evaluate(docs(n=1, length=3))


def test_held_out_selection_is_deterministic_and_roughly_the_eval_percent():
    selector = HeldOutDocuments(FakeTokenizer(), eval_percent=10, batch_size=7)
    texts = [f"document number {i} with some text" for i in range(2000)]
    first = [t for t, _ in selector.select(texts, token_budget=10**9)]
    again = [t for t, _ in selector.select(texts, token_budget=10**9)]
    assert first == again
    assert 100 < len(first) < 300  # about 10 percent of 2000


def test_selection_stops_at_token_budget():
    selector = HeldOutDocuments(FakeTokenizer(), eval_percent=100, batch_size=4)
    texts = ["x" * 10] * 1000
    picked = list(selector.select(texts, token_budget=100))
    assert 100 <= sum(len(ids) for _, ids in picked) < 200
