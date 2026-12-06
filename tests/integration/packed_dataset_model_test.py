import struct

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from popeye.data.packed_dataset import PackedDataset
from popeye.modeling.model import PopeyeForCausalLM
from popeye.modeling.model_config import ModelConfig


def test_packed_batch_predicts_next_tokens_including_eos(tmp_path):
    config = ModelConfig(
        vocab_size=16,
        embedding_dim=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        multiple_of=16,
        eos_id=0,
        pad_id=1,
    )
    length = config.context_size
    path = tmp_path / "train.bin"
    path.write_bytes(
        struct.pack("<H", 7) * length + struct.pack("<H", 0) + struct.pack("<H", 9) * length
    )
    dataset = PackedDataset(path, sequence_length=length)
    x, y = next(iter(DataLoader(dataset, batch_size=2)))

    assert x.shape == y.shape == (2, 1024)
    assert x[0, -1].item() == 7
    assert y[0, -1].item() == x[1, 0].item() == config.eos_id
    assert y[1, 0].item() == 9
    assert (y == config.eos_id).sum().item() == 1
    assert not (y == config.pad_id).any()

    model = PopeyeForCausalLM(config).eval()
    with torch.no_grad():
        logits = model(x).logits
        token_losses = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")

    assert token_losses.shape == y.shape
    assert torch.isfinite(token_losses).all()
    eos_loss = token_losses[0, -1]
    assert eos_loss.item() > 0
    torch.testing.assert_close(eos_loss, -logits[0, -1].log_softmax(dim=0)[config.eos_id])
