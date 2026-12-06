import pickle
import struct

import pytest
import torch

from popeye.data.packed_dataset import PackedDataset


def test_reads_little_endian_windows_with_one_token_of_lookahead(tmp_path):
    path = tmp_path / "train.bin"
    path.write_bytes(struct.pack("<8H", 258, 7, 0, 512, 9, 10, 11, 12))

    dataset = PackedDataset(path, sequence_length=3)

    assert len(dataset) == 2
    first_x, first_y = dataset[0]
    last_x, last_y = dataset[1]
    assert first_x.dtype == first_y.dtype == torch.long
    assert first_x.tolist() == [258, 7, 0]
    assert first_y.tolist() == [7, 0, 512]
    assert last_x.tolist() == [512, 9, 10]
    assert last_y.tolist() == [9, 10, 11]
    for index in (-1, len(dataset)):
        with pytest.raises(IndexError):
            dataset[index]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"\x02", "multiple of 2"),
        (b"", "at least 4 tokens"),
        (b"\x02\x00" * 3, "at least 4 tokens"),
    ],
)
def test_rejects_invalid_or_short_binary(tmp_path, contents, message):
    path = tmp_path / "train.bin"
    path.write_bytes(contents)

    with pytest.raises(ValueError, match=message):
        PackedDataset(path, sequence_length=3)


def test_rejects_nonpositive_sequence_length(tmp_path):
    path = tmp_path / "train.bin"
    path.write_bytes(b"\x02\x00")

    with pytest.raises(ValueError, match="sequence_length must be positive"):
        PackedDataset(path, sequence_length=0)


def test_worker_serialization_keeps_token_data_on_disk(tmp_path):
    path = tmp_path / "train.bin"
    path.write_bytes(struct.pack("<4H", 7, 0, 8, 9) * 4096)
    dataset = PackedDataset(path, sequence_length=3)
    dataset[0]

    serialized = pickle.dumps(dataset)

    assert len(serialized) < path.stat().st_size
    _, targets = pickle.loads(serialized)[0]
    assert targets.tolist() == [0, 8, 9]
