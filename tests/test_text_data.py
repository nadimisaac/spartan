"""CPU spec for data/text.py helpers that need no network."""

import torch

from spartan.data.text import calibration_batches, tokenize_to_chunks


class _FakeTok:
    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        ids = torch.tensor([[ord(c) % 256 for c in text]])
        return {"input_ids": ids}


def test_tokenize_to_chunks_drops_ragged_tail():
    chunks = tokenize_to_chunks("a" * 100, _FakeTok(), seq_len=32)
    assert chunks.shape == (3, 32)


def test_calibration_batches_are_seeded_and_cover_nsamples():
    chunks = torch.arange(20).view(10, 2)
    a = list(calibration_batches(chunks, nsamples=6, batch_size=4, seed=0))
    b = list(calibration_batches(chunks, nsamples=6, batch_size=4, seed=0))
    assert [t.shape[0] for t in a] == [4, 2]
    assert all(torch.equal(x, y) for x, y in zip(a, b))
