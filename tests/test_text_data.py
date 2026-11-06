"""CPU spec for data/text.py helpers that need no network."""

import sys
import types

import torch

from spartan.data.text import calibration_batches, stream_token_windows, tokenize_to_chunks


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


class _FakeBatchTok:
    """Character tokenizer with the two call shapes stream_token_windows uses."""

    def __len__(self):
        return 256

    def __call__(self, text, add_special_tokens=False):
        if isinstance(text, str):
            return {"input_ids": [ord(c) % 256 for c in text]}
        return {"input_ids": [[ord(c) % 256 for c in t] for t in text]}


def test_stream_token_windows_stops_at_the_budget_and_reuses_its_cache(tmp_path, monkeypatch):
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append(kwargs)
        return ({"text": "ab" * 5} for _ in range(1000))  # 10 chars + 2 separator tokens per doc

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=fake_load_dataset))
    first = stream_token_windows(_FakeBatchTok(), seq_len=8, n_tokens=100, cache_dir=tmp_path,
                                 docs_per_batch=4)
    assert first.shape == (12, 8) and first.dtype == torch.int64  # 100 tokens, ragged tail dropped
    assert first[0].tolist() == [97, 98] * 4
    assert first.flatten()[10:12].tolist() == [10, 10]  # the "\n\n" separator after the first doc
    again = stream_token_windows(_FakeBatchTok(), seq_len=8, n_tokens=100, cache_dir=tmp_path)
    assert torch.equal(first, again) and len(calls) == 1  # second call read the cache
