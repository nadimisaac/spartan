"""CPU spec for training/timing.py and training/checkpoint.py."""

import pytest
import torch
from torch import nn

from spartan.layers.mlp import SwiGLUMLP
from spartan.training.checkpoint import load_checkpoint, save_checkpoint
from spartan.training.timing import MLPTimer


def test_mlp_timer_records_forward_and_backward_time():
    mlp = SwiGLUMLP(32, 48, "dense")
    timer = MLPTimer([mlp], cuda=False)
    x = torch.randn(4, 32)
    for _ in range(3):
        with timer.step():
            mlp(x).sum().backward()
    s = timer.summary(skip=1)
    assert s["steps_measured"] == 2
    assert s["ms_per_step"] > 0 and 0 < s["mlp_ms_per_step"] <= s["ms_per_step"]
    assert 0 < s["mlp_share"] <= 1
    timer.close()


def test_checkpoint_round_trip_and_metadata_mismatch(tmp_path):
    meta = dict(model_name="tiny", impl="io_aware", block_size=16, sparsity=0.5, seed=0,
                shared_gate_up=True, criterion="random")
    a = SwiGLUMLP(32, 48, "io_aware", block_size=16, sparsity=0.5, seed=0, backend="torch")
    a.sparsify()
    opt = torch.optim.AdamW(a.parameters(), lr=1e-3)
    x = torch.randn(4, 32)
    a(x).sum().backward()
    opt.step()
    path = save_checkpoint(tmp_path / "ck.pt", a, meta, optimizer=opt, step=1)

    b = SwiGLUMLP(32, 48, "io_aware", block_size=16, sparsity=0.5, seed=0, backend="torch")
    opt_b = torch.optim.AdamW(b.parameters(), lr=1e-3)  # built pre-sparsify on purpose: the
    rec = load_checkpoint(path, b, expect_meta=meta)     # load sparsifies b from metadata
    assert rec["step"] == 1 and b.gate_proj.sparsified
    torch.testing.assert_close(b(x), a(x), rtol=0, atol=0)
    del opt_b

    with pytest.raises(ValueError, match="metadata mismatch"):
        load_checkpoint(path, SwiGLUMLP(32, 48, "io_aware", block_size=16, sparsity=0.5, seed=0,
                                        backend="torch"), expect_meta={**meta, "sparsity": 0.2})
    with pytest.raises(ValueError):
        load_checkpoint(path, nn.Linear(2, 2), expect_meta={**meta, "impl": "dense"})
