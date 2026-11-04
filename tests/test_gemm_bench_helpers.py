"""CPU-side checks for the bench harness helpers (the sweep itself needs a GPU)."""

import torch

from spartan.bench.gemm_bench import BenchCase, compress_blocks


def _compress_loop(dense_t, layout_t, block):
    return torch.stack([
        dense_t[i * block:(i + 1) * block, j * block:(j + 1) * block]
        for i in range(layout_t.shape[0])
        for j in range(layout_t.shape[1])
        if layout_t[i, j]
    ])


def test_compress_blocks_matches_reference_loop():
    g = torch.Generator().manual_seed(0)
    dense = torch.randn((128, 96), generator=g)
    layout = (torch.rand((4, 3), generator=g) < 0.6).long()
    layout[0, 0] = 1
    out = compress_blocks(dense, layout, 32)
    assert out.shape == (int(layout.sum()), 32, 32)
    torch.testing.assert_close(out, _compress_loop(dense, layout, 32))


def test_bench_case_inputs_are_seeded_and_shaped():
    case = BenchCase("t", M=4, K=64, N=32, sparsity=0.5, block_size=16, dtype="bf16", seed=3)
    x, w = case.make_inputs(device="cpu")
    x2, w2 = case.make_inputs(device="cpu")
    assert x.shape == (4, 64) and w.shape == (32, 64) and x.dtype == torch.bfloat16
    assert torch.equal(x, x2) and torch.equal(w, w2)
