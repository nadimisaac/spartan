"""GPU correctness of blocksparse_tma (TMA-descriptor block-sparse forward) against
the masked dense reference, across block sizes, M regimes (decode, ragged, training)
and sparsities including 0 (a dense GEMM through the same path) and a layout with an
empty block-row. The kernel is Hopper-targeted; on older GPUs Triton lowers the
descriptor loads to plain loads, so the test still runs as a correctness check.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

TOL = dict(rtol=2e-2, atol=2e-2)


def _layout(rows, cols, sparsity, seed):
    g = torch.Generator().manual_seed(seed)
    lay = (torch.rand((rows, cols), generator=g) >= sparsity).long()
    lay[0, 0] = 1
    return lay


def _mask(layout, bs, device, dtype):
    return layout.repeat_interleave(bs, 0).repeat_interleave(bs, 1).to(device, dtype)


def _run(M, K, N, bs, layout, dtype, device="cuda"):
    from spartan.kernels.blocksparse_tma import WeightIndex, dense_times_blocksparse_weight

    w = torch.randn((N, K), device=device, dtype=dtype)
    x = torch.randn((M, K), device=device, dtype=dtype)
    w_masked = w * _mask(layout, bs, device, dtype)
    y = dense_times_blocksparse_weight(x, w, WeightIndex(layout, bs, device))
    torch.testing.assert_close(y.float(), x.float() @ w_masked.float().t(), **TOL)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 16, 256, 1000])
@pytest.mark.parametrize("bs", [16, 32, 64, 128])
def test_forward_matches_masked_dense(M, bs, dtype):
    K, N = 8 * bs, 6 * bs
    _run(M, K, N, bs, _layout(N // bs, K // bs, 0.5, seed=3), dtype)


@pytest.mark.parametrize("sparsity", [0.0, 0.8])
def test_forward_dense_and_very_sparse(sparsity):
    bs, K, N = 64, 512, 384
    _run(256, K, N, bs, _layout(N // bs, K // bs, sparsity, seed=5), torch.bfloat16)


def test_forward_empty_block_row_writes_zeros():
    bs, K, N = 64, 512, 384
    layout = _layout(N // bs, K // bs, 0.5, seed=6)
    layout[2, :] = 0
    _run(300, K, N, bs, layout, torch.bfloat16)


def test_rejects_misaligned_or_non_contiguous():
    from spartan.kernels.blocksparse_tma import WeightIndex, dense_times_blocksparse_weight

    bs, K, N = 64, 512, 384
    layout = _layout(N // bs, K // bs, 0.5, seed=1)
    w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16)
    x = torch.randn((8, 2 * K), device="cuda", dtype=torch.bfloat16)[:, ::2]
    with pytest.raises(ValueError):
        dense_times_blocksparse_weight(x, w, WeightIndex(layout, bs, "cuda"))
    with pytest.raises(ValueError):
        dense_times_blocksparse_weight(x.contiguous(), w, WeightIndex(layout[:-1], bs, "cuda"))
