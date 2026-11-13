"""CPU spec for blocksparse_v2: index construction and the autograd plumbing of all
three modes, run through the pure-torch backend against dense masked references.

The torch backend executes the *same* index arrays and intra-block strides the
Triton kernels receive, so a pass here means the GPU session only has to
validate the two @triton.jit bodies (tests/gpu/test_blocksparse_v2.py).
"""

import pytest
import torch

from spartan.kernels import blocksparse_v2 as v2
from spartan.kernels.blocksparse_v2 import BSRIndex, matmul

torch.manual_seed(0)


def _layout(rows, cols, sparsity, seed):
    g = torch.Generator().manual_seed(seed)
    lay = (torch.rand((rows, cols), generator=g) >= sparsity).long()
    lay[0, 0] = 1
    return lay


def _mask(layout, bs):
    return layout.repeat_interleave(bs, 0).repeat_interleave(bs, 1).float()


def _compress(dense, layout, bs):
    """Kept blocks of `dense` in row-major layout order, each as stored -> (1, nnz, bs, bs)."""
    R, C = layout.shape
    tiles = dense.view(R, bs, C, bs).permute(0, 2, 1, 3)
    return tiles[layout.bool()].contiguous().unsqueeze(0)


def _decompress(vals, layout, bs):
    R, C = layout.shape
    dense = torch.zeros((R * bs, C * bs), dtype=vals.dtype)
    tiles = dense.view(R, bs, C, bs).permute(0, 2, 1, 3)
    tiles[layout.bool()] = vals[0]
    return dense


# ---------------------------------------------------------------- BSRIndex


def test_bsr_index_row_and_col_views_address_the_same_blocks():
    lay = _layout(5, 7, 0.5, seed=1)
    by_row = BSRIndex(lay, "row", "cpu")
    by_col = BSRIndex(lay, "col", "cpu")
    nnz = int(lay.sum())
    assert by_row.nnz == by_col.nnz == nnz
    assert by_row.n_rows == 5 and by_col.n_rows == 7
    assert by_row.ptr[-1].item() == nnz and by_col.ptr[-1].item() == nnz
    # Row view: storage ids are the natural order, and (row, idx) enumerates nonzeros row-major.
    assert torch.equal(by_row.bid, torch.arange(nnz, dtype=torch.int32))
    nz = lay.nonzero()
    for r in range(5):
        lo, hi = by_row.ptr[r].item(), by_row.ptr[r + 1].item()
        assert torch.equal(by_row.idx[lo:hi].long(), nz[nz[:, 0] == r][:, 1])
    # Col view: for each column, idx lists the rows and bid points at the same storage slot.
    for c in range(7):
        lo, hi = by_col.ptr[c].item(), by_col.ptr[c + 1].item()
        for t in range(lo, hi):
            r, b = by_col.idx[t].item(), by_col.bid[t].item()
            assert lay[r, c] == 1
            assert nz[b].tolist() == [r, c]
    assert by_row.max_nnz == int(lay.sum(1).max())


def test_bsr_index_handles_empty_rows_and_columns():
    lay = torch.zeros((3, 4), dtype=torch.int64)
    lay[1, 2] = 1
    by_row = BSRIndex(lay, "row", "cpu")
    assert by_row.ptr.tolist() == [0, 0, 1, 1]
    assert by_row.max_nnz == 1


def test_matmul_rejects_empty_layout_and_unsupported_options():
    with pytest.raises(ValueError):
        matmul(torch.zeros((2, 2), dtype=torch.int64), 16, "dds", "cpu", backend="torch")
    lay = torch.ones((2, 2), dtype=torch.int64)
    with pytest.raises(NotImplementedError):
        matmul(lay, 16, "dds", "cpu", trans_a=True, backend="torch")
    with pytest.raises(NotImplementedError):
        matmul(lay, 16, "xyz", "cpu", backend="torch")


# ---------------------------------------------------------------- dds (the MLP forward)


@pytest.mark.parametrize("M", [1, 40])
@pytest.mark.parametrize("bs", [16, 32])
def test_dds_forward_and_grads_match_dense_reference(M, bs):
    K, N, sparsity = 4 * bs, 6 * bs, 0.5
    lay = _layout(K // bs, N // bs, sparsity, seed=3)  # over B (K x N)
    b_dense = torch.randn((K, N)) * _mask(lay, bs)
    b_vals = _compress(b_dense, lay, bs).requires_grad_(True)
    a = torch.randn((M, K), requires_grad=True)

    mm = matmul(lay.unsqueeze(0), bs, "dds", "cpu", backend="torch")
    c = mm(a.view(1, 1, M, K), b_vals).view(M, N)
    torch.testing.assert_close(c, a @ b_dense, rtol=1e-4, atol=1e-4)

    dc = torch.randn_like(c)
    c.backward(dc)
    torch.testing.assert_close(a.grad, dc @ b_dense.t(), rtol=1e-4, atol=1e-4)
    db_ref = _compress((a.detach().t() @ dc) * _mask(lay, bs), lay, bs)
    torch.testing.assert_close(b_vals.grad, db_ref, rtol=1e-4, atol=1e-4)


def test_dds_batched_z():
    bs, M, K, N = 16, 8, 64, 48
    lay = _layout(K // bs, N // bs, 0.4, seed=4)
    b_dense = torch.randn((2, K, N)) * _mask(lay, bs)
    b_vals = torch.cat([_compress(b_dense[z], lay, bs) for z in range(2)], dim=0)
    a = torch.randn((2, 1, M, K))
    mm = matmul(lay, bs, "dds", "cpu", backend="torch")
    c = mm(a, b_vals)
    assert c.shape == (2, 1, M, N)
    torch.testing.assert_close(c[:, 0], torch.bmm(a[:, 0], b_dense), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------- dsd


@pytest.mark.parametrize("bs", [16, 32])
def test_dsd_forward_and_grads_match_dense_reference(bs):
    M, K, N = 5 * bs, 3 * bs, 37
    lay = _layout(M // bs, K // bs, 0.5, seed=5)  # over A (M x K)
    a_dense = torch.randn((M, K)) * _mask(lay, bs)
    a_vals = _compress(a_dense, lay, bs).requires_grad_(True)
    b = torch.randn((K, N), requires_grad=True)

    mm = matmul(lay, bs, "dsd", "cpu", backend="torch")
    c = mm(a_vals, b.view(1, 1, K, N)).view(M, N)
    torch.testing.assert_close(c, a_dense @ b, rtol=1e-4, atol=1e-4)

    dc = torch.randn_like(c)
    c.backward(dc)
    torch.testing.assert_close(b.grad, a_dense.t() @ dc, rtol=1e-4, atol=1e-4)
    da_ref = _compress((dc @ b.detach().t()) * _mask(lay, bs), lay, bs)
    torch.testing.assert_close(a_vals.grad, da_ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------- sdd


@pytest.mark.parametrize("bs", [16, 32])
def test_sdd_forward_and_grads_match_dense_reference(bs):
    M, K, N = 4 * bs, 29, 3 * bs
    lay = _layout(M // bs, N // bs, 0.5, seed=6)  # over C (M x N)
    a = torch.randn((M, K), requires_grad=True)
    b = torch.randn((K, N), requires_grad=True)

    mm = matmul(lay, bs, "sdd", "cpu", backend="torch")
    c_vals = mm(a.view(1, 1, M, K), b.view(1, 1, K, N))
    assert c_vals.shape == (1, int(lay.sum()), bs, bs)
    c_ref = (a @ b) * _mask(lay, bs)
    torch.testing.assert_close(_decompress(c_vals.detach(), lay, bs), c_ref, rtol=1e-4, atol=1e-4)

    dc_vals = torch.randn_like(c_vals)
    c_vals.backward(dc_vals)
    dc_dense = _decompress(dc_vals, lay, bs)  # zero outside the layout
    torch.testing.assert_close(a.grad, dc_dense @ b.detach().t(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(b.grad, a.detach().t() @ dc_dense, rtol=1e-4, atol=1e-4)


# -- pieces of the gate/up pair, torch backend ------------------------------------------------


def test_swiglu_backward_matches_autograd():
    g = torch.randn((7, 48), requires_grad=True)
    u = torch.randn((7, 48), requires_grad=True)
    dh = torch.randn((7, 48))
    ref_g, ref_u = torch.autograd.grad(torch.nn.functional.silu(g) * u, [g, u], dh)
    dg, du = v2.swiglu_backward(dh, g.detach(), u.detach(), backend="torch")
    torch.testing.assert_close(dg, ref_g, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(du, ref_u, rtol=1e-5, atol=1e-6)


def test_dense_times_bsr_sum_is_the_sum_of_the_two_products():
    bs, R, C, M = 4, 5, 3, 6
    layout = (torch.rand((R, C), generator=torch.Generator().manual_seed(2)) < 0.6).long()
    layout[0, 0] = 1
    index = v2.BSRIndex(layout, "row", "cpu")
    vals, vals2 = torch.randn((2, 1, index.nnz, bs, bs)).unbind(0)
    a, a2 = torch.randn((2, 1, M, C * bs)).unbind(0)
    one, two, both = (torch.empty((1, M, R * bs)) for _ in range(3))
    v2.dense_times_bsr(a, vals, index, bs, 1, one, bs, backend="torch")
    v2.dense_times_bsr(a2, vals2, index, bs, 1, two, bs, backend="torch")
    v2.dense_times_bsr_sum(a, a2, vals, vals2, index, bs, 1, both, bs, backend="torch")
    torch.testing.assert_close(both, one + two, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        v2.dense_times_bsr_sum(a, a2[:, :3], vals, vals2, index, bs, 1, both, bs, backend="torch")


def test_density_bucket_separates_sparsities_only_when_switched_on(monkeypatch):
    dense = v2.BSRIndex(torch.ones((4, 16), dtype=torch.long), "row", "cpu")  # 16 kept per row
    sparse = v2.BSRIndex(torch.eye(4, 16, dtype=torch.long), "row", "cpu")  # 1 kept per row
    monkeypatch.setattr(v2, "TUNE_BY_DENSITY", False)
    assert v2._density_bucket(dense) == v2._density_bucket(sparse) == 0
    monkeypatch.setattr(v2, "TUNE_BY_DENSITY", True)
    assert (v2._density_bucket(dense), v2._density_bucket(sparse)) == (4, 0)
