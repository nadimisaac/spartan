"""Correctness of the vendored Tillet block-sparse kernel (dds mode, as the MLP uses it).

Conventions mirror the course repo's TritonIOAwareLinear:
  - weight W has shape (N, K) = (out, in); the layout is blocked on W's grid
  - the kernel consumes W transposed: layout.t() (K-blocks x N-blocks) and the
    kept blocks of (W*mask).t() stacked in row-major block order, so that
    out = X @ (W*mask).T = F.linear(X, W*mask)

When blocksparse_v2's forward kernel lands, point these tests at it too (same interface).
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _random_layout(n_blocks_r: int, n_blocks_c: int, sparsity: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    layout = torch.bernoulli(torch.full((n_blocks_r, n_blocks_c), 1.0 - sparsity), generator=g)
    layout[0, 0] = 1.0  # keep at least one block so the compressed operand is non-empty
    return layout.long()


def _compress_t(dense_t: torch.Tensor, layout_t: torch.Tensor, block: int) -> torch.Tensor:
    """Stack kept (block x block) tiles of dense_t (K,N) in row-major block order."""
    blocks = [
        dense_t[i * block:(i + 1) * block, j * block:(j + 1) * block]
        for i in range(layout_t.shape[0])
        for j in range(layout_t.shape[1])
        if layout_t[i, j]
    ]
    return torch.stack(blocks)


@pytest.mark.parametrize("M", [1, 256])
@pytest.mark.parametrize("block", [32, 64])
def test_dds_forward_and_backward(M, block):
    from spartan.kernels.blocksparse_tillet import matmul

    K, N, sparsity = 512, 256, 0.5
    device, dtype = "cuda", torch.float16

    w = torch.randn((N, K), device=device, dtype=dtype)
    layout = _random_layout(N // block, K // block, sparsity, seed=3).to(device)
    mask = layout.repeat_interleave(block, 0).repeat_interleave(block, 1).to(device, dtype)
    layout_t = layout.t().contiguous()

    w_masked_t = (w * mask).t().contiguous()  # (K, N)
    w_vals = _compress_t(w_masked_t, layout_t, block).unsqueeze(0).contiguous()
    w_vals.requires_grad_(True)

    x = torch.randn((M, K), device=device, dtype=dtype, requires_grad=True)

    mm = matmul(layout_t.unsqueeze(0), block, "dds", device)
    out = mm(x.view(1, 1, M, K), w_vals).view(M, N)

    ref = x.detach().float() @ w_masked_t.float()
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)

    # Backward: both grads layout-aware.
    dout = torch.randn_like(out)
    out.backward(dout)

    dx_ref = dout.float() @ w_masked_t.t().float()
    torch.testing.assert_close(x.grad.float(), dx_ref, rtol=2e-2, atol=2e-2)

    dw_t_ref = (x.detach().float().t() @ dout.float()) * mask.t().float()
    dw_vals_ref = _compress_t(dw_t_ref, layout_t, block).unsqueeze(0)
    torch.testing.assert_close(w_vals.grad.float(), dw_vals_ref, rtol=2e-2, atol=2e-2)
