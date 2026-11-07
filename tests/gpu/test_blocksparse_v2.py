"""GPU correctness of blocksparse_v2 (Triton backend) against dense references and
against the vendored Tillet kernel as oracle. The plumbing is already covered on
CPU by tests/test_blocksparse_v2_plumbing.py; this exercises the @triton.jit bodies
across the block sizes and M regimes of the kernel sweep, including the split-K
atomic path (M <= 16) and ragged M.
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


def _compress(dense, layout, bs):
    R, C = layout.shape
    tiles = dense.view(R, bs, C, bs).permute(0, 2, 1, 3)
    return tiles[layout.bool().to(dense.device)].contiguous().unsqueeze(0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("M", [1, 16, 256, 1000])
@pytest.mark.parametrize("bs", [16, 32, 64, 128])
def test_dds_forward_and_backward(M, bs, dtype):
    from spartan.kernels.blocksparse_v2 import matmul

    K, N, sparsity = 8 * bs, 6 * bs, 0.5
    device = "cuda"
    w = torch.randn((N, K), device=device, dtype=dtype)
    layout = _layout(N // bs, K // bs, sparsity, seed=3)  # over W (N x K)
    layout_t = layout.t().contiguous()  # over B = W^T (K x N), as the MLP uses it
    w_masked_t = (w * _mask(layout, bs, device, dtype)).t().contiguous()
    w_vals = _compress(w_masked_t, layout_t.to(device), bs).requires_grad_(True)
    x = torch.randn((M, K), device=device, dtype=dtype, requires_grad=True)

    mm = matmul(layout_t.unsqueeze(0), bs, "dds", device)
    out = mm(x.view(1, 1, M, K), w_vals).view(M, N)
    torch.testing.assert_close(out.float(), x.detach().float() @ w_masked_t.float(), **TOL)

    dout = torch.randn_like(out)
    out.backward(dout)
    torch.testing.assert_close(x.grad.float(), dout.float() @ w_masked_t.t().float(), **TOL)
    dw_t_ref = (x.detach().float().t() @ dout.float()) * _mask(layout, bs, device, torch.float32).t()
    torch.testing.assert_close(w_vals.grad.float(), _compress(dw_t_ref, layout_t.to(device), bs), **TOL)


@pytest.mark.parametrize("M", [1, 256])
@pytest.mark.parametrize("bs", [32, 64])
def test_dds_matches_tillet_oracle(M, bs):
    from spartan.kernels import blocksparse_tillet, blocksparse_v2

    K, N, device, dtype = 512, 256, "cuda", torch.float16
    w = torch.randn((N, K), device=device, dtype=dtype)
    layout = _layout(N // bs, K // bs, 0.5, seed=7)
    layout_t = layout.t().contiguous()
    w_vals = _compress((w * _mask(layout, bs, device, dtype)).t().contiguous(), layout_t.to(device), bs)
    x = torch.randn((M, K), device=device, dtype=dtype)

    ours = blocksparse_v2.matmul(layout_t.unsqueeze(0), bs, "dds", device)(x.view(1, 1, M, K), w_vals)
    ref = blocksparse_tillet.matmul(layout_t.unsqueeze(0).to(device), bs, "dds", device)(x.view(1, 1, M, K), w_vals)
    torch.testing.assert_close(ours.float(), ref.float(), **TOL)


@pytest.mark.parametrize("bs", [16, 64])
def test_dsd_and_sdd_forward(bs):
    from spartan.kernels.blocksparse_v2 import matmul

    device, dtype = "cuda", torch.float16
    M, K, N = 5 * bs, 4 * bs, 200
    # dsd: sparse A (M x K) times dense B
    lay = _layout(M // bs, K // bs, 0.5, seed=8)
    a_dense = torch.randn((M, K), device=device, dtype=dtype) * _mask(lay, bs, device, dtype)
    a_vals = _compress(a_dense, lay.to(device), bs)
    b = torch.randn((K, N), device=device, dtype=dtype)
    c = matmul(lay, bs, "dsd", device)(a_vals, b.view(1, 1, K, N)).view(M, N)
    torch.testing.assert_close(c.float(), a_dense.float() @ b.float(), **TOL)
    # sdd: sparse C (M x N') = dense A times dense B
    Np = 3 * bs
    lay_c = _layout(M // bs, Np // bs, 0.5, seed=9)
    a2 = torch.randn((M, K), device=device, dtype=dtype)
    b2 = torch.randn((K, Np), device=device, dtype=dtype)
    c_vals = matmul(lay_c, bs, "sdd", device)(a2.view(1, 1, M, K), b2.view(1, 1, K, Np))
    c_ref = _compress((a2.float() @ b2.float()) * _mask(lay_c, bs, device, torch.float32), lay_c.to(device), bs)
    torch.testing.assert_close(c_vals.float(), c_ref, **TOL)


@pytest.mark.parametrize("unmasked", [False, True])
@pytest.mark.parametrize("trans_dot", [0, 1])
@pytest.mark.parametrize("M", [512, 600])
def test_transposed_product_and_unmasked_loads(M, trans_dot, unmasked):
    """The two forward-kernel variants the autotuner only reaches on model-sized shapes:
    the transposed product on a tall tile, and loads without masks. M = 512 is a whole
    number of row tiles (masks dropped when `unmasked`), M = 600 is ragged (masks kept
    either way). Launched as explicit configs, forward and both gradients."""
    from spartan.kernels import blocksparse_v2 as v2

    bs, dtype, device = 64, torch.bfloat16, "cuda"
    K, N = 8 * bs, 6 * bs
    w = torch.randn((N, K), device=device, dtype=dtype)
    layout = _layout(N // bs, K // bs, 0.5, seed=11)
    layout_t = layout.t().contiguous()
    w_masked_t = (w * _mask(layout, bs, device, dtype)).t().contiguous()
    w_vals = _compress(w_masked_t, layout_t.to(device), bs).requires_grad_(True)
    x = torch.randn((M, K), device=device, dtype=dtype, requires_grad=True)

    saved = dict(v2.CONFIG_OVERRIDE)
    v2.CONFIG_OVERRIDE["dense_times_bsr"] = dict(
        TILE_M=256, TILE_N=64, TILE_K=64, GROUP_M=8, SPLIT_K=1, TRANS_DOT=trans_dot,
        UNMASKED=unmasked, num_warps=8, num_stages=3,
    )
    v2.CONFIG_OVERRIDE["bsr_from_dense"] = dict(
        TILE_M=64, TILE_I=64, TILE_J=128, UNMASKED=unmasked, num_warps=4, num_stages=3,
    )
    try:
        mm = v2.matmul(layout_t.unsqueeze(0), bs, "dds", device)
        out = mm(x.view(1, 1, M, K), w_vals).view(M, N)
        dout = torch.randn_like(out)
        out.backward(dout)
    finally:
        v2.CONFIG_OVERRIDE.update(saved)

    torch.testing.assert_close(out.float(), x.detach().float() @ w_masked_t.float(), **TOL)
    torch.testing.assert_close(x.grad.float(), dout.float() @ w_masked_t.t().float(), **TOL)
    dw_t_ref = (x.detach().float().t() @ dout.float()) * _mask(layout, bs, device, torch.float32).t()
    torch.testing.assert_close(w_vals.grad.float(), _compress(dw_t_ref, layout_t.to(device), bs), **TOL)


@pytest.mark.parametrize("bs", [64, 128])
@pytest.mark.parametrize("M", [1, 16])
def test_fused_gate_up_matches_the_two_products(M, bs):
    """silu(x @ B_gate) * (x @ B_up) from one launch (GATE_UP) against the fp32 reference,
    autotuned and pinned to a plain and a transposed-product config."""
    from spartan.kernels import blocksparse_v2 as v2

    K, N = 8 * bs, 6 * bs
    layout = _layout(N // bs, K // bs, 0.5, 9)
    layout_t = layout.t().contiguous()
    mask = _mask(layout, bs, "cuda", torch.bfloat16)
    wg = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * mask
    wu = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * mask
    g_vals = _compress(wg.t().contiguous(), layout_t.to("cuda"), bs)
    u_vals = _compress(wu.t().contiguous(), layout_t.to("cuda"), bs)
    index = v2.BSRIndex(layout_t, "col", "cuda")
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    ref = torch.nn.functional.silu(x.float() @ wg.float().t()) * (x.float() @ wu.float().t())
    saved = v2.CONFIG_OVERRIDE["dense_times_bsr"]
    try:
        for cfg in (None,
                    dict(TILE_M=16, TILE_N=32, TILE_K=64, GROUP_M=8, SPLIT_K=1, TRANS_DOT=0, num_warps=4, num_stages=3),
                    dict(TILE_M=16, TILE_N=64, TILE_K=32, GROUP_M=8, SPLIT_K=1, TRANS_DOT=1, num_warps=4, num_stages=3)):
            v2.CONFIG_OVERRIDE["dense_times_bsr"] = cfg
            h = v2.fused_gate_up(x, g_vals, u_vals, index, bs)
            torch.testing.assert_close(h.float(), ref, msg=f"fused {cfg}", **TOL)
    finally:
        v2.CONFIG_OVERRIDE["dense_times_bsr"] = saved
    with pytest.raises(NotImplementedError):
        v2.fused_gate_up(torch.randn((17, K), device="cuda", dtype=torch.bfloat16), g_vals, u_vals, index, bs)


def test_mlp_takes_the_fused_path_only_for_inference_at_decode_rows():
    """SwiGLUMLP on the default kernel: under no_grad at M <= 16 the forward is the fused
    launch; with autograd on, or past 16 rows, it is the three separate ops. All agree
    with the dense masked MLP."""
    from spartan.kernels import blocksparse_v2 as v2
    from spartan.layers.mlp import SwiGLUMLP

    hidden, inter, bs = 512, 768, 64
    mlp = SwiGLUMLP(hidden, inter, "io_aware", block_size=bs, sparsity=0.5, seed=4, device="cuda",
                    dtype=torch.bfloat16)
    assert mlp.gate_proj.kernel == "v2"
    wg, wu, wd = (m.weight * m.mask() for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    mlp.sparsify()
    calls = []
    original = v2.fused_gate_up

    def counting(*a, **k):
        calls.append(a[0].shape[0])
        return original(*a, **k)

    v2.fused_gate_up = counting
    try:
        for M in (4, 16, 17):
            x = torch.randn((1, M, hidden), device="cuda", dtype=torch.bfloat16)
            ref = (torch.nn.functional.silu(x.float() @ wg.float().t()) * (x.float() @ wu.float().t())) @ wd.float().t()
            with torch.no_grad():
                y = mlp(x)
            torch.testing.assert_close(y.float(), ref, **TOL)
            y_grad = mlp(x)
            torch.testing.assert_close(y_grad.float(), ref, **TOL)
            assert y_grad.requires_grad
    finally:
        v2.fused_gate_up = original
    assert calls == [4, 16], calls
