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
def test_fused_gate_up_matches_the_two_products(M, bs, monkeypatch):
    """silu(x @ B_gate) * (x @ B_up) from one launch (FUSE 1) against the fp32 reference,
    autotuned and pinned to a plain and a transposed-product config. With the pair
    switched off the launch refuses more than 16 rows, as it did before 2026-11-12."""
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
    monkeypatch.setattr(v2, "PAIR_GATE_UP", False)
    with pytest.raises(NotImplementedError):
        v2.fused_gate_up(torch.randn((17, K), device="cuda", dtype=torch.bfloat16), g_vals, u_vals, index, bs)


@pytest.mark.parametrize("pair", [True, False])
def test_mlp_takes_the_fused_path_only_for_inference_at_decode_rows(pair, monkeypatch):
    """SwiGLUMLP on the default kernel: under no_grad the forward is the fused launch, at
    any row count by default and only at M <= 16 with the pair switched off (then past 16
    rows, and with autograd on, it is the three separate ops). All agree with the dense
    masked MLP."""
    from spartan.kernels import blocksparse_v2 as v2
    from spartan.layers.mlp import SwiGLUMLP

    monkeypatch.setattr(v2, "PAIR_GATE_UP", pair)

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
    assert calls == ([4, 16, 17] if pair else [4, 16]), calls


# -- the gate/up pair for training and the probe switches (2026-11-12, first run on Triton 3.9) --

_TRAIN_CFG = dict(TILE_M=128, TILE_N=64, TILE_K=64, GROUP_M=8, SPLIT_K=1, num_warps=8, num_stages=3)
_DECODE_CFG = dict(TILE_M=16, TILE_N=32, TILE_K=64, GROUP_M=8, SPLIT_K=1, num_warps=4, num_stages=3)


def _pair_operands(M, bs, seed=9):
    from spartan.kernels import blocksparse_v2 as v2

    K, N = 8 * bs, 6 * bs
    layout = _layout(N // bs, K // bs, 0.5, seed)
    layout_t = layout.t().contiguous()
    mask = _mask(layout, bs, "cuda", torch.bfloat16)
    wg = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * mask
    wu = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * mask
    g_vals = _compress(wg.t().contiguous(), layout_t.to("cuda"), bs)
    u_vals = _compress(wu.t().contiguous(), layout_t.to("cuda"), bs)
    mm = v2.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    return v2, mm, x, wg, wu, g_vals, u_vals


@pytest.mark.parametrize("bs", [64, 128])
@pytest.mark.parametrize("M", [16, 512, 600])
def test_gate_up_pair_kernels_match_the_separate_products(M, bs):
    """The three launches of the pair against fp32 references: the forward that keeps both
    pre-activations (FUSE 2), the summed input gradient (FUSE 3) and the one-kernel
    activation backward. Autotuned, then pinned to a plain and a transposed-product tile;
    M = 600 is ragged, so the masked stores of all three outputs are covered."""
    v2, mm, x, wg, wu, g_vals, u_vals = _pair_operands(M, bs)
    N = wg.shape[0]
    g_ref, u_ref = x.float() @ wg.float().t(), x.float() @ wu.float().t()
    h_ref = torch.nn.functional.silu(g_ref) * u_ref
    dg = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
    du = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
    dx_ref = dg.float() @ wg.float() + du.float() @ wu.float()
    pinned = _DECODE_CFG if M <= 16 else _TRAIN_CFG
    saved = v2.CONFIG_OVERRIDE["dense_times_bsr"]
    try:
        # autotuned on one cell only: each new (M, block, FUSE) key is a tune of about a
        # hundred compiles, and twelve of them took the suite past an hour on the A100
        tuned = (None,) if (M, bs) == (512, 64) else ()
        for cfg in (*tuned, dict(pinned, TRANS_DOT=0), dict(pinned, TRANS_DOT=1)):
            v2.CONFIG_OVERRIDE["dense_times_bsr"] = cfg
            h, g, u = v2.gate_up_keep(x, g_vals, u_vals, mm.by_col, bs)
            torch.testing.assert_close(g.float(), g_ref, msg=f"gate {cfg}", **TOL)
            torch.testing.assert_close(u.float(), u_ref, msg=f"up {cfg}", **TOL)
            torch.testing.assert_close(h.float(), h_ref, msg=f"act {cfg}", **TOL)
            dx = torch.empty_like(x)
            v2.dense_times_bsr_sum(dg[None], du[None], g_vals, u_vals, mm.by_row, bs, 1, dx[None], bs)
            torch.testing.assert_close(dx.float(), dx_ref, msg=f"input gradient {cfg}", **TOL)
    finally:
        v2.CONFIG_OVERRIDE["dense_times_bsr"] = saved

    # The reference differentiates at the same bf16 pre-activations the kernel is given:
    # near silu'(g) = 0 (g about -1.28) a reference taken at the unrounded g differs from
    # any bf16 computation by more than the tolerance (one element in 6144 on the A100).
    g16, u16 = g_ref.to(torch.bfloat16), u_ref.to(torch.bfloat16)
    g_leaf, u_leaf = g16.float().requires_grad_(True), u16.float().requires_grad_(True)
    want_g, want_u = torch.autograd.grad(torch.nn.functional.silu(g_leaf) * u_leaf, [g_leaf, u_leaf], dg.float())
    got_g, got_u = v2.swiglu_backward(dg, g16, u16)
    torch.testing.assert_close(got_g.float(), want_g, **TOL)
    torch.testing.assert_close(got_u.float(), want_u, **TOL)


@pytest.mark.parametrize("M", [16, 512])
def test_mlp_pair_matches_the_three_ops_with_gradients(M, monkeypatch):
    """SwiGLUMLP with the pair switched on: the output and the gradients for the input and
    the three stores agree with an fp32 reference of the same masked MLP, as closely as
    the separate ops do, and the fused launch serves no_grad at a training row count.

    The two bf16 paths round at different points of the chain (the pair computes the
    activation and its backward from fp32 values), so they are not compared element by
    element with each other: on the H100 5 of 147456 weight-gradient elements differed
    by more than 0.02 (2026-11-12). Each is measured against the fp32 reference instead,
    as root-mean-square error over root-mean-square value, and the pair must be within
    2% and no worse than twice the separate ops' error."""
    from spartan.kernels import blocksparse_v2 as v2
    from spartan.layers.mlp import SwiGLUMLP

    hidden, inter, bs = 512, 768, 64
    mlp = SwiGLUMLP(hidden, inter, "io_aware", block_size=bs, sparsity=0.5, seed=4, device="cuda",
                    dtype=torch.bfloat16)
    projections = (mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    dense = [(m.weight * m.mask()).detach().float().requires_grad_(True) for m in projections]
    mlp.sparsify()
    params = [m.w_vals for m in projections]
    x = torch.randn((1, M, hidden), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    d_out = torch.randn((1, M, hidden), device="cuda", dtype=torch.bfloat16)

    x32 = x.detach().float().requires_grad_(True)
    wg, wu, wd = dense
    ref = (torch.nn.functional.silu(x32 @ wg.t()) * (x32 @ wu.t())) @ wd.t()
    ref_dx, *ref_dw = torch.autograd.grad(ref, [x32, *dense], d_out.float())
    ref_grads = [ref_dx] + [
        _compress(dw.t().contiguous(), m.layout.t().contiguous(), bs) for dw, m in zip(ref_dw, projections)
    ]

    def rel_err(got, want):
        return float((got.float() - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt())

    errs = {}
    for pair in (False, True):
        monkeypatch.setattr(v2, "PAIR_GATE_UP", pair)
        out = mlp(x)
        grads = torch.autograd.grad(out, [x, *params], d_out)
        errs[pair] = [rel_err(out, ref.detach())] + [rel_err(g, w) for g, w in zip(grads, ref_grads)]
    with torch.no_grad():
        assert rel_err(mlp(x), ref.detach()) < 2e-2
    print("relative rms error (output, input, gate, up, down): separate", errs[False], "pair", errs[True])
    for name, three, pair in zip(("output", "input", "gate", "up", "down"), errs[False], errs[True]):
        assert pair < 2e-2, f"{name}: pair error {pair:.4f}"
        assert pair <= 2 * three + 1e-4, f"{name}: pair error {pair:.4f} against {three:.4f} for the separate ops"


@pytest.mark.parametrize("knobs", [
    dict(LOOP_STAGES=3), dict(LOOP_STAGES=4, LOOP_UNROLL=2), dict(LOOP_UNROLL=2),
    dict(EVICT_S="evict_first", EVICT_A="evict_last"), dict(EVICT_S="evict_last"),
])
def test_loop_and_cache_switches_leave_the_results_unchanged(knobs):
    """tl.range's num_stages / loop_unroll_factor and the L2 eviction hints are speed
    switches: forward, input gradient and weight gradient must not change with them."""
    v2, mm, x, wg, _, g_vals, _ = _pair_operands(512, 64, seed=13)
    x = x.requires_grad_(True)
    g_vals = g_vals.requires_grad_(True)
    loop = {k: v for k, v in knobs.items() if k.startswith("LOOP")}
    saved = dict(v2.CONFIG_OVERRIDE)
    v2.CONFIG_OVERRIDE["dense_times_bsr"] = dict(_TRAIN_CFG, TRANS_DOT=0, **knobs)
    v2.CONFIG_OVERRIDE["bsr_from_dense"] = dict(TILE_M=64, TILE_I=64, TILE_J=128, num_warps=4,
                                                num_stages=3, **loop)
    try:
        out = mm(x.view(1, 1, *x.shape), g_vals).view(x.shape[0], -1)
        dout = torch.randn_like(out)
        out.backward(dout)
    finally:
        v2.CONFIG_OVERRIDE.update(saved)
    torch.testing.assert_close(out.float(), x.detach().float() @ wg.float().t(), **TOL)
    torch.testing.assert_close(x.grad.float(), dout.float() @ wg.float(), **TOL)
    layout_t = mm.layout
    dw_t_ref = (x.detach().float().t() @ dout.float()) * _mask(layout_t.t(), 64, "cuda", torch.float32).t()
    torch.testing.assert_close(g_vals.grad.float(), _compress(dw_t_ref, layout_t.to("cuda"), 64), **TOL)


def test_density_keyed_autotune_tunes_each_sparsity(monkeypatch):
    """With TUNE_BY_DENSITY on, two sparsities at one shape get separate tunes."""
    from spartan.kernels import blocksparse_v2 as v2

    monkeypatch.setattr(v2, "TUNE_BY_DENSITY", True)
    bs, M = 64, 512
    K, N = 16 * bs, 4 * bs
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    tuner = v2._triton().dense_times_bsr
    before = len(tuner.cache)
    for sparsity in (0.25, 0.9):
        layout = _layout(N // bs, K // bs, sparsity, seed=3)
        layout_t = layout.t().contiguous()
        w = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * _mask(layout, bs, "cuda", torch.bfloat16)
        vals = _compress(w.t().contiguous(), layout_t.to("cuda"), bs)
        mm = v2.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")
        out = mm(x.view(1, 1, M, K), vals).view(M, N)
        torch.testing.assert_close(out.float(), x.float() @ w.float().t(), **TOL)
    assert len(tuner.cache) == before + 2
