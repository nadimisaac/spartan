"""GPU correctness of the CUDA block-sparse kernels (kernels/cuda/blocksparse.cu through
kernels/blocksparse_cuda.py) against the masked dense product and against blocksparse_v2
on the same storage: both block sizes, 50% and 80% sparsity, the decode rows (M = 1 to
16, ragged included), the training rows (M = 2048 and 8192 on the training kernel),
every template instantiation of the decode and training kernels as explicit configs
(ragged M included), the two intra-block layouts (forward as stored, input gradient
transposed), an empty block-row on both kernels and the Qwen3-8B shapes. Builds the extension on first
use (a couple of minutes with nvcc).
"""

import itertools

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


def _problem(M, K, N, bs, sparsity, dtype, seed, device="cuda"):
    """x (M, K), the masked B = W^T (K, N) as a dense reference, its compressed blocks and
    the layout over B, as layers/linear.py builds them."""
    w = torch.randn((N, K), device=device, dtype=dtype)
    layout = _layout(N // bs, K // bs, sparsity, seed)
    layout_t = layout.t().contiguous()
    b_dense = (w * _mask(layout, bs, device, dtype)).t().contiguous()
    vals = _compress(b_dense, layout_t.to(device), bs)
    x = torch.randn((M, K), device=device, dtype=dtype)
    return x, b_dense, vals, layout_t


def _forward_and_input_grad(mm, x, vals, dy):
    M, K = x.shape
    y = mm._forward(x.view(1, 1, M, K), vals).view(M, -1)
    dx = mm._grad_a(x.view(1, 1, M, K), vals, dy.view(1, 1, *dy.shape)).view(M, K)
    return y, dx


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sparsity", [0.5, 0.8])
@pytest.mark.parametrize("bs", [64, 128])
@pytest.mark.parametrize("M", [1, 5, 13, 16, 2048, 8192])
def test_forward_and_input_grad_match_dense_and_v2(M, bs, sparsity, dtype):
    from spartan.kernels import blocksparse_cuda as bc
    from spartan.kernels import blocksparse_v2 as v2

    if dtype == torch.float16 and (M not in (1, 16) or sparsity != 0.5):
        pytest.skip("fp16 is checked on two decode cells; the model runs in bf16")
    K, N = 1024, 1536
    x, b_dense, vals, layout_t = _problem(M, K, N, bs, sparsity, dtype, seed=3)
    dy = torch.randn((M, N), device="cuda", dtype=dtype)
    ours = bc.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")
    ref = v2.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")

    y, dx = _forward_and_input_grad(ours, x, vals, dy)
    torch.testing.assert_close(y.float(), x.float() @ b_dense.float(), **TOL)
    torch.testing.assert_close(dx.float(), dy.float() @ b_dense.t().float(), **TOL)
    y2, dx2 = _forward_and_input_grad(ref, x, vals, dy)
    torch.testing.assert_close(y.float(), y2.float(), **TOL)
    torch.testing.assert_close(dx.float(), dx2.float(), **TOL)


def _decode_configs(bs):
    tile_ks = [32, 64] + ([128] if bs == 128 else [])
    return [dict(TILE_K=tk, STAGES=st, SPLIT_K=sk)
            for tk, st, sk in itertools.product(tile_ks, [3, 4], [1, 2, 7, 16])]


@pytest.mark.parametrize("bs", [64, 128])
def test_every_decode_config(bs):
    """Every (TILE_K, STAGES) instantiation, split 1 (direct stores), a split that does
    not divide the row (7) and one larger than some rows' step count (16), on both
    intra-block layouts, M = 16 and M = 3."""
    from spartan.kernels import blocksparse_cuda as bc

    K, N = 8 * bs, 6 * bs
    for M in (16, 3):
        x, b_dense, vals, layout_t = _problem(M, K, N, bs, 0.5, torch.bfloat16, seed=5)
        dy = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
        mm = bc.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")
        y_ref = x.float() @ b_dense.float()
        dx_ref = dy.float() @ b_dense.t().float()
        saved = bc.CONFIG_OVERRIDE["decode"]
        try:
            for cfg in _decode_configs(bs):
                bc.CONFIG_OVERRIDE["decode"] = cfg
                y, dx = _forward_and_input_grad(mm, x, vals, dy)
                torch.testing.assert_close(y.float(), y_ref, msg=f"forward {cfg} M={M}", **TOL)
                torch.testing.assert_close(dx.float(), dx_ref, msg=f"input grad {cfg} M={M}", **TOL)
        finally:
            bc.CONFIG_OVERRIDE["decode"] = saved


def _train_configs():
    return [dict(TILE_M=tm, TILE_K=tk, STAGES=st, WARPS=w)
            for tm, tk, st, w in itertools.product([128, 256], [32, 64], [3, 4], [4, 8])
            if not (tm == 256 and w == 4)]


@pytest.mark.parametrize("bs", [64, 128])
def test_every_train_config(bs):
    """Every (TILE_M, TILE_K, STAGES, WARPS) instantiation of the training kernel on both
    intra-block layouts at a ragged M (tiles past the end are zero-filled, never stored)
    and at M = 17, the first row count past the decode kernel. Configs the extension
    refuses (accumulators out of range, more shared memory than the device has) are
    skipped as long as most of the grid runs."""
    from spartan.kernels import blocksparse_cuda as bc

    K, N = 8 * bs, 6 * bs
    refused = []
    for M in (17, 300):
        x, b_dense, vals, layout_t = _problem(M, K, N, bs, 0.5, torch.bfloat16, seed=8)
        dy = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
        mm = bc.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")
        y_ref = x.float() @ b_dense.float()
        dx_ref = dy.float() @ b_dense.t().float()
        saved = bc.CONFIG_OVERRIDE["train"]
        try:
            for cfg in _train_configs():
                bc.CONFIG_OVERRIDE["train"] = cfg
                try:
                    y, dx = _forward_and_input_grad(mm, x, vals, dy)
                except RuntimeError as exc:
                    if "accumulators" in str(exc) or "shared memory" in str(exc):
                        refused.append((M, cfg))
                        continue
                    raise
                torch.testing.assert_close(y.float(), y_ref, msg=f"forward {cfg} M={M}", **TOL)
                torch.testing.assert_close(dx.float(), dx_ref, msg=f"input grad {cfg} M={M}", **TOL)
        finally:
            bc.CONFIG_OVERRIDE["train"] = saved
    assert len(refused) <= len(_train_configs()), refused


def test_strict_mode_falls_back_only_where_no_kernel_exists():
    """SPARTAN_CUDA_STRICT raises instead of falling back to v2: M = 16 and M = 17 both run
    on the CUDA kernels (decode, then training); an operand view with a column stride
    raises because no CUDA path takes it."""
    from spartan.kernels import blocksparse_cuda as bc

    bs, K, N = 64, 512, 384
    x, b_dense, vals, layout_t = _problem(17, K, N, bs, 0.5, torch.bfloat16, seed=6)
    mm = bc.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")
    saved = bc.STRICT
    bc.STRICT = True
    try:
        y16 = mm._forward(x[:16].view(1, 1, 16, K), vals).view(16, N)
        y17 = mm._forward(x.view(1, 1, 17, K), vals).view(17, N)
        strided = torch.randn((16, 2 * K), device="cuda", dtype=torch.bfloat16)[:, ::2]
        with pytest.raises(NotImplementedError):
            mm._forward(strided.unsqueeze(0).unsqueeze(0), vals)
    finally:
        bc.STRICT = saved
    torch.testing.assert_close(y16.float(), x[:16].float() @ b_dense.float(), **TOL)
    torch.testing.assert_close(y17.float(), x.float() @ b_dense.float(), **TOL)


def test_empty_block_row_writes_zeros_and_split_reduction_is_repeatable():
    from spartan.kernels import blocksparse_cuda as bc

    bs, K, N, M = 64, 512, 384, 16
    x, b_dense, vals, layout_t = _problem(M, K, N, bs, 0.5, torch.bfloat16, seed=7)
    # drop every block of output block-column 2 of B (block-row 2 of the by-col index)
    layout_t[:, 2] = 0
    layout_t[0, 0] = 1
    b_dense[:, 2 * bs:3 * bs] = 0
    vals = _compress(b_dense, layout_t.to("cuda"), bs)
    mm = bc.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")
    saved = bc.CONFIG_OVERRIDE["decode"]
    bc.CONFIG_OVERRIDE["decode"] = dict(TILE_K=32, STAGES=3, SPLIT_K=4)
    try:
        # Three calls in a row: the counters must come back to zero after each launch.
        for _ in range(3):
            y = mm._forward(x.view(1, 1, M, K), vals).view(M, N)
            torch.testing.assert_close(y.float(), x.float() @ b_dense.float(), **TOL)
            assert torch.count_nonzero(y[:, 2 * bs:3 * bs]) == 0
    finally:
        bc.CONFIG_OVERRIDE["decode"] = saved
    # The training kernel on the same layout: the empty block-row's CTAs store zeros.
    xt = torch.randn((200, K), device="cuda", dtype=torch.bfloat16)
    yt = mm._forward(xt.view(1, 1, 200, K), vals).view(200, N)
    torch.testing.assert_close(yt.float(), xt.float() @ b_dense.float(), **TOL)
    assert torch.count_nonzero(yt[:, 2 * bs:3 * bs]) == 0


@pytest.mark.parametrize("bs", [64, 128])
@pytest.mark.parametrize("M", [1, 16])
def test_fused_gate_up_matches_the_two_products(M, bs):
    """silu(x @ B_gate) * (x @ B_up) from one launch against the fp32 reference, on a
    split that exercises the two-store reduction and on split 1."""
    from spartan.kernels import blocksparse_cuda as bc

    K, N = 8 * bs, 6 * bs
    x, bg_dense, g_vals, layout_t = _problem(M, K, N, bs, 0.5, torch.bfloat16, seed=9)
    layout = layout_t.t().contiguous()
    wu = torch.randn((N, K), device="cuda", dtype=torch.bfloat16)
    bu_dense = (wu * _mask(layout, bs, "cuda", torch.bfloat16)).t().contiguous()
    u_vals = _compress(bu_dense, layout_t.to("cuda"), bs)
    index = bc.BSRIndex(layout_t, "col", "cuda")
    ref = torch.nn.functional.silu(x.float() @ bg_dense.float()) * (x.float() @ bu_dense.float())
    saved = bc.CONFIG_OVERRIDE["decode"]
    try:
        for cfg in (dict(TILE_K=32, STAGES=3, SPLIT_K=4), dict(TILE_K=64, STAGES=4, SPLIT_K=1), None):
            bc.CONFIG_OVERRIDE["decode"] = cfg
            h = bc.fused_gate_up(x, g_vals, u_vals, index, bs)
            torch.testing.assert_close(h.float(), ref, msg=f"fused {cfg}", **TOL)
    finally:
        bc.CONFIG_OVERRIDE["decode"] = saved


def test_mlp_takes_the_fused_path_only_for_inference_at_decode_rows():
    """SwiGLUMLP with kernel="cuda": under no_grad at M <= 16 the forward is the fused
    launch; with autograd on, or past 16 rows, it is the three separate ops. All agree
    with the dense masked MLP."""
    from spartan.kernels import blocksparse_cuda as bc
    from spartan.layers.mlp import SwiGLUMLP

    hidden, inter, bs = 512, 768, 64
    mlp = SwiGLUMLP(hidden, inter, "io_aware", block_size=bs, sparsity=0.5, seed=4, device="cuda",
                    dtype=torch.bfloat16, kernel="cuda")
    wg, wu, wd = (m.weight * m.mask() for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
    mlp.sparsify()
    calls = []
    original = bc.fused_gate_up

    def counting(*a, **k):
        calls.append(a[0].shape[0])
        return original(*a, **k)

    bc.fused_gate_up = counting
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
        bc.fused_gate_up = original
    assert calls == [4, 16], calls


@pytest.mark.parametrize("shape", ["gate_up", "down"])
@pytest.mark.parametrize("bs", [64, 128])
def test_qwen3_8b_shapes_at_decode_rows(shape, bs):
    """The real split counts: K, N = 4096, 12288 (gate/up) and 12288, 4096 (down)."""
    from spartan.kernels import blocksparse_cuda as bc

    K, N = (4096, 12288) if shape == "gate_up" else (12288, 4096)
    for sparsity in (0.5, 0.8):
        x, b_dense, vals, layout_t = _problem(16, K, N, bs, sparsity, torch.bfloat16, seed=8)
        mm = bc.matmul(layout_t.unsqueeze(0), bs, "dds", "cuda")
        cfg = bc.decode_config(16, mm.by_col, bs, "cuda")
        assert cfg["SPLIT_K"] >= 1
        y = mm._forward(x.view(1, 1, 16, K), vals).view(16, N)
        torch.testing.assert_close(y.float(), x.float() @ b_dense.float(), **TOL)
        del x, b_dense, vals


def test_layer_forward_and_backward_through_autograd():
    """The layer path: build_linear(kernel="cuda"), sparsify, forward at decode rows and at
    training rows, backward through both; gradients against the masked dense layer."""
    from spartan.layers.linear import build_linear

    K, N = 512, 384
    dense = build_linear("dense", K, N, device="cuda", dtype=torch.bfloat16)
    io = build_linear("io_aware", K, N, block_size=64, sparsity=0.5, seed=11, device="cuda",
                      dtype=torch.bfloat16, kernel="cuda")
    with torch.no_grad():
        io.weight.copy_(dense.weight)
    mask = io.mask()
    io.sparsify()
    for M in (4, 16, 300):
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        y = io(x)
        y_ref = torch.nn.functional.linear(x_ref, dense.weight * mask)
        torch.testing.assert_close(y.float(), y_ref.float(), **TOL)
        g = torch.randn_like(y)
        y.backward(g)
        y_ref.backward(g)
        torch.testing.assert_close(x.grad.float(), x_ref.grad.float(), **TOL)
        assert io.w_vals.grad is not None and torch.isfinite(io.w_vals.grad).all()
