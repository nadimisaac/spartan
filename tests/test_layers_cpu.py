"""CPU spec for layers/linear.py and layers/mlp.py through the kernels' torch backends.

Mirrors tests/gpu/test_linear_equivalence.py (same CFG, same checks) so the layer
logic is verified here; the GPU run then only adds the Triton kernels.
"""

import pytest
import torch

from spartan.layers.linear import BlockSparseLinear, build_linear
from spartan.layers.masks import generate_block_layout, layout_from_scores, layout_to_mask
from spartan.layers.mlp import SwiGLUMLP

CFG = dict(block_size=16, sparsity=0.5, seed=11)
K, N, M = 128, 64, 24
TOL = dict(rtol=1e-4, atol=1e-4)


def _build_all():
    dense = build_linear("dense", K, N)
    others = {
        impl: build_linear(impl, K, N, backend="torch", **CFG)
        for impl in ("triton_dense", "masked", "io_aware")
    }
    with torch.no_grad():
        for m in others.values():
            m.weight.copy_(dense.weight)
    return dense, others


def _mask():
    return layout_to_mask(generate_block_layout(N, K, CFG["block_size"], CFG["sparsity"], CFG["seed"]), CFG["block_size"])


def test_triton_dense_matches_dense_forward_and_grads():
    dense, others = _build_all()
    x = torch.randn((3, M, K), requires_grad=True)
    y = others["triton_dense"](x)
    torch.testing.assert_close(y, dense(x), **TOL)
    y.sum().backward()
    x_ref = x.detach().clone().requires_grad_(True)
    dense(x_ref).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, **TOL)
    torch.testing.assert_close(others["triton_dense"].weight.grad, dense.weight.grad, **TOL)


def test_masked_and_io_aware_match_masked_reference():
    dense, others = _build_all()
    x = torch.randn((M, K))
    ref = torch.nn.functional.linear(x, dense.weight * _mask())
    torch.testing.assert_close(others["masked"](x), ref, **TOL)
    io = others["io_aware"]
    torch.testing.assert_close(io(x), ref, **TOL)  # pre-sparsify
    io.sparsify()
    assert not hasattr(io, "weight") and io.w_vals.shape[1] == int(io.layout.sum())
    torch.testing.assert_close(io(x), ref, **TOL)  # post-sparsify
    torch.testing.assert_close(io.dense_weight(), dense.weight * _mask(), **TOL)


def test_input_and_weight_grads_agree():
    dense, others = _build_all()
    mask = _mask()
    x_ref = torch.randn((M, K), requires_grad=True)
    w_ref = (dense.weight * mask).detach().requires_grad_(True)
    torch.nn.functional.linear(x_ref, w_ref).sum().backward()
    for impl in ("masked", "io_aware"):
        x = x_ref.detach().clone().requires_grad_(True)
        mod = others[impl]
        if impl == "io_aware":
            mod.sparsify()
        mod(x).sum().backward()
        torch.testing.assert_close(x.grad, x_ref.grad, **TOL)
        if impl == "masked":
            torch.testing.assert_close(mod.weight.grad, w_ref.grad * mask, **TOL)
        else:
            from spartan.layers.linear import decompress_weight

            torch.testing.assert_close(
                decompress_weight(mod.w_vals.grad, mod.layout, mod.block_size), w_ref.grad * mask, **TOL
            )


def test_io_aware_checkpoint_round_trip_and_mismatch():
    a = build_linear("io_aware", K, N, backend="torch", **CFG)
    a.sparsify()
    x = torch.randn((M, K))
    ref = a(x)
    sd = a.state_dict()
    assert "w_vals" in sd and "weight" not in sd and sd["_extra_state"]["sparsified"] is True

    b = build_linear("io_aware", K, N, backend="torch", **CFG)
    b.load_state_dict(sd)
    assert b.sparsified
    torch.testing.assert_close(b(x), ref, rtol=0.0, atol=0.0)

    bad = build_linear("io_aware", K, N, backend="torch", block_size=16, sparsity=0.2, seed=11)
    with pytest.raises(ValueError, match="sparsity"):
        bad.load_state_dict(sd)
    bad_seed = build_linear("io_aware", K, N, backend="torch", block_size=16, sparsity=0.5, seed=12)
    with pytest.raises(ValueError, match="seed"):
        bad_seed.load_state_dict(sd)


def test_unsparsified_checkpoint_round_trips_too():
    a = build_linear("io_aware", K, N, backend="torch", **CFG)
    b = build_linear("io_aware", K, N, backend="torch", **CFG)
    b.load_state_dict(a.state_dict())
    assert not b.sparsified
    x = torch.randn((M, K))
    torch.testing.assert_close(b(x), a(x), rtol=0.0, atol=0.0)


def test_custom_layout_survives_checkpoint():
    a = build_linear("io_aware", K, N, backend="torch", **CFG)
    scores = torch.rand(N // 16, K // 16)
    a.set_layout(layout_from_scores(scores, 0.75), kind="magnitude")
    a.sparsify()
    assert a.w_vals.shape[1] == round(0.25 * scores.numel())
    b = build_linear("io_aware", K, N, backend="torch", **CFG)
    b.load_state_dict(a.state_dict())
    assert b.layout_kind == "magnitude" and torch.equal(a.layout, b.layout)
    x = torch.randn((M, K))
    torch.testing.assert_close(b(x), a(x), rtol=0.0, atol=0.0)
    with pytest.raises(RuntimeError):
        a.set_layout(a.layout)  # too late: already sparsified


def test_sparsify_rejects_empty_layout():
    a = BlockSparseLinear(K, N, block_size=16, sparsity=1.0, seed=0, backend="torch")
    with pytest.raises(ValueError):
        a.sparsify()


def test_swiglu_mlp_shapes_shared_layout_and_hf_names():
    hidden, inter = 64, 96
    mlp = SwiGLUMLP(hidden, inter, "io_aware", block_size=16, sparsity=0.5, seed=3, backend="torch")
    assert torch.equal(mlp.gate_proj.layout, mlp.up_proj.layout)
    assert mlp.down_proj.layout.shape == (hidden // 16, inter // 16)
    for name in ("gate_proj", "up_proj", "down_proj", "act_fn"):
        assert hasattr(mlp, name)
    x = torch.randn((2, 5, hidden))
    ref = mlp(x)
    mlp.sparsify()
    torch.testing.assert_close(mlp(x), ref, **TOL)
    assert mlp(x).shape == (2, 5, hidden)

    indep = SwiGLUMLP(hidden, inter, "io_aware", block_size=16, sparsity=0.5, seed=3,
                      shared_gate_up=False, backend="torch")
    assert not torch.equal(indep.gate_proj.layout, indep.up_proj.layout)

    dense = SwiGLUMLP(hidden, inter, "dense")
    assert isinstance(dense.gate_proj, torch.nn.Linear)
    dense.sparsify()  # no-op for dense impls


@pytest.mark.parametrize("pair", [True, False])
def test_swiglu_mlp_fused_gate_up_on_the_torch_backend(pair, monkeypatch):
    """Under no_grad the MLP takes blocksparse_v2.fused_gate_up (the torch emulation
    here): at any row count by default, and only up to 16 rows with the pair switched
    off (the behaviour before 2026-11-12). Same numbers as with autograd on either way."""
    from spartan.kernels import blocksparse_v2 as v2

    monkeypatch.setattr(v2, "PAIR_GATE_UP", pair)

    hidden, inter = 64, 96
    mlp = SwiGLUMLP(hidden, inter, "io_aware", block_size=16, sparsity=0.5, seed=3, backend="torch")
    mlp.sparsify()
    calls = []
    original = v2.fused_gate_up

    def counting(*a, **k):
        calls.append(a[0].shape[0])
        return original(*a, **k)

    v2.fused_gate_up = counting
    try:
        for rows in (3, 16, 17):
            x = torch.randn((1, rows, hidden))
            ref = mlp(x)  # autograd on: the differentiable pair, or the three ops
            with torch.no_grad():
                y = mlp(x)
            torch.testing.assert_close(y, ref, **TOL)
    finally:
        v2.fused_gate_up = original
    assert calls == ([3, 16, 17] if pair else [3, 16]), calls


# -- the gate/up pair for training (blocksparse_v2.swiglu_gate_up), torch backend -----------


def _paired_mlp(seed=3):
    hidden, inter = 64, 96
    mlp = SwiGLUMLP(hidden, inter, "io_aware", block_size=16, sparsity=0.5, seed=seed, backend="torch")
    mlp.sparsify()
    return mlp, hidden


def test_gate_up_pair_matches_the_three_ops_forward_and_backward(monkeypatch):
    """With the pair switched on, a training forward goes through one differentiable
    launch (swiglu_gate_up) and gives the same output and the same gradients for the
    input and all three weight stores as the three separate ops."""
    from spartan.kernels import blocksparse_v2 as v2

    mlp, hidden = _paired_mlp()
    params = [mlp.gate_proj.w_vals, mlp.up_proj.w_vals, mlp.down_proj.w_vals]
    original = v2.swiglu_gate_up
    for rows in (5, 40):
        x = torch.randn((2, rows, hidden), requires_grad=True)
        d_out = torch.randn((2, rows, hidden))

        monkeypatch.setattr(v2, "PAIR_GATE_UP", False)
        ref = mlp(x)
        ref_grads = torch.autograd.grad(ref, [x, *params], d_out)

        calls = []
        monkeypatch.setattr(v2, "PAIR_GATE_UP", True)
        monkeypatch.setattr(v2, "PAIR_SUM", rows == 5)  # both forms of the input gradient
        monkeypatch.setattr(v2, "swiglu_gate_up", lambda *a: calls.append(a[0].shape[0]) or original(*a))
        out = mlp(x)
        grads = torch.autograd.grad(out, [x, *params], d_out)
        assert calls == [2 * rows]
        torch.testing.assert_close(out, ref, **TOL)
        for got, want in zip(grads, ref_grads):
            torch.testing.assert_close(got, want, **TOL)


def test_gate_up_pair_serves_inference_at_any_row_count_and_frozen_inputs(monkeypatch):
    """Switched on, the fused launch is no longer limited to 16 rows under no_grad, and
    the differentiable pair skips the gradients nobody asked for."""
    from spartan.kernels import blocksparse_v2 as v2

    mlp, hidden = _paired_mlp(seed=5)
    x = torch.randn((1, 40, hidden))
    monkeypatch.setattr(v2, "PAIR_GATE_UP", False)
    ref = mlp(x)
    monkeypatch.setattr(v2, "PAIR_GATE_UP", True)
    with torch.no_grad():
        torch.testing.assert_close(mlp(x), ref, **TOL)
    # x does not require grad: only the weight gradients are computed
    out = mlp(x)
    (d_gate,) = torch.autograd.grad(out.sum(), [mlp.gate_proj.w_vals])
    monkeypatch.setattr(v2, "PAIR_GATE_UP", False)
    (d_gate_ref,) = torch.autograd.grad(mlp(x).sum(), [mlp.gate_proj.w_vals])
    torch.testing.assert_close(d_gate, d_gate_ref, **TOL)


def test_gate_up_pair_is_not_taken_for_independent_layouts(monkeypatch):
    from spartan.kernels import blocksparse_v2 as v2

    mlp = SwiGLUMLP(64, 96, "io_aware", block_size=16, sparsity=0.5, seed=3, shared_gate_up=False,
                    backend="torch")
    mlp.sparsify()
    monkeypatch.setattr(v2, "PAIR_GATE_UP", True)
    monkeypatch.setattr(v2, "swiglu_gate_up", lambda *a: pytest.fail("pair taken on two layouts"))
    monkeypatch.setattr(v2, "fused_gate_up", lambda *a, **k: pytest.fail("fused taken on two layouts"))
    x = torch.randn((1, 20, 64), requires_grad=True)
    mlp(x).sum().backward()
    with torch.no_grad():
        mlp(x)
