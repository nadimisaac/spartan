"""Executable spec for the four linear implementations (design principle #4:
all four must agree numerically given the same weights and mask). The same checks
run on CPU through the torch backends in tests/test_layers_cpu.py; here the Triton
kernels are in the loop. Parametrized over the three block-sparse kernels.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

CFG = dict(block_size=64, sparsity=0.5, seed=11)
K, N, M = 512, 256, 128


def _build_all(kernel="v2"):
    from spartan.layers.linear import build_linear

    dense = build_linear("dense", K, N, device="cuda", dtype=torch.float16)
    others = {
        impl: build_linear(impl, K, N, device="cuda", dtype=torch.float16, kernel=kernel, **CFG)
        for impl in ("triton_dense", "masked", "io_aware")
    }
    with torch.no_grad():
        for m in others.values():
            m.weight.copy_(dense.weight)
    return dense, others


def _mask_like(module):
    from spartan.layers.masks import generate_block_layout, layout_to_mask

    layout = generate_block_layout(N, K, CFG["block_size"], CFG["sparsity"], CFG["seed"])
    return layout_to_mask(layout, CFG["block_size"]).to("cuda", torch.float16)


def test_triton_dense_matches_dense():
    dense, others = _build_all()
    x = torch.randn((M, K), device="cuda", dtype=torch.float16)
    torch.testing.assert_close(
        others["triton_dense"](x).float(), dense(x).float(), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize("kernel", ["v2", "tillet", "cuda"])
def test_masked_and_io_aware_match_masked_reference(kernel):
    dense, others = _build_all(kernel)
    x = torch.randn((M, K), device="cuda", dtype=torch.float16)
    ref = torch.nn.functional.linear(x, dense.weight * _mask_like(others["masked"])).float()

    torch.testing.assert_close(others["masked"](x).float(), ref, rtol=2e-2, atol=2e-2)

    io = others["io_aware"]
    torch.testing.assert_close(io(x).float(), ref, rtol=2e-2, atol=2e-2)  # pre-sparsify
    io.sparsify()
    torch.testing.assert_close(io(x).float(), ref, rtol=2e-2, atol=2e-2)  # post-sparsify


@pytest.mark.parametrize("kernel", ["v2", "tillet", "cuda"])
def test_input_grads_agree(kernel):
    dense, others = _build_all(kernel)
    mask = _mask_like(others["masked"])

    x_ref = torch.randn((M, K), device="cuda", dtype=torch.float16, requires_grad=True)
    torch.nn.functional.linear(x_ref, dense.weight * mask).sum().backward()

    for impl in ("masked", "io_aware"):
        x = x_ref.detach().clone().requires_grad_(True)
        mod = others[impl]
        if impl == "io_aware":
            mod.sparsify()
        mod(x).sum().backward()
        torch.testing.assert_close(x.grad.float(), x_ref.grad.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("kernel", ["v2", "tillet", "cuda"])
def test_io_aware_checkpoint_round_trip(kernel):
    from spartan.layers.linear import build_linear

    a = build_linear("io_aware", K, N, device="cuda", dtype=torch.float16, kernel=kernel, **CFG)
    a.sparsify()
    x = torch.randn((M, K), device="cuda", dtype=torch.float16)
    ref = a(x)

    b = build_linear("io_aware", K, N, device="cuda", dtype=torch.float16, kernel=kernel, **CFG)
    b.load_state_dict(a.state_dict())
    torch.testing.assert_close(b(x).float(), ref.float(), rtol=0.0, atol=0.0)

    # Mismatched sparsity config must refuse the checkpoint, loudly (the checkpoint bug).
    bad = build_linear(
        "io_aware", K, N, device="cuda", dtype=torch.float16,
        block_size=CFG["block_size"], sparsity=0.2, seed=CFG["seed"],
    )
    with pytest.raises(Exception):
        bad.load_state_dict(a.state_dict())
