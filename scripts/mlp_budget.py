"""Where one training step's MLP time goes, component by component.

`train_timing.py` reports one number per step for "time inside the MLPs". That
bucket is nine matrix products per MLP (forward, input gradient and weight
gradient for each of gate, up and down) plus the SiLU-and-multiply and its
backward. This script times each of those in isolation at the training shape
(M = batch x seq rows), for cuBLAS, the dense Triton kernel and the block-sparse
kernel, so the end-to-end number can be decomposed: which of the nine products
got faster with sparsity, by how much, and what did not move at all.

    uv run python scripts/mlp_budget.py --out results/mlp_budget_h100.csv
    uv run python scripts/mlp_budget.py --device cpu --backend torch --hidden 128 \
        --inter 384 --m 64 --blocks 16 --repeats 2 --warmup 1 --out /tmp/budget.csv

One CSV row per (impl, block, component); the printed summary multiplies out one
MLP (gate and up share a shape, so their products count twice) and all layers.

--reduced-width adds the control that needs no sparse kernel: a dense MLP whose
intermediate width is (1 - sparsity) x the original (whole neurons dropped, rounded to
the smallest block size), its nine cuBLAS products each paired against the full-width
cuBLAS product, and its SiLU-multiply at the reduced width. Rows: impl=dense_reduced and
impl=elementwise_reduced, with the reduced width in the `inter` column.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from spartan.bench.timing import time_calls, time_paired
from spartan.layers.linear import _dense_mm, build_linear

FIELDS = ["gpu", "impl", "block_size", "sparsity", "M", "hidden", "inter", "dtype", "component",
          "ms", "cublas_ms", "calls_per_mlp"]
# (component, how many times it runs per MLP per training step)
PRODUCTS = [("gate_up_forward", 2), ("gate_up_input_grad", 2), ("gate_up_weight_grad", 2),
            ("down_forward", 1), ("down_input_grad", 1), ("down_weight_grad", 1)]
ELEMENTWISE = [("activation_forward", 1), ("activation_backward", 1)]


def _time(fn, warmup: int, repeats: int, cuda: bool, ref=None) -> tuple[float, float]:
    """(median ms of fn, median ms of ref). On GPU the two are timed call by call in
    alternation so they see the same clock state; without a ref the second value is 0."""
    if cuda and ref is not None:
        return time_paired(fn, ref, min(repeats, 20))
    if cuda:
        return time_calls(fn, repeats), 0.0
    if ref is not None:
        return _time(fn, warmup, repeats, cuda)[0], _time(ref, warmup, repeats, cuda)[0]
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), 0.0


def _dense_products(x, w, dy, mm):
    """The three products of y = x @ w^T through a dense matmul `mm(a, b)`."""
    return {
        "forward": lambda: mm(x, w.t()),
        "input_grad": lambda: mm(dy, w),
        "weight_grad": lambda: mm(dy.t(), x),
    }


def _sparse_products(x, dy, layer):
    """The same three products through the io_aware layer's kernel object."""
    a = x.view(1, 1, *x.shape)
    dc = dy.view(1, 1, *dy.shape)
    mm, vals = layer._mm, layer.w_vals.detach()
    return {
        "forward": lambda: mm._forward(a, vals),
        "input_grad": lambda: mm._grad_a(a, vals, dc),
        "weight_grad": lambda: mm._grad_b(a, vals, dc),
    }


def _elementwise(g, u, dh, warmup: int, repeats: int, cuda: bool) -> tuple[float, float]:
    """(forward ms, backward ms) of SiLU(gate) * up.

    The backward is written out with the kernels autograd runs for it (the multiply
    for the gate branch, silu_backward, the multiply for the up branch), so that on
    GPU it can be replayed from a captured graph like everything else here.
    torch.autograd.grad cannot be captured, and timed call by call it is bound by its
    Python launches on a fast GPU: 0.31 ms on one H100 pod, 0.85 ms on another whose
    CPU was slower, for the same 0.2 ms of kernels.
    """
    s = F.silu(g)
    fwd = lambda: F.silu(g) * u
    bwd = lambda: (torch.ops.aten.silu_backward(dh * u, g), dh * s)
    if cuda:
        b, f = time_paired(bwd, fwd, min(repeats, 20))
        return f, b
    return _time(fwd, warmup, repeats, cuda)[0], _time(bwd, warmup, repeats, cuda)[0]


def reduced_width(inter: int, sparsity: float, group: int) -> int:
    """Intermediate width of the dropped-neuron control: (1 - sparsity) x inter in whole
    groups of `group` neurons, at least one group (the count models/patch.narrow_mlps_ keeps)."""
    return max(1, round((1.0 - sparsity) * (inter // group))) * group


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=6144)
    p.add_argument("--m", type=int, default=8192, help="rows = batch x seq (train_timing: 4 x 2048)")
    p.add_argument("--layers", type=int, default=28)
    p.add_argument("--blocks", type=int, nargs="+", default=[64, 128])
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="triton", choices=["triton", "torch"])
    p.add_argument("--out", default="results/mlp_budget.csv")
    p.add_argument("--reduced-width", action="store_true",
                   help="also time a dense MLP of intermediate width (1 - sparsity) x inter on "
                        "cuBLAS, paired against the full-width products (the dropped-neuron control)")
    p.add_argument("--elementwise-only", action="store_true",
                   help="re-time only the SiLU-multiply rows of an existing --out CSV, "
                        "taking M, hidden and inter from its rows")
    args = p.parse_args()

    cuda = args.device == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    torch.manual_seed(args.seed)
    M, H, N_INTER = args.m, args.hidden, args.inter
    dev = args.device

    if args.elementwise_only:
        path = Path(args.out)
        with path.open() as f:
            old = list(csv.DictReader(f))
        if old[0]["gpu"] != gpu:
            raise SystemExit(f"{path} was measured on {old[0]['gpu']}, this is {gpu}")
        M, N_INTER = int(old[0]["M"]), int(old[0]["inter"])
        g, u, dh = (torch.randn(M, N_INTER, device=dev, dtype=dtype) for _ in range(3))
        fwd, bwd = _elementwise(g, u, dh, args.warmup, args.repeats, cuda)
        new = {"activation_forward": fwd, "activation_backward": bwd}
        for r in old:
            if r["impl"] == "elementwise":
                print(f"{path.name}  {r['component']}  {float(r['ms']):.3f} -> {new[r['component']]:.3f} ms")
                r["ms"] = r["cublas_ms"] = new[r["component"]]
        _write(path, old)
        return

    x = torch.randn(M, H, device=dev, dtype=dtype)        # MLP input
    h = torch.randn(M, N_INTER, device=dev, dtype=dtype)        # gate/up output, down input
    dh = torch.randn(M, N_INTER, device=dev, dtype=dtype)       # gradient at gate/up output
    dy = torch.randn(M, H, device=dev, dtype=dtype)       # gradient at down output
    w_gu = torch.randn(N_INTER, H, device=dev, dtype=dtype) * 0.02
    w_dn = torch.randn(H, N_INTER, device=dev, dtype=dtype) * 0.02

    rows: list[dict] = []

    def record(impl, block, sparsity, component, timed, calls, inter=None):
        ms, cublas_ms = timed
        rows.append(dict(gpu=gpu, impl=impl, block_size=block, sparsity=sparsity, M=M, hidden=H,
                         inter=inter or N_INTER, dtype=str(dtype).replace("torch.", ""), component=component,
                         ms=ms, cublas_ms=cublas_ms or ms, calls_per_mlp=calls))

    cublas = {"gate_up": _dense_products(x, w_gu, dh, lambda a, b: a @ b),
              "down": _dense_products(h, w_dn, dy, lambda a, b: a @ b)}

    def run_products(impl, block, sparsity, gate_up, down, inter=None):
        # Every product is timed in alternation with the full-width cuBLAS product.
        for shape, fns in (("gate_up", gate_up), ("down", down)):
            for kind, fn in fns.items():
                name = f"{shape}_{kind}"
                calls = dict(PRODUCTS)[name]
                ref = None if impl == "cublas" else cublas[shape][kind]
                record(impl, block, sparsity, name, _time(fn, args.warmup, args.repeats, cuda, ref),
                       calls, inter)

    # cuBLAS and the dense Triton kernel: no sparsity, the two dense baselines.
    run_products("cublas", 0, 0.0, cublas["gate_up"], cublas["down"])
    if args.backend == "triton":
        run_products("triton_dense", 0, 0.0,
                     _dense_products(x, w_gu, dh, lambda a, b: _dense_mm(a, b, "triton")),
                     _dense_products(h, w_dn, dy, lambda a, b: _dense_mm(a, b, "triton")))

    # The block-sparse kernel, through the same layer object training uses.
    for bs in args.blocks:
        layers = []
        for fin, fout in ((H, N_INTER), (N_INTER, H)):
            layer = build_linear("io_aware", fin, fout, block_size=bs, sparsity=args.sparsity,
                                 seed=args.seed, device=dev, dtype=dtype, kernel="v2",
                                 backend=args.backend)
            layer.sparsify()
            layers.append(layer)
        run_products("io_aware_v2", bs, args.sparsity,
                     _sparse_products(x, dh, layers[0]), _sparse_products(h, dy, layers[1]))

    # SiLU(gate) * up and its backward: dense activations, untouched by weight sparsity.
    g = torch.randn(M, N_INTER, device=dev, dtype=dtype)
    u = torch.randn(M, N_INTER, device=dev, dtype=dtype)
    fwd, bwd = _elementwise(g, u, dh, args.warmup, args.repeats, cuda)
    record("elementwise", 0, 0.0, "activation_forward", (fwd, 0.0), 1)
    record("elementwise", 0, 0.0, "activation_backward", (bwd, 0.0), 1)

    # The dropped-neuron control: the same nine products of a dense MLP with fewer
    # intermediate neurons, on cuBLAS, and its SiLU-multiply at that width.
    reduced = reduced_width(N_INTER, args.sparsity, min(args.blocks)) if args.reduced_width else 0
    if reduced:
        mm = lambda a, b: a @ b
        run_products("dense_reduced", 0, args.sparsity,
                     _dense_products(x, w_gu[:reduced].contiguous(), dh[:, :reduced].contiguous(), mm),
                     _dense_products(h[:, :reduced].contiguous(), w_dn[:, :reduced].contiguous(), dy, mm),
                     inter=reduced)
        rf, rb = _elementwise(g[:, :reduced].contiguous(), u[:, :reduced].contiguous(),
                              dh[:, :reduced].contiguous(), args.warmup, args.repeats, cuda)
        record("elementwise_reduced", 0, args.sparsity, "activation_forward", (rf, fwd), 1, reduced)
        record("elementwise_reduced", 0, args.sparsity, "activation_backward", (rb, bwd), 1, reduced)

    _write(Path(args.out), rows)

    # Summary: one MLP, then all layers, per implementation. Ratios use the cuBLAS time
    # measured in the same alternation as the product, not the standalone cuBLAS rows.
    elem = sum(r["ms"] * r["calls_per_mlp"] for r in rows if r["impl"] == "elementwise")
    elem_reduced = sum(r["ms"] * r["calls_per_mlp"] for r in rows if r["impl"] == "elementwise_reduced")
    print(f"{gpu}  M={M}  hidden={H}  inter={N_INTER}  layers={args.layers}  elementwise {elem:.3f} ms per MLP")
    for impl, bs in sorted({(r["impl"], r["block_size"]) for r in rows
                            if not r["impl"].startswith("elementwise")},
                           key=lambda t: (t[0] != "cublas", t[0], t[1])):
        mine = [r for r in rows if r["impl"] == impl and r["block_size"] == bs]
        prod = sum(r["ms"] * r["calls_per_mlp"] for r in mine)
        ref = sum(r["cublas_ms"] * r["calls_per_mlp"] for r in mine)
        label = impl if not bs else f"{impl} block {bs} sparsity {args.sparsity}"
        mine_elem = elem
        if impl == "dense_reduced":
            label = f"dense_reduced, intermediate width {reduced} of {N_INTER} (sparsity {args.sparsity})"
            mine_elem = elem_reduced
        print(f"\n{label}")
        for r in mine:
            print(f"  {r['component']:22s} {r['ms']:7.3f} ms x{r['calls_per_mlp']}   "
                  f"{r['ms'] / r['cublas_ms']:5.2f}x cuBLAS ({r['cublas_ms']:.3f} ms)")
        print(f"  products per MLP {prod:7.3f} ms = {prod / ref:.3f}x cuBLAS; with elementwise "
              f"{prod + mine_elem:7.3f} ms = {(prod + mine_elem) / (ref + elem):.3f}x; "
              f"all layers {(prod + mine_elem) * args.layers:7.1f} ms")


if __name__ == "__main__":
    main()
