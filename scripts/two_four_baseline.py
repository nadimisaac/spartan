"""NVIDIA's 2:4 semi-structured product on the MLP's shapes, next to cuBLAS and the
block-sparse kernel at the same 50% sparsity.

2:4 keeps two of every four consecutive weights. NVIDIA ships the kernel
(cuSPARSELt) and PyTorch exposes it as `torch.sparse.SparseSemiStructuredTensor`:
the compressed weight is half the values plus a small mask, the pattern is regular,
so there is no block index and no tile cap. It is fixed at 50%. This script answers
one question for the report: at 50%, does the library kernel match or beat
`blocksparse_v2` on this model's products?

Two regimes, the same ones as `mlp_budget.py` and `kernel_probe.py`:

  train   M = 8192 rows. Forward and input gradient through cuSPARSELt (the weight
          is pruned 2:4 along rows and along columns, so the transposed product has
          a compressed form too, which is PyTorch's own recipe for 2:4 training);
          the weight gradient has no 2:4 form and is charged at its cuBLAS time.
  decode  M <= 64 rows, forward only, rotating through weight copies so that no call
          finds its weight in L2.

Every product is timed in alternation with the cuBLAS product of the same shape, by
replayed CUDA graphs ("graph": the kernels alone) and by direct Python calls
("direct": what a caller pays, launch included).

    uv run python scripts/two_four_baseline.py --check
    uv run python scripts/two_four_baseline.py --regime train --out results/two_four_train_a100.csv
    uv run python scripts/two_four_baseline.py --regime decode --hidden 4096 --inter 12288 \
        --out results/two_four_decode_8b_a100.csv
"""

from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.sparse import to_sparse_semi_structured

from spartan.bench.timing import time_calls, time_direct_paired, time_graph_paired
from spartan.layers.linear import build_linear

FIELDS = ["gpu", "regime", "shape", "product", "M", "K", "N", "dtype", "impl", "block_size",
          "sparsity", "method", "ms", "cublas_ms", "x_cublas", "weight_bytes", "alg_id", "error"]
N_COPIES = 8  # decode: 8 x 100 MB of dense weight per 8B product, far past L2


def two_four_pattern(w: torch.Tensor) -> torch.Tensor:
    """w with a checkerboard zeroed: two of four kept along every row and every column.
    The kernel's time does not depend on which two of four are kept."""
    n, k = w.shape
    i = torch.arange(n, device=w.device).view(n, 1)
    j = torch.arange(k, device=w.device).view(1, k)
    return w * ((i + j) % 2 == 0)


def compress(pruned: torch.Tensor, x_like: torch.Tensor, search: bool):
    """The cuSPARSELt tensor of `pruned`, with the library's own algorithm search run
    against a dense operand shaped like the one the product will see."""
    s = to_sparse_semi_structured(pruned)
    if search:
        s.alg_id_cusparselt = int(torch._cslt_sparse_mm_search(s.packed, pad_rows(x_like).t()))
    return s


def two_four_call(s, x):
    """y = x @ w^T through cuSPARSELt, x (M, K), w (N, K) compressed, y (M, N).
    This is what F.linear(x, s) reaches after its Python dispatch."""
    return s._mm(x, should_transpose_dense=True)


def pad_rows(x: torch.Tensor) -> torch.Tensor:
    """x with its row count rounded up to cuSPARSELt's minimum multiple for 16-bit
    dtypes (8). PyTorch's wrapper does this inside every call (a pad before and a copy
    after); doing it once outside the timed call leaves the library kernel alone, at
    up to 7 rows more than asked for, which is the favourable case for the library."""
    return F.pad(x, (0, 0, 0, (-x.shape[0]) % 8))


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def timed(fns, ref_fns, repeats: int, methods: list[str]) -> list[tuple[str, float, float, str]]:
    out = []
    for method in methods:
        try:
            if method == "graph":
                ms, ref = time_graph_paired(fns, ref_fns, repeats)
            else:
                ms, ref = time_direct_paired(fns, ref_fns, repeats)
            out.append((method, ms, ref, ""))
        except Exception as exc:  # noqa: BLE001 - a benchmark records the failure and moves on
            out.append((method, float("nan"), float("nan"), f"{type(exc).__name__}: {exc}"[:160]))
    return out


def check(args, dev, dtype) -> None:
    """Availability, values against the masked dense product, the algorithm search,
    compressed size, and last (it can poison the process) CUDA-graph capture."""
    print("torch", torch.__version__, "| cuSPARSELt available:", torch.backends.cusparselt.is_available(),
          "| version:", torch.backends.cusparselt.version(), "|", torch.cuda.get_device_name(0))
    H, inter = args.hidden, args.inter
    for M in (8192, 1):
        x = pad_rows(torch.randn(M, H, device=dev, dtype=dtype))
        dh = pad_rows(torch.randn(M, inter, device=dev, dtype=dtype))
        pruned = two_four_pattern(torch.randn(inter, H, device=dev, dtype=dtype) * 0.02)
        s = compress(pruned, x, search=True)
        st = compress(pruned.t().contiguous(), dh, search=True)
        y = two_four_call(s, x)
        dx = two_four_call(st, dh)
        print(f"M={M}: forward {tuple(y.shape)} contiguous={y.is_contiguous()} "
              f"rel err {rel_err(y, x @ pruned.t()):.2e} alg {s.alg_id_cusparselt} | "
              f"input grad {tuple(dx.shape)} rel err {rel_err(dx, dh @ pruned):.2e} alg {st.alg_id_cusparselt} | "
              f"F.linear rel err {rel_err(F.linear(x, s), x @ pruned.t()):.2e} | "
              f"compressed {s.packed.numel() * s.packed.element_size() / 1e6:.1f} MB "
              f"of {pruned.numel() * 2 / 1e6:.1f} MB dense")
        x1 = x[:M]
        for label, fn, ref in (("forward, padded once", lambda: two_four_call(s, x), lambda: x1 @ pruned.t()),
                               ("forward, F.linear", lambda: F.linear(x1, s), lambda: x1 @ pruned.t())):
            ms, ref_ms = time_direct_paired([fn], [ref], args.repeats)
            print(f"  direct  {label}: {ms:.4f} ms, cuBLAS {ref_ms:.4f} ms, {ms / ref_ms:.3f}x")
    x = torch.randn(8192, H, device=dev, dtype=dtype)
    try:
        ms, ref_ms = time_graph_paired([lambda: two_four_call(s, x)] * 4, [lambda: x @ pruned.t()] * 4, args.repeats)
        print(f"CAPTURE_OK  graph forward M=8192: {ms:.4f} ms, cuBLAS {ref_ms:.4f} ms, {ms / ref_ms:.3f}x")
    except Exception as exc:  # noqa: BLE001
        print("CAPTURE_FAILED", type(exc).__name__, str(exc)[:300])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--regime", choices=["train", "decode"])
    p.add_argument("--check", action="store_true", help="print what the library supports here and exit")
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=6144)
    p.add_argument("--m", type=int, nargs="+")
    p.add_argument("--blocks", type=int, nargs="+", default=[64, 128])
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--methods", nargs="+", default=["graph", "direct"], choices=["graph", "direct"])
    p.add_argument("--no-search", action="store_true", help="keep cuSPARSELt's default algorithm")
    p.add_argument("--alg-sweep", action="store_true",
                   help="time every cuSPARSELt algorithm id on each product instead of trusting the "
                        "library's search (which timed one H100 product 1.28x cuBLAS); 2:4 rows only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/two_four_baseline.csv")
    args = p.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning, module="torch.sparse")
    warnings.filterwarnings("ignore", message=".*_cslt_sparse_mm_search is deprecated.*")
    dev, dtype = "cuda", torch.bfloat16
    torch.manual_seed(args.seed)
    if args.check:
        check(args, dev, dtype)
        return
    if not args.regime:
        p.error("--regime or --check is required")

    gpu = torch.cuda.get_device_name(0)
    decode = args.regime == "decode"
    H, inter = args.hidden, args.inter
    rows: list[dict] = []

    def emit(base: dict, impl: str, block: int, weight_bytes: int, alg, results) -> None:
        for method, ms, ref, err in results:
            row = dict(base, impl=impl, block_size=block, sparsity=0.5, method=method, ms=ms,
                       cublas_ms=ref, x_cublas=ms / ref if ref else "", weight_bytes=weight_bytes,
                       alg_id=alg, error=err)
            rows.append(row)
            print(f"{base['shape']:8s} {base['product']:11s} M={base['M']:<5d} {impl:20s} b{block:<4d} "
                  f"{method:6s} {ms:8.4f} ms  cuBLAS {ref:8.4f}  {ms / ref if ref else float('nan'):6.3f}x  {err}",
                  flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.out).open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS)
            wr.writeheader()
            wr.writerows(rows)

    def sweep(base: dict, pruned_w: torch.Tensor, operand: torch.Tensor, ref_fns: list, copies: int) -> None:
        """One row per algorithm id that the library accepts for this product."""
        packed = [to_sparse_semi_structured(pruned_w.clone()) for _ in range(copies)]
        nbytes = packed[0].packed.numel() * packed[0].packed.element_size()
        for alg in range(64):
            for s_ in packed:
                s_.alg_id_cusparselt = alg
            try:
                two_four_call(packed[0], operand)
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001 - past the last id the library knows
                break
            fns = [lambda s_=s_: two_four_call(s_, operand) for s_ in packed]
            emit(base, "two_four_cusparselt", 0, nbytes, alg,
                 timed(fns * (4 // copies or 1), ref_fns, args.repeats, ["graph"]))

    for shape, K, N in (("gate_up", H, inter), ("down", inter, H)):
        w = torch.randn(N, K, device=dev, dtype=dtype) * 0.02
        pruned = two_four_pattern(w)
        if args.alg_sweep:
            for M in args.m or ([1, 64] if decode else [8192]):
                x = torch.randn(M, K, device=dev, dtype=dtype)
                dy = torch.randn(M, N, device=dev, dtype=dtype)
                base = dict(gpu=gpu, regime=args.regime, shape=shape, M=M, K=K, N=N, dtype="bfloat16")
                if decode:
                    dense = [w.clone() for _ in range(N_COPIES)]
                    sweep(dict(base, product="forward"), pruned, pad_rows(x),
                          [lambda v=v: F.linear(x, v) for v in dense], N_COPIES)
                    del dense
                else:
                    sweep(dict(base, product="forward"), pruned, x, [lambda: x @ w.t()] * 4, 1)
                    sweep(dict(base, product="input_grad"), pruned.t().contiguous(), dy, [lambda: dy @ w] * 4, 1)
                torch.cuda.empty_cache()
            continue
        layers = {}
        for bs in args.blocks:
            layer = build_linear("io_aware", K, N, block_size=bs, sparsity=0.5, seed=args.seed,
                                 device=dev, dtype=dtype, kernel="v2", backend="triton")
            layer.sparsify()
            layers[bs] = layer

        for M in args.m or ([1, 4, 16, 32, 64] if decode else [8192]):
            x = torch.randn(M, K, device=dev, dtype=dtype)
            dy = torch.randn(M, N, device=dev, dtype=dtype)
            a, dc = x.view(1, 1, M, K), dy.view(1, 1, M, N)
            base = dict(gpu=gpu, regime=args.regime, shape=shape, M=M, K=K, N=N, dtype="bfloat16")

            if decode:
                dense = [w.clone() for _ in range(N_COPIES)]
                ref_fns = [lambda v=v: F.linear(x, v) for v in dense]
                sparse = [compress(pruned.clone(), x, not args.no_search) for _ in range(N_COPIES)]
                xp = pad_rows(x)
                emit(dict(base, product="forward"), "two_four_cusparselt", 0,
                     sparse[0].packed.numel() * sparse[0].packed.element_size(), sparse[0].alg_id_cusparselt,
                     timed([lambda s=s: two_four_call(s, xp) for s in sparse], ref_fns, args.repeats, args.methods))
                del sparse
                for bs, layer in layers.items():
                    vals = [layer.w_vals.detach().clone() for _ in range(N_COPIES)]
                    emit(dict(base, product="forward"), "io_aware_v2", bs, vals[0].numel() * 2, "",
                         timed([lambda v=v: layer._mm._forward(a, v) for v in vals], ref_fns, args.repeats,
                               args.methods))
                    del vals
                del dense, ref_fns
                torch.cuda.empty_cache()
                continue

            s = compress(pruned, x, not args.no_search)
            st = compress(pruned.t().contiguous(), dy, not args.no_search)
            refs = {"forward": lambda: x @ w.t(), "input_grad": lambda: dy @ w, "weight_grad": lambda: dy.t() @ x}
            nbytes = s.packed.numel() * s.packed.element_size()
            emit(dict(base, product="forward"), "two_four_cusparselt", 0, nbytes, s.alg_id_cusparselt,
                 timed([lambda: two_four_call(s, x)] * 4, [refs["forward"]] * 4, args.repeats, args.methods))
            emit(dict(base, product="input_grad"), "two_four_cusparselt", 0, nbytes, st.alg_id_cusparselt,
                 timed([lambda: two_four_call(st, dy)] * 4, [refs["input_grad"]] * 4, args.repeats, args.methods))
            wg = time_calls(refs["weight_grad"], args.repeats)
            emit(dict(base, product="weight_grad"), "cublas", 0, N * K * 2, "", [("direct", wg, wg, "")])
            for bs, layer in layers.items():
                mm, vals = layer._mm, layer.w_vals.detach()
                ours = {"forward": lambda: mm._forward(a, vals), "input_grad": lambda: mm._grad_a(a, vals, dc),
                        "weight_grad": lambda: mm._grad_b(a, vals, dc)}
                for product, fn in ours.items():
                    emit(dict(base, product=product), "io_aware_v2", bs, vals.numel() * 2, "",
                         timed([fn] * 4, [refs[product]] * 4, args.repeats, args.methods))
        del layers
        torch.cuda.empty_cache()

    # One MLP: gate and up share a shape, so their products count twice.
    print()
    for method in args.methods:
        for impl, bs in sorted({(r["impl"], r["block_size"]) for r in rows if r["impl"] != "cublas"}):
            for M in sorted({r["M"] for r in rows}):
                mine = [r for r in rows if r["impl"] == impl and r["block_size"] == bs and r["M"] == M
                        and r["method"] == method and not r["error"]]
                mine += [r for r in rows if r["impl"] == "cublas" and r["M"] == M and impl == "two_four_cusparselt"]
                if not mine:
                    continue
                weight = lambda r: 2 if r["shape"] == "gate_up" else 1
                t = sum(r["ms"] * weight(r) for r in mine)
                ref = sum(r["cublas_ms"] * weight(r) for r in mine)
                print(f"{method:6s} {impl:20s} b{bs:<4d} M={M:<5d} {len(mine)} products per MLP: "
                      f"{t:8.4f} ms = {t / ref:.3f}x cuBLAS")


if __name__ == "__main__":
    main()
