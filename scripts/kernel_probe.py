"""Time explicit blocksparse_v2 configurations, one product at a time.

The autotuner reports only its winner. This probe launches the un-tuned kernels with
every configuration of a grid (through `blocksparse_v2.CONFIG_OVERRIDE`) and writes
the whole landscape, next to cuBLAS and the autotuner's own pick on the same operands.

Two regimes:

  train   M = batch x seq rows. Products: forward, input_grad, weight_grad for the
          gate/up shape (hidden -> inter) and the down shape (inter -> hidden).
          Timed with CUDA events around single calls.
Every timing follows a warm-up under continuous load (spartan.bench.timing): a GPU
that idled through a compile runs ~24% slow for its first few hundred milliseconds.
  decode  M <= 16 rows, forward only. Timed by replaying a CUDA graph of calls that
          rotate through distinct copies of the weight (> 256 MB in total), so the
          number is GPU time per call with no Python launch cost and no weight
          left in L2 from the previous call: the conditions of a real decode step.

    uv run python scripts/kernel_probe.py --regime train --blocks 64 --out results/probe_train.csv
    uv run python scripts/kernel_probe.py --regime decode --hidden 4096 --inter 12288 \
        --m 1 16 --dxs-grid "TILE_N=16,32,64;TILE_K=32,64,128;num_stages=2,3,4,6"

Grids are "KEY=v1,v2;KEY=v1" strings over the kernel's constexprs plus num_warps and
num_stages; unspecified keys take the regime's default list below.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import statistics
from pathlib import Path

import torch

from spartan.bench.timing import time_graph_paired, time_paired
from spartan.kernels import blocksparse_v2 as v2
from spartan.layers.linear import build_linear

FIELDS = ["gpu", "regime", "product", "shape", "M", "K", "N", "block_size", "sparsity", "mode",
          "config", "ms", "cublas_ms", "x_cublas", "gbps", "tflops", "error"]

DXS_DEFAULT = {
    "train": {"TILE_M": [64, 128, 256], "TILE_N": [32, 64, 128], "TILE_K": [32, 64, 128],
              "GROUP_M": [8], "SPLIT_K": [1], "num_warps": [4, 8], "num_stages": [3, 4]},
    "decode": {"TILE_M": [16], "TILE_N": [16, 32, 64, 128], "TILE_K": [32, 64, 128],
               "GROUP_M": [8], "SPLIT_K": [1, 4, 16], "num_warps": [4], "num_stages": [3, 4]},
}
SDD_BLOCKS_DEFAULT = {"TILE_M": [32, 64, 128], "TILE_I": [32, 64, 128], "NB": [1, 2, 4],
                      "num_warps": [4, 8], "num_stages": [3, 4]}
SDD_DEFAULT = {"TILE_M": [32, 64, 128], "TILE_I": [32, 64, 128], "TILE_J": [64, 128, 256],
               "J_FAST": [0], "CHUNK_ROWS": [0], "num_warps": [4, 8], "num_stages": [3, 4]}


def parse_grid(text: str | None, default: dict) -> dict:
    grid = {k: list(v) for k, v in default.items()}
    if text:
        for item in text.split(";"):
            if item.strip():
                key, vals = item.split("=")
                grid[key.strip()] = [int(v) for v in vals.split(",")]
    return grid


def expand(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


MAX_PER_THREAD = 128  # fp32 accumulator elements per thread before registers spill


def dxs_ok(cfg: dict, block: int, decode: bool, atomic: bool) -> bool:
    if cfg["TILE_N"] > block:
        return False
    if cfg.get("SCALAR_INDEX") and block % cfg["TILE_K"]:
        return False  # the kernel would fall back to the vector-index form: a duplicate
    per_thread = cfg["TILE_M"] * cfg["TILE_N"] // (32 * cfg["num_warps"])
    if per_thread > MAX_PER_THREAD:
        return False
    if decode:
        return atomic or cfg["SPLIT_K"] == 1
    return cfg["SPLIT_K"] == 1 and per_thread >= 8


def sdd_ok(cfg: dict, block: int) -> bool:
    if cfg["TILE_I"] > block:
        return False
    if "NB" in cfg:
        return cfg["NB"] * cfg["TILE_I"] * block // (32 * cfg["num_warps"]) <= 128
    per_thread = cfg["TILE_I"] * cfg["TILE_J"] // (32 * cfg["num_warps"])
    return 8 <= per_thread <= 128


def cfg_str(cfg: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in cfg.items())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--regime", choices=["train", "decode"], required=True)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=6144)
    p.add_argument("--m", type=int, nargs="+", default=None)
    p.add_argument("--blocks", type=int, nargs="+", default=[64, 128])
    p.add_argument("--sparsity", type=float, nargs="+", default=[0.5])
    p.add_argument("--shapes", nargs="+", default=["gate_up", "down"])
    p.add_argument("--products", nargs="+", default=None)
    p.add_argument("--decode-modes", nargs="+", default=["direct", "atomic"])
    p.add_argument("--dxs-grid", default=None)
    p.add_argument("--sdd-grid", default=None)
    p.add_argument("--sdd-form", choices=["gather", "blocks"], default="gather")
    p.add_argument("--autotuned-only", action="store_true",
                   help="time only the autotuner's pick (for sweeps over M, sparsity or shape)")
    p.add_argument("--max-per-thread", type=int, default=128,
                   help="skip forward configs with more accumulator elements per thread than this")
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--top", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/kernel_probe.csv")
    args = p.parse_args()

    global MAX_PER_THREAD
    MAX_PER_THREAD = args.max_per_thread
    decode = args.regime == "decode"
    ms_list = args.m or ([1, 16] if decode else [8192])
    products = args.products or (["forward"] if decode else ["forward", "input_grad", "weight_grad"])
    dev, dtype = "cuda", torch.bfloat16
    gpu = torch.cuda.get_device_name(0)
    torch.manual_seed(args.seed)
    dxs_grid = parse_grid(args.dxs_grid, DXS_DEFAULT[args.regime])
    v2.SDD_FORM = args.sdd_form
    sdd_kernel = "bsr_from_dense_blocks" if args.sdd_form == "blocks" else "bsr_from_dense"
    sdd_grid = parse_grid(args.sdd_grid, SDD_BLOCKS_DEFAULT if args.sdd_form == "blocks" else SDD_DEFAULT)
    dims = {"gate_up": (args.hidden, args.inter), "down": (args.inter, args.hidden)}

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    f = path.open("a", newline="")
    wr = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        wr.writeheader()

    def emit(group: list[dict], row: dict) -> None:
        wr.writerow(row)
        f.flush()
        group.append(row)

    def report(title: str, group: list[dict]) -> None:
        ok = sorted((r for r in group if not r["error"]), key=lambda r: r["x_cublas"])
        errs = sum(1 for r in group if r["error"])
        print(f"\n{title}  ({len(ok)} timed, {errs} failed)", flush=True)
        shown = [x for x in ok if x["mode"] == "autotuned"] + [x for x in ok if x["mode"] != "autotuned"][: args.top]
        for r in shown:
            print(f"  {r['mode']:10s} {r['x_cublas']:5.2f}x cuBLAS  {r['ms']:8.4f} ms (cuBLAS {r['cublas_ms']:.4f})"
                  f"  {r['gbps']:6.0f} GB/s  {r['config']}", flush=True)

    def failed(base_row: dict, mode: str, config: str, exc: Exception) -> dict:
        return dict(base_row, mode=mode, config=config, ms=0.0, cublas_ms=0.0, x_cublas=0.0, gbps=0.0,
                    tflops=0.0, error=repr(exc)[:200])

    for shape, bs, sp, M in itertools.product(args.shapes, args.blocks, args.sparsity, ms_list):
        K, N = dims[shape]
        layer = build_linear("io_aware", K, N, block_size=bs, sparsity=sp, seed=args.seed,
                             device=dev, dtype=dtype, kernel="v2")
        layer.sparsify()
        mm, vals = layer._mm, layer.w_vals.detach()
        kept_bytes = vals.numel() * 2
        x = torch.randn(M, K, device=dev, dtype=dtype)
        dy = torch.randn(M, N, device=dev, dtype=dtype)
        a, dc = x.view(1, 1, M, K), dy.view(1, 1, M, N)
        w_dense = torch.randn(N, K, device=dev, dtype=dtype) * 0.02
        flops = 2.0 * M * K * N
        base = dict(gpu=gpu, regime=args.regime, shape=shape, M=M, K=K, N=N, block_size=bs,
                    sparsity=sp, error="")

        if decode:
            # Rotate through enough weight copies that no call finds its weight in L2.
            n_sparse = max(8, math.ceil(256e6 / kept_bytes))
            n_dense = max(8, math.ceil(256e6 / (N * K * 2)))
            vals_copies = [vals.clone() for _ in range(n_sparse)]
            dense_copies = [w_dense.clone() for _ in range(n_dense)]
            ref_fns = [lambda w=w: torch.nn.functional.linear(x, w) for w in dense_copies]
            sparse_fns = [lambda v=v: mm._forward(a, v) for v in vals_copies]
            row = dict(base, product="forward")
            group: list[dict] = []
            for mode in args.decode_modes:
                v2.DECODE_MODE = mode
                atomic = mode == "atomic"
                cfgs = [None] + ([] if args.autotuned_only else
                                 [c for c in expand(dxs_grid) if dxs_ok(c, bs, True, atomic)])
                for cfg in cfgs:
                    v2.CONFIG_OVERRIDE["dense_times_bsr"] = cfg
                    label = "autotuned" if cfg is None else mode
                    try:
                        t, t_cu = time_graph_paired(sparse_fns, ref_fns, args.repeats)
                        text = (f"{mode}: {v2._triton().dense_times_bsr.best_config}" if cfg is None
                                else cfg_str(cfg))
                        emit(group, dict(row, mode=label, config=text, ms=t, cublas_ms=t_cu,
                                         x_cublas=t / t_cu, gbps=kept_bytes / t / 1e6,
                                         tflops=flops * (1 - sp) / t / 1e9))
                    except Exception as exc:  # noqa: BLE001 - a probe records failures and moves on
                        emit(group, failed(row, label, mode if cfg is None else cfg_str(cfg), exc))
            v2.CONFIG_OVERRIDE["dense_times_bsr"] = None
            v2.DECODE_MODE = "auto"
            cu = statistics.median(r["cublas_ms"] for r in group if not r["error"])
            report(f"decode forward {shape} M={M} K={K} N={N} block {bs} sparsity {sp}"
                   f"  cuBLAS {cu:.4f} ms = {N * K * 2 / cu / 1e6:.0f} GB/s", group)
            del vals_copies, dense_copies, ref_fns, sparse_fns
            torch.cuda.empty_cache()
            continue

        calls = {
            "forward": ("dense_times_bsr", lambda: mm._forward(a, vals), lambda: x @ w_dense.t()),
            "input_grad": ("dense_times_bsr", lambda: mm._grad_a(a, vals, dc), lambda: dy @ w_dense),
            "weight_grad": (sdd_kernel, lambda: mm._grad_b(a, vals, dc), lambda: dy.t() @ x),
        }
        for product in products:
            kernel, sparse_fn, dense_fn = calls[product]
            row = dict(base, product=product)
            group = []
            if kernel == "dense_times_bsr":
                cfgs = [c for c in expand(dxs_grid) if dxs_ok(c, bs, False, False)]
            else:
                cfgs = [c for c in expand(sdd_grid) if sdd_ok(c, bs)]
            if args.autotuned_only:
                cfgs = []
            # The autotuner's pick is timed first and last: the spread between the two is the
            # run-to-run noise floor for this group.
            want = None
            for cfg in [None] + cfgs + [None]:
                v2.CONFIG_OVERRIDE[kernel] = cfg
                label = "autotuned" if cfg is None else "explicit"
                try:
                    # Every explicit config must reproduce the autotuned kernel's output.
                    got = sparse_fn().float()
                    if want is None:
                        want = got
                    elif float((got - want).abs().max() / want.abs().max()) > 2e-2:
                        raise ValueError("output differs from the autotuned kernel's")
                    del got
                    t, t_cu = time_paired(sparse_fn, dense_fn, args.repeats)
                    text = str(getattr(v2._triton(), kernel).best_config) if cfg is None else cfg_str(cfg)
                    emit(group, dict(row, mode=label, config=text, ms=t, cublas_ms=t_cu, x_cublas=t / t_cu,
                                     gbps=0.0, tflops=flops * (1 - sp) / t / 1e9))
                except Exception as exc:  # noqa: BLE001
                    emit(group, failed(row, label, "" if cfg is None else cfg_str(cfg), exc))
            v2.CONFIG_OVERRIDE[kernel] = None
            cu = statistics.median(r["cublas_ms"] for r in group if not r["error"])
            report(f"train {product} {shape} M={M} K={K} N={N} block {bs} sparsity {sp}  cuBLAS {cu:.4f} ms", group)
        torch.cuda.empty_cache()
    f.close()


if __name__ == "__main__":
    main()
