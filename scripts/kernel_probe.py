"""Time explicit blocksparse_v2 configurations, one product at a time.

The autotuner reports only its winner. This probe launches the un-tuned kernels with
every configuration of a grid (through `blocksparse_v2.CONFIG_OVERRIDE`) and writes
the whole landscape, next to cuBLAS and the autotuner's own pick on the same operands.

Two regimes:

  train   M = batch x seq rows. Products: forward, input_grad, weight_grad for the
          gate/up shape (hidden -> inter) and the down shape (inter -> hidden).
  decode  M <= 16 rows, forward only. The captured calls rotate through distinct
          copies of the weight (> 256 MB in total), so no weight is left in L2 from
          the previous call: the conditions of a real decode step.

Every number is a paired one (spartan.bench.timing): a captured CUDA graph of the
kernel is replayed in alternation with one of the cuBLAS product on the same operands,
after a warm-up under continuous load, so both see the same GPU clock state and neither
includes a Python launch. The autotuner's pick is timed first and last in each group
(the spread is the noise floor), and every explicit config's output is checked against
it. The autotuner keys on shape but not sparsity, so in a multi-sparsity run the
"autotuned" rows after the first sparsity reuse the first one's pick.

    uv run python scripts/kernel_probe.py --regime train --blocks 64 --out results/probe_train.csv
    uv run python scripts/kernel_probe.py --regime decode --hidden 4096 --inter 12288 \
        --m 1 16 --dxs-grid "TILE_N=16,32,64;TILE_K=32,64,128;num_stages=2,3,4,6"

Grids are "KEY=v1,v2;KEY=v1" strings over the kernel's constexprs plus num_warps and
num_stages; unspecified keys take the regime's default list below. A value may also be
`none` or a word, for the loop and cache switches:

    --dxs-grid "TILE_M=256;TILE_N=64;TILE_K=64;num_warps=8;LOOP_STAGES=none,3,4;LOOP_UNROLL=none,2"
    --dxs-grid "TILE_N=64;TILE_K=64;EVICT_S=,evict_first;EVICT_A=,evict_last"   (decode)

`--pair` (train regime, gate/up shape) adds the gate/up pair: the fused forward, the
fused input gradient and the one-kernel activation backward, each beside the separate
ops it replaces.

`--impl cuda` probes the CUDA kernels (kernels/blocksparse_cuda.py) instead: in the
decode regime the grid is `--cuda-grid "TILE_K=32,64;STAGES=3,4;SPLIT_K=1,2,4,8,16"` over
the decode kernel's configs (mode "cuda"), with the wrapper's own heuristic timed first
and last as mode "heuristic"; v2's autotuned pick is timed in the same group (mode
"v2") so the two kernels sit side by side on one cell. In the train regime the CUDA
wrapper's path (its own kernel where it has one, v2's otherwise) is timed as one row.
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
          "config", "ms", "cublas_ms", "x_cublas", "gbps", "tflops", "error", "tuner_ms"]

DXS_DEFAULT = {
    "train": {"TILE_M": [64, 128, 256], "TILE_N": [32, 64, 128], "TILE_K": [32, 64, 128],
              "GROUP_M": [8], "SPLIT_K": [1], "num_warps": [4, 8], "num_stages": [3, 4]},
    "decode": {"TILE_M": [16], "TILE_N": [16, 32, 64, 128], "TILE_K": [32, 64, 128],
               "GROUP_M": [8], "SPLIT_K": [1, 4, 16], "num_warps": [4], "num_stages": [3, 4]},
}
SDD_DEFAULT = {"TILE_M": [32, 64, 128], "TILE_I": [32, 64, 128], "TILE_J": [64, 128, 256],
               "num_warps": [4, 8], "num_stages": [3, 4]}
CUDA_DECODE_DEFAULT = {"TILE_K": [32, 64, 128], "STAGES": [3, 4], "SPLIT_K": [1, 2, 4, 8, 16]}
CUDA_TRAIN_DEFAULT = {"TILE_M": [128, 256], "TILE_K": [32, 64], "STAGES": [3, 4], "WARPS": [4, 8]}


def parse_grid(text: str | None, default: dict) -> dict:
    grid = {k: list(v) for k, v in default.items()}
    if text:
        for item in text.split(";"):
            if item.strip():
                key, vals = item.split("=")
                grid[key.strip()] = [_grid_value(v) for v in vals.split(",")]
    return grid


def _grid_value(text: str):
    """An int, None for `none`, or the word itself (eviction hints; empty = no hint)."""
    text = text.strip()
    if text.lower() == "none":
        return None
    try:
        return int(text)
    except ValueError:
        return text


def expand(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


MAX_PER_THREAD = 128  # fp32 accumulator elements per thread before registers spill


def dxs_ok(cfg: dict, block: int, decode: bool, atomic: bool) -> bool:
    if cfg["TILE_N"] > block:
        return False
    per_thread = cfg["TILE_M"] * cfg["TILE_N"] // (32 * cfg["num_warps"])
    if per_thread > MAX_PER_THREAD:
        return False
    if decode:
        return atomic or cfg["SPLIT_K"] == 1
    return cfg["SPLIT_K"] == 1 and per_thread >= 8


def sdd_ok(cfg: dict, block: int) -> bool:
    if cfg["TILE_I"] > block:
        return False
    per_thread = cfg["TILE_I"] * cfg["TILE_J"] // (32 * cfg["num_warps"])
    return 8 <= per_thread <= 128


def cfg_str(cfg: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in cfg.items())


def cuda_decode_ok(cfg: dict, block: int) -> bool:
    return cfg["TILE_K"] <= block


def cuda_train_ok(cfg: dict) -> bool:
    return not (cfg["TILE_M"] == 256 and cfg["WARPS"] == 4)  # not in the extension's dispatch table


def probe_pair(mm, vals, x, dy, w_gate, bs, base, kept_flops, repeats, emit, report) -> None:
    """The gate/up pair against the separate ops, autotuned kernels on both sides.

    Three groups, each paired with its dense counterpart (cuBLAS products and torch's
    elementwise kernels) so the rows read like the other products':
      pair_forward     gate, up and silu * mul: three ops / one launch (gate_up_keep)
      pair_input_grad  the two input gradients and their add / one launch (FUSE 3)
      pair_act_backward the activation's backward: autograd's three kernels / one kernel
    """
    act = torch.nn.functional.silu
    M, K = x.shape
    a, dc = x.view(1, 1, M, K), dy.view(1, 1, *dy.shape)
    up_vals = torch.randn_like(vals) * 0.02
    w_up = torch.randn_like(w_gate)
    dy2 = torch.randn_like(dy)
    dc2 = dy2.view_as(dc)
    dx = torch.empty_like(x)
    g, u = mm._forward(a, vals)[0, 0], mm._forward(a, up_vals)[0, 0]
    saved_act = act(g)

    def autograd_act_backward():  # what autograd runs for h = silu(g) * u, given dh = dy
        return torch.ops.aten.silu_backward(dy * u, g), dy * saved_act

    groups = {
        "pair_forward": (
            lambda: act(x @ w_gate.t()) * (x @ w_up.t()),
            [("three_ops", lambda: act(mm._forward(a, vals)) * mm._forward(a, up_vals)),
             ("pair", lambda: v2.gate_up_keep(x, vals, up_vals, mm.by_col, bs)[0])]),
        "pair_input_grad": (
            lambda: dy @ w_gate + dy2 @ w_up,
            [("three_ops", lambda: mm._grad_a(a, vals, dc) + mm._grad_a(a, up_vals, dc2)),
             ("pair", lambda: v2.dense_times_bsr_sum(dy[None], dy2[None], vals, up_vals, mm.by_row,
                                                     bs, 1, dx[None], bs))]),
        "pair_act_backward": (
            autograd_act_backward,
            [("three_ops", autograd_act_backward),
             ("pair", lambda: v2.swiglu_backward(dy, g, u))]),
    }
    for product, (dense_fn, variants) in groups.items():
        row, group, want = dict(base, product=product), [], None
        for label, fn in variants + variants[:1]:  # the separate ops first and last: the noise floor
            try:
                got = fn()
                got = (got[0] if isinstance(got, tuple) else got).float().reshape(-1)
                if want is None:
                    want = got
                elif float((got - want).abs().max() / want.abs().max()) > 2e-2:
                    raise ValueError("output differs from the separate ops'")
                del got
                t, t_ref = time_paired(fn, dense_fn, repeats)
                tuned = v2._triton().dense_times_bsr.best_config if product != "pair_act_backward" else ""
                emit(group, dict(row, mode=label, config=str(tuned), ms=t, cublas_ms=t_ref,
                                 x_cublas=t / t_ref, gbps=0.0, tflops=2 * kept_flops / t / 1e9, tuner_ms=""))
            except Exception as exc:  # noqa: BLE001 - a probe records failures and moves on
                emit(group, dict(row, mode=label, config="", ms=0.0, cublas_ms=0.0, x_cublas=0.0, gbps=0.0,
                                 tflops=0.0, error=repr(exc)[:200]))
        ref = statistics.median([r["cublas_ms"] for r in group if not r["error"]] or [0.0])
        report(f"train {product} M={M} block {bs}  dense {ref:.4f} ms", group)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--regime", choices=["train", "decode"], required=True)
    p.add_argument("--impl", choices=["v2", "cuda"], default="v2")
    p.add_argument("--cuda-grid", default=None,
                   help="--impl cuda: decode grid over TILE_K, STAGES, SPLIT_K; train grid over "
                        "TILE_M, TILE_K, STAGES, WARPS")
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
    p.add_argument("--tuner-top", type=int, default=0,
                   help="train regime: instead of a grid, time the autotuner's own N best "
                        "candidates and record the time the tuner measured for each (tuner_ms)")
    p.add_argument("--autotuned-only", action="store_true",
                   help="time only the autotuner's pick (for sweeps over M, sparsity or shape)")
    p.add_argument("--pair", action="store_true",
                   help="train regime, gate/up shape: time the fused gate/up pair (forward, input "
                        "gradient, activation backward) beside the separate ops")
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
    sdd_grid = parse_grid(args.sdd_grid, SDD_DEFAULT)
    cuda_grid = parse_grid(args.cuda_grid, CUDA_DECODE_DEFAULT if decode else CUDA_TRAIN_DEFAULT)
    bc = None
    if args.impl == "cuda":
        from spartan.kernels import blocksparse_cuda as bc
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
        pinned = ("autotuned", "heuristic", "v2", "three_ops", "pair")
        shown = [x for x in ok if x["mode"] in pinned] + [x for x in ok if x["mode"] not in pinned][: args.top]
        for r in shown:
            tuner = f"  tuner {r['tuner_ms']:.4f} ms" if r.get("tuner_ms") else ""
            print(f"  {r['mode']:10s} {r['x_cublas']:5.2f}x cuBLAS  {r['ms']:8.4f} ms (cuBLAS {r['cublas_ms']:.4f})"
                  f"{tuner}  {r['gbps']:6.0f} GB/s  {r['config']}", flush=True)

    def failed(base_row: dict, mode: str, config: str, exc: Exception) -> dict:
        return dict(base_row, mode=mode, config=config, ms=0.0, cublas_ms=0.0, x_cublas=0.0, gbps=0.0,
                    tflops=0.0, error=repr(exc)[:200])

    for shape, bs, sp, M in itertools.product(args.shapes, args.blocks, args.sparsity, ms_list):
        K, N = dims[shape]
        layer = build_linear("io_aware", K, N, block_size=bs, sparsity=sp, seed=args.seed,
                             device=dev, dtype=dtype, kernel=args.impl)
        layer.sparsify()
        mm, vals = layer._mm, layer.w_vals.detach()
        # v2's kernel object on the same storage, for the side-by-side row under --impl cuda
        mm_v2 = mm if args.impl == "v2" else v2.matmul(mm.layout.unsqueeze(0), bs, "dds", dev)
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
            if args.impl == "cuda":
                v2_fns = [lambda v=v: mm_v2._forward(a, v) for v in vals_copies]
                want = mm_v2._forward(a, vals).float()
                heuristic = bc.decode_config(M, mm.by_col, bs, dev)
                cfgs = ([None] + ([] if args.autotuned_only else
                                  [c for c in expand(cuda_grid) if cuda_decode_ok(c, bs)]) + [None])
                for cfg in cfgs:
                    bc.CONFIG_OVERRIDE["decode"] = cfg
                    label = "heuristic" if cfg is None else "cuda"
                    text = cfg_str(heuristic if cfg is None else cfg)
                    try:
                        got = mm._forward(a, vals).float()
                        if float((got - want).abs().max() / want.abs().max()) > 2e-2:
                            raise ValueError("output differs from v2's")
                        del got
                        t, t_cu = time_graph_paired(sparse_fns, ref_fns, args.repeats)
                        emit(group, dict(row, mode=label, config=text, ms=t, cublas_ms=t_cu,
                                         x_cublas=t / t_cu, gbps=kept_bytes / t / 1e6,
                                         tflops=flops * (1 - sp) / t / 1e9))
                    except Exception as exc:  # noqa: BLE001
                        emit(group, failed(row, label, text, exc))
                bc.CONFIG_OVERRIDE["decode"] = None
                try:
                    t, t_cu = time_graph_paired(v2_fns, ref_fns, args.repeats)
                    emit(group, dict(row, mode="v2", config=f"v2: {v2._triton().dense_times_bsr.best_config}",
                                     ms=t, cublas_ms=t_cu, x_cublas=t / t_cu, gbps=kept_bytes / t / 1e6,
                                     tflops=flops * (1 - sp) / t / 1e9))
                except Exception as exc:  # noqa: BLE001
                    emit(group, failed(row, "v2", "", exc))
                del want
                args_modes = []
            else:
                args_modes = args.decode_modes
            for mode in args_modes:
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
            if shape == "gate_up":
                # gate, up and silu(gate) * up as a unit: the fused launch (v2's GATE_UP
                # kernel, and the CUDA one under --impl cuda) against the three separate ops
                # on each kernel, all paired with the dense gate + up + activation (two
                # cuBLAS calls and the elementwise op).
                row = dict(base, product="gate_up_act")
                group = []
                up_copies = [vals.clone() for _ in range(n_sparse)]
                dense_up = [w_dense.clone() for _ in range(n_dense)]
                act = torch.nn.functional.silu
                ref3 = [lambda w=w, w2=w2: act(torch.nn.functional.linear(x, w)) * torch.nn.functional.linear(x, w2)
                        for w, w2 in zip(dense_copies, dense_up)]
                fused = [lambda v=v, v2_=v2_: bc.fused_gate_up(x, v, v2_, mm.by_col, bs)
                         for v, v2_ in zip(vals_copies, up_copies)]
                three = [lambda v=v, v2_=v2_: act(mm._forward(a, v)) * mm._forward(a, v2_)
                         for v, v2_ in zip(vals_copies, up_copies)]
                three_v2 = [lambda v=v, v2_=v2_: act(mm_v2._forward(a, v)) * mm_v2._forward(a, v2_)
                            for v, v2_ in zip(vals_copies, up_copies)]
                fused_v2 = [lambda v=v, v2_=v2_: v2.fused_gate_up(x, v, v2_, mm_v2.by_col, bs)
                            for v, v2_ in zip(vals_copies, up_copies)]
                want = three_v2[0]().float()
                variants = [("v2_fused", fused_v2), ("v2", three_v2)]
                if args.impl == "cuda":
                    variants = [("fused", fused), ("unfused", three)] + variants
                for label, fns in variants:
                    try:
                        got = fns[0]().float().view_as(want)
                        if float((got - want).abs().max() / want.abs().max()) > 2e-2:
                            raise ValueError("output differs from v2's")
                        t, t_cu = time_graph_paired(fns, ref3, args.repeats)
                        text = (cfg_str(bc.decode_config(M, mm.by_col, bs, dev)) if label in ("fused", "unfused")
                                else f"v2: {v2._triton().dense_times_bsr.best_config}")
                        emit(group, dict(row, mode=label, config=text,
                                         ms=t, cublas_ms=t_cu, x_cublas=t / t_cu, gbps=2 * kept_bytes / t / 1e6,
                                         tflops=2 * flops * (1 - sp) / t / 1e9))
                    except Exception as exc:  # noqa: BLE001
                        emit(group, failed(row, label, "", exc))
                cu = statistics.median(r["cublas_ms"] for r in group if not r["error"])
                report(f"decode gate+up+act {shape} M={M} K={K} N={N} block {bs} sparsity {sp}"
                       f"  dense {cu:.4f} ms", group)
                del up_copies, dense_up, ref3, fused, three, three_v2, want
            del vals_copies, dense_copies, ref_fns, sparse_fns
            torch.cuda.empty_cache()
            continue

        calls = {
            "forward": ("dense_times_bsr", lambda: mm._forward(a, vals), lambda: x @ w_dense.t()),
            "input_grad": ("dense_times_bsr", lambda: mm._grad_a(a, vals, dc), lambda: dy @ w_dense),
            "weight_grad": ("bsr_from_dense", lambda: mm._grad_b(a, vals, dc), lambda: dy.t() @ x),
        }
        for product in products:
            kernel, sparse_fn, dense_fn = calls[product]
            row = dict(base, product=product)
            group = []
            if kernel == "dense_times_bsr":
                cfgs = [c for c in expand(dxs_grid) if dxs_ok(c, bs, False, False)]
            else:
                cfgs = [c for c in expand(sdd_grid) if sdd_ok(c, bs)]
            # Under --impl cuda the dense x sparse products run on the CUDA training kernel:
            # the wrapper's heuristic first and last, the explicit grid between, then v2's
            # autotuned kernel on the same storage as the comparison row.
            use_cuda = args.impl == "cuda" and kernel == "dense_times_bsr"
            if use_cuda:
                cfgs = [] if args.autotuned_only else [c for c in expand(cuda_grid) if cuda_train_ok(c)]
            elif args.autotuned_only or args.impl == "cuda":
                cfgs = []
            tuner_ms: dict[str, float] = {}
            if args.tuner_top:
                # Re-tune this product now and take the tuner's own ranking as the grid, so
                # its measurement of each candidate sits next to the paired one.
                tuner = getattr(v2._triton(), kernel)
                tuner.cache.clear()
                v2.CONFIG_OVERRIDE[kernel] = None
                sparse_fn()
                first = lambda t: float(t[0] if isinstance(t, (list, tuple)) else t)
                ranked = sorted(tuner.configs_timings.items(), key=lambda kv: first(kv[1]))
                cfgs = []
                for c, t in ranked[: args.tuner_top]:
                    d = {**c.kwargs, "num_warps": c.num_warps, "num_stages": c.num_stages}
                    cfgs.append(d)
                    tuner_ms[cfg_str(d)] = first(t)
            # The autotuner's pick is timed first and last: the spread between the two is the
            # run-to-run noise floor for this group.
            v2_calls = {
                "forward": lambda: mm_v2._forward(a, vals),
                "input_grad": lambda: mm_v2._grad_a(a, vals, dc),
            }
            want = v2_calls[product]().float() if use_cuda else None
            for cfg in [None] + cfgs + [None]:
                if use_cuda:
                    bc.CONFIG_OVERRIDE["train"] = cfg
                    label = "heuristic" if cfg is None else "cuda"
                    text = cfg_str(bc.train_config(M, mm.by_col, bs, dev) if cfg is None else cfg)
                else:
                    v2.CONFIG_OVERRIDE[kernel] = cfg
                    label = ("autotuned" if args.impl == "v2" else "v2") if cfg is None else "explicit"
                    text = "" if cfg is None else cfg_str(cfg)
                try:
                    # Every explicit config must reproduce the reference output (the autotuned
                    # kernel's, or v2's under --impl cuda).
                    got = sparse_fn().float()
                    if want is None:
                        want = got
                    elif float((got - want).abs().max() / want.abs().max()) > 2e-2:
                        raise ValueError("output differs from the reference kernel's")
                    del got
                    t, t_cu = time_paired(sparse_fn, dense_fn, args.repeats)
                    if not use_cuda and cfg is None:
                        text = str(getattr(v2._triton(), kernel).best_config)
                    emit(group, dict(row, mode=label, config=text, ms=t, cublas_ms=t_cu, x_cublas=t / t_cu,
                                     gbps=0.0, tflops=flops * (1 - sp) / t / 1e9,
                                     tuner_ms=tuner_ms.get(text, "")))
                except Exception as exc:  # noqa: BLE001
                    emit(group, failed(row, label, text, exc))
            v2.CONFIG_OVERRIDE[kernel] = None
            if use_cuda:
                bc.CONFIG_OVERRIDE["train"] = None
                try:
                    t, t_cu = time_paired(v2_calls[product], dense_fn, args.repeats)
                    emit(group, dict(row, mode="v2", config=f"v2: {v2._triton().dense_times_bsr.best_config}",
                                     ms=t, cublas_ms=t_cu, x_cublas=t / t_cu, gbps=0.0,
                                     tflops=flops * (1 - sp) / t / 1e9, tuner_ms=""))
                except Exception as exc:  # noqa: BLE001
                    emit(group, failed(row, "v2", "", exc))
            del want
            cu = statistics.median(r["cublas_ms"] for r in group if not r["error"])
            report(f"train {product} {shape} M={M} K={K} N={N} block {bs} sparsity {sp}  cuBLAS {cu:.4f} ms", group)
        if args.pair and shape == "gate_up" and args.impl == "v2":
            probe_pair(mm, vals, x, dy, w_dense, bs, base, flops * (1 - sp), args.repeats, emit, report)
        torch.cuda.empty_cache()
    f.close()


if __name__ == "__main__":
    main()
