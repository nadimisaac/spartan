"""Does a weight-gradient tile's time depend on what runs next to it?

The paired timer (bench/timing.time_paired) reads a kernel in alternation with the
cuBLAS product of the same shape. On H100 that neighbour is not neutral: the 256-wide
weight-gradient tiles run 8-15% slower next to it than alone, the 128-wide ones do not
move, and the autotuner (which times candidates alone) ranks them the other way round.
This script times each tile alone (a captured graph of 8 calls, replayed back to back)
and in alternation with four neighbours, at the training shape.

    uv run python scripts/neighbour_state.py --out results/probe_neighbour_state_h100.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from spartan.bench.timing import time_graph, time_graph_paired
from spartan.kernels import blocksparse_v2 as v2
from spartan.layers.linear import build_linear

# (TILE_M, TILE_I, TILE_J, num_warps, num_stages); TILE_I is capped at the block.
TILES = [(64, 64, 256, 4, 3), (32, 64, 256, 4, 4), (32, 64, 256, 8, 3), (64, 64, 256, 8, 4),
         (64, 64, 128, 4, 3), (64, 64, 128, 4, 4), (64, 64, 128, 8, 3), (32, 64, 128, 4, 4)]
FIELDS = ["gpu", "product", "shape", "M", "block_size", "sparsity", "TILE_M", "TILE_I", "TILE_J",
          "num_warps", "num_stages", "alone_ms", "next_to_cublas_same_shape_ms",
          "next_to_cublas_1024_ms", "next_to_memset_256MB_ms", "next_to_elementwise_ms",
          "alternating_one_to_one_with_cublas_same_shape_ms"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=6144)
    p.add_argument("--m", type=int, default=8192)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--out", default="results/probe_neighbour_state.csv")
    args = p.parse_args()

    dev, dt, M = "cuda", torch.bfloat16, args.m
    gpu = torch.cuda.get_device_name(0)
    memset_target = torch.empty(256 << 20, dtype=torch.int8, device=dev)
    wide = torch.randn(M, args.inter, device=dev, dtype=dt)
    small = torch.randn(1024, 1024, device=dev, dtype=dt)
    rows = []
    for shape, (fin, fout) in {"gate_up": (args.hidden, args.inter), "down": (args.inter, args.hidden)}.items():
        layer = build_linear("io_aware", fin, fout, block_size=args.block, sparsity=args.sparsity, seed=0,
                             device=dev, dtype=dt, kernel="v2", backend="triton")
        layer.sparsify()
        x = torch.randn(M, fin, device=dev, dtype=dt)
        dy = torch.randn(M, fout, device=dev, dtype=dt)
        a, dc = x.view(1, 1, M, fin), dy.view(1, 1, M, fout)
        mm, vals = layer._mm, layer.w_vals.detach()
        kernel = lambda: mm._grad_b(a, vals, dc)
        neighbours = [
            lambda: dy.t() @ x,             # the dense product of the same operands
            lambda: small @ small,          # tensor cores busy, 2 MB of operands
            lambda: memset_target.zero_(),  # evicts L2, no tensor-core work
            lambda: wide * wide,            # 100 MB read, 100 MB written
        ]
        print(f"{shape} block {args.block}: alone | same-shape cuBLAS | 1024^2 cuBLAS | 256 MB memset | "
              f"elementwise | one to one with same-shape cuBLAS (ms)")
        for tm, ti, tj, warps, stages in TILES:
            ti = min(ti, args.block)
            v2.CONFIG_OVERRIDE["bsr_from_dense"] = dict(TILE_M=tm, TILE_I=ti, TILE_J=tj,
                                                        num_warps=warps, num_stages=stages)
            alone = time_graph([kernel] * 8, repeats=10, warm_ms=300)
            beside = [time_graph_paired([kernel] * 4, [n] * 4, repeats=12, warm_ms=300)[0] for n in neighbours]
            one_to_one = time_graph_paired([kernel], [neighbours[0]], repeats=24, warm_ms=300)[0]
            ms = [alone, *beside, one_to_one]
            rows.append(dict(zip(FIELDS, [gpu, "weight_grad", shape, M, args.block, args.sparsity,
                                          tm, ti, tj, warps, stages, *ms])))
            print(f"  {tm}x{ti}x{tj} w{warps} s{stages}   " + " | ".join(f"{t:.4f}" for t in ms), flush=True)
        v2.CONFIG_OVERRIDE["bsr_from_dense"] = None

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
