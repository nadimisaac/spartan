"""Kernel sweep: GEMM microbenchmarks over shape x sparsity x block x dtype (docs/REBUILD_PLAN.md §7).

Harness code — implemented for you so kernel hours go into kernels. The one part
left to you, deliberately, is *registering ops*: wiring a kernel into the
registry teaches you its calling convention before you write your own.

Usage (GPU box):
    python -m spartan.bench.gemm_bench --config configs/bench/kernel_sweep.yaml \
        --ops torch_dense triton_dense --out results/kernel_sweep.csv

Each measured cell records median latency (triton.testing.do_bench: warmup,
CUDA events, median of many reps), achieved TFLOP/s on *useful* FLOPs
(2*M*K*N*(1-sparsity)), and effective GB/s against the ideal minimum traffic
(X + kept W blocks + Y once each). "Effective GB/s > peak HBM bandwidth" is
diagnostic: the op is compute-bound or cache-resident at that cell, i.e. there
is no memory-boundedness for IO-awareness to exploit there.

An op is a factory: op(case) -> zero-arg callable that runs one forward. Add
new ops with @register("name"). Registered: torch_dense (cuBLAS), triton_dense
(our autotuned dense Triton kernel), tillet_dds (vendored IO-aware kernel, dense
X times block-sparse W), blocksparse_v2 (ours, same operands as tillet_dds).

Only the *forward* matmul is timed. The layout and compressed operand are built
once per case, outside the timed callable, exactly as a sparsified layer holds
them between steps.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


@dataclass(frozen=True)
class BenchCase:
    shape_name: str
    M: int
    K: int
    N: int
    sparsity: float
    block_size: int
    dtype: str
    seed: int

    def make_inputs(self, device: str = "cuda"):
        dt = DTYPES[self.dtype]
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        x = torch.randn((self.M, self.K), generator=g, dtype=torch.float32).to(device, dt)
        w = torch.randn((self.N, self.K), generator=g, dtype=torch.float32).to(device, dt)
        return x, w


OPS: dict[str, callable] = {}


def register(name: str):
    def deco(fn):
        OPS[name] = fn
        return fn
    return deco


@register("torch_dense")
def _torch_dense(case: BenchCase):
    x, w = case.make_inputs()
    return lambda: torch.nn.functional.linear(x, w)


@register("triton_dense")
def _triton_dense(case: BenchCase):
    from spartan.kernels.dense_matmul import matmul  # lazy: triton required

    x, w = case.make_inputs()
    wt = w.t().contiguous()
    return lambda: matmul(x, wt)


def compress_blocks(dense: torch.Tensor, layout: torch.Tensor, block: int) -> torch.Tensor:
    """Stack the kept (block x block) tiles of `dense` in row-major block order -> (nnz, block, block).

    This is the compressed-operand format both the vendored kernel and blocksparse_v2
    consume: block b of the output is the b-th nonzero of `layout` scanned row-major.
    Vectorized version of the loop in tests/gpu/test_blocksparse_tillet.py::_compress_t.
    """
    rows, cols = layout.shape
    tiles = dense.view(rows, block, cols, block).permute(0, 2, 1, 3)  # (rows, cols, block, block)
    return tiles[layout.bool()].contiguous()


def _sparse_weight_operands(case: BenchCase):
    """Shared setup for the IO-aware ops: x, transposed layout, compressed W^T blocks.

    Convention (same as the GPU test): the weight W is (N, K) = (out, in) and the
    layout is blocked on W's grid, (N/bs, K/bs). The kernels compute X @ B with B
    (K, N), so they take layout.t() and the kept blocks of (W*mask).t().
    """
    from spartan.layers.masks import generate_block_layout, layout_to_mask

    x, w = case.make_inputs()
    layout = generate_block_layout(case.N, case.K, case.block_size, case.sparsity, case.seed)
    if layout.sum() == 0:
        layout[0, 0] = 1  # the compressed operand cannot be empty
    mask = layout_to_mask(layout, case.block_size).to(w.device, w.dtype)
    layout_t = layout.t().contiguous()
    w_t_vals = compress_blocks((w * mask).t().contiguous(), layout_t, case.block_size)
    return x, layout_t.to(w.device), w_t_vals.unsqueeze(0).contiguous()


@register("tillet_dds")
def _tillet_dds(case: BenchCase):
    from spartan.kernels.blocksparse_tillet import matmul  # lazy: triton required

    x, layout_t, w_vals = _sparse_weight_operands(case)
    mm = matmul(layout_t.unsqueeze(0), case.block_size, "dds", x.device)
    x4 = x.view(1, 1, case.M, case.K)
    return lambda: mm(x4, w_vals)


@register("blocksparse_v2")
def _blocksparse_v2(case: BenchCase):
    from spartan.kernels.blocksparse_v2 import matmul  # lazy: triton required

    x, layout_t, w_vals = _sparse_weight_operands(case)
    mm = matmul(layout_t.unsqueeze(0), case.block_size, "dds", x.device)
    x4 = x.view(1, 1, case.M, case.K)
    return lambda: mm(x4, w_vals)


def useful_tflops(case: BenchCase, ms: float) -> float:
    flops = 2 * case.M * case.K * case.N * (1.0 - case.sparsity)
    return flops / (ms * 1e-3) / 1e12


def effective_gbps(case: BenchCase, ms: float) -> float:
    el = 2  # bf16/fp16 bytes
    ideal_bytes = el * (case.M * case.K + (1.0 - case.sparsity) * case.K * case.N + case.M * case.N)
    return ideal_bytes / (ms * 1e-3) / 1e9


def run(config_path: str, op_names: list[str], out_path: str) -> None:
    import triton.testing  # lazy: GPU box only

    cfg = yaml.safe_load(Path(config_path).read_text())
    cases = [
        BenchCase(s["name"], M, s["K"], s["N"], sp, bs, dt, cfg.get("seed", 0))
        for s, M, sp, bs, dt in itertools.product(
            cfg["shapes"], cfg["M"], cfg["sparsity"], cfg["block_size"], cfg["dtype"]
        )
    ]
    device_name = torch.cuda.get_device_name(0)
    rows = []
    for case in cases:
        for name in op_names:
            if name not in OPS:
                raise SystemExit(f"unknown op {name!r}; registered: {sorted(OPS)}")
            try:
                fn = OPS[name](case)
                ms = triton.testing.do_bench(fn)
                row = {**asdict(case), "op": name, "gpu": device_name, "ms": ms,
                       "tflops": useful_tflops(case, ms), "eff_gbps": effective_gbps(case, ms)}
            except Exception as e:  # record failures (e.g. OOM at M=16k) instead of dying
                row = {**asdict(case), "op": name, "gpu": device_name, "ms": float("nan"),
                       "tflops": float("nan"), "eff_gbps": float("nan"), "error": repr(e)}
            rows.append(row)
            print(json.dumps(row))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for r in rows for k in r})
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/bench/kernel_sweep.yaml")
    p.add_argument("--ops", nargs="+", default=["torch_dense", "triton_dense"])
    p.add_argument("--out", default="results/kernel_sweep.csv")
    args = p.parse_args()
    run(args.config, args.ops, args.out)


if __name__ == "__main__":
    main()
