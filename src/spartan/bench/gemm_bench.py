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
new ops with @register("name"). TODO(you): register "tillet_dds" (compress a
masked weight to block values + build blocksparse_tillet.matmul(layout, block,
"dds", device) — mirror the course repo's wrapper gymnastics) and later
"blocksparse_v2".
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


# TODO(you): @register("tillet_dds") — see module docstring.
# TODO(you): @register("blocksparse_v2") — once its forward kernel lands.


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
