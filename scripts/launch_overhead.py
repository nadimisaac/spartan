"""How much of a synchronized per-call timing is Python launch latency?

A timing loop that synchronizes after every call lets the GPU go idle while Python
prepares the next launch, and a CUDA start event recorded on an idle stream fires at
once: the measured interval then holds the launch latency as well as the kernel. cuBLAS
through `x @ w` launches in a few microseconds, a Triton kernel through its autotuner
wrapper in tens, so the two are not charged the same. This script prints, for cuBLAS
and for the block-sparse forward and weight-gradient kernels:

  launch   CPU time to enqueue one call (no synchronize)
  synced   median per-call GPU-event time with a synchronize after every call
  queued   median per-call GPU-event time with all calls enqueued back to back
  graph    the same, replaying a captured CUDA graph of four calls (no Python launch)

`queued` is the kernel alone as long as launch < kernel time and `graph` always is;
`synced - graph` is what a synchronized loop adds.

    uv run python scripts/launch_overhead.py --blocks 64 128 --sparsity 0.5 0.8
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from spartan.bench.timing import time_graph, warm_up
from spartan.layers.linear import build_linear


def measure(fn, n: int = 40) -> tuple[float, float, float, float]:
    fn()
    torch.cuda.synchronize()
    warm_up(fn)
    synced = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        synced.append(s.elapsed_time(e))
    warm_up(fn)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
    t0 = time.perf_counter()
    events[0].record()
    for i in range(n):
        fn()
        events[i + 1].record()
    launch = (time.perf_counter() - t0) * 1000.0 / n
    torch.cuda.synchronize()
    queued = [events[i].elapsed_time(events[i + 1]) for i in range(4, n)]
    return launch, statistics.median(synced), statistics.median(queued), time_graph([fn] * 4)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--inter", type=int, default=6144)
    p.add_argument("--m", type=int, default=8192)
    p.add_argument("--blocks", type=int, nargs="+", default=[64, 128])
    p.add_argument("--sparsity", type=float, nargs="+", default=[0.5, 0.8])
    args = p.parse_args()
    dev, dtype = "cuda", torch.bfloat16
    M, K, N = args.m, args.hidden, args.inter
    x = torch.randn(M, K, device=dev, dtype=dtype)
    dy = torch.randn(M, N, device=dev, dtype=dtype)
    w = torch.randn(N, K, device=dev, dtype=dtype) * 0.02
    print(torch.cuda.get_device_name(0), f"M={M} K={K} N={N}   ms: launch / synced / queued / graph")

    def show(name, fn):
        launch, synced, queued, graph = measure(fn)
        print(f"  {name:38s} {launch:6.3f} / {synced:6.3f} / {queued:6.3f} / {graph:6.3f}   "
              f"synced adds {synced - graph:+.3f}", flush=True)

    show("cuBLAS forward", lambda: x @ w.t())
    show("cuBLAS weight gradient", lambda: dy.t() @ x)
    for bs in args.blocks:
        for sp in args.sparsity:
            layer = build_linear("io_aware", K, N, block_size=bs, sparsity=sp, seed=0,
                                 device=dev, dtype=dtype, kernel="v2")
            layer.sparsify()
            mm, vals = layer._mm, layer.w_vals.detach()
            a, dc = x.view(1, 1, M, K), dy.view(1, 1, M, N)
            show(f"v2 forward block {bs} sparsity {sp}", lambda: mm._forward(a, vals))
            show(f"v2 input gradient block {bs} sparsity {sp}", lambda: mm._grad_a(a, vals, dc))
            show(f"v2 weight gradient block {bs} sparsity {sp}", lambda: mm._grad_b(a, vals, dc))


if __name__ == "__main__":
    main()
