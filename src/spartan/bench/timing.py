"""GPU timing in the steady state.

Measured 2026-11-05 with scripts/clock_ramp.py (one cuBLAS product, back to back):

  A100  after ~3 s without load the first 200-400 ms of work run 24% slow, then settle
        (1.00 ms -> 0.81 ms). After <= 1 s of idling only the first call is slow.
  H100  the opposite: the first ~100 ms after any pause, even 50 ms, run fast (0.285 ms),
        then the card settles 12% slower under sustained load (0.32 ms).

So a timing burst shorter than the ramp reports a transient: too slow on A100 after an
idle gap (operand setup, a Triton compile, an autotune step), too fast on H100 after any
pause. Two kernels timed in different states are not comparable, and the sign of the
error differs between the GPUs. Training and decode run under continuous load, so the
settled rate is the one that matters.

Every timing helper here first runs the function back to back for WARM_MS of wall
time, then times. SPARTAN_BENCH_WARM_MS overrides the default.
"""

from __future__ import annotations

import os
import statistics
import time

import torch

WARM_MS = float(os.environ.get("SPARTAN_BENCH_WARM_MS", "400"))


def warm_up(fn, ms: float = WARM_MS) -> None:
    """Run fn back to back (synchronizing each call) for `ms` of wall time.

    Never shortened. An A100 that worked a moment ago is already in its steady state, but
    an H100 drops back to its faster burst state within 50 ms of idling, so a timing that
    follows a short pause is as wrong there as one that follows a long pause on A100.
    """
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1000.0 < ms:
        fn()
        torch.cuda.synchronize()


def time_calls(fn, repeats: int = 30, warm_ms: float = WARM_MS) -> float:
    """Median GPU milliseconds of one fn() call, after the warm-up."""
    fn()  # compile / autotune outside the warm-up clock
    torch.cuda.synchronize()
    warm_up(fn, warm_ms)
    ts = []
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def time_graph(fns, repeats: int = 30, warm_ms: float = WARM_MS) -> float:
    """Median GPU milliseconds per call of a captured CUDA graph that runs every fn once.

    No Python launch cost is included, which is what a captured decode step pays. Pass
    functions that touch different weight copies if the weight must not sit in L2.
    """
    for fn in fns[:2]:
        fn()  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad():
        outs = [fn() for fn in fns]
    warm_up(graph.replay, warm_ms)
    ts = []
    for _ in range(repeats):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        graph.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / len(fns))
    del outs, graph
    return statistics.median(ts)


def _one(fn) -> float:
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


def time_paired(fn, ref, repeats: int = 20, warm_ms: float = WARM_MS) -> tuple[float, float]:
    """(median ms of fn, median ms of ref), timed call by call in alternation.

    A fixed warm-up does not pin the GPU's state during a sweep: with seconds of compile
    between short timing bursts an A100 can still be in its slow state, and the same
    binary then times at 0.61 ms or 0.73 ms depending on what ran before it. Alternating
    with a reference puts both in the same state, so their ratio is trustworthy even when
    neither absolute number is.
    """
    fn()
    ref()
    torch.cuda.synchronize()

    def both():
        fn()
        ref()

    warm_up(both, warm_ms)
    a, b = [], []
    for _ in range(repeats):
        a.append(_one(fn))
        b.append(_one(ref))
    return statistics.median(a), statistics.median(b)


def time_graph_paired(fns, ref_fns, repeats: int = 20, warm_ms: float = WARM_MS) -> tuple[float, float]:
    """Paired version of time_graph: ms per call of each captured graph, replayed in alternation."""
    for fn in fns[:2] + ref_fns[:2]:
        fn()
    torch.cuda.synchronize()
    graphs, outs = [], []
    for group in (fns, ref_fns):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g), torch.no_grad():
            outs.append([fn() for fn in group])
        graphs.append(g)

    def both():
        graphs[0].replay()
        graphs[1].replay()

    warm_up(both, warm_ms)
    a, b = [], []
    for _ in range(repeats):
        a.append(_one(graphs[0].replay) / len(fns))
        b.append(_one(graphs[1].replay) / len(ref_fns))
    return statistics.median(a), statistics.median(b)
