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

Second trap, measured the same night with scripts/launch_overhead.py: a loop that
synchronizes after every call lets the GPU go idle while Python prepares the next
launch, and a start event recorded on an idle stream fires at once, so the interval
holds the launch latency too. That latency is 0.036 ms for `x @ w` and 0.107 ms for the
block-sparse kernel through its Triton wrapper (A100 pod), so a synchronized loop
charged the sparse kernel 0.05-0.06 ms more than cuBLAS: 8% of an A100 product, 20% of
an H100 one. The helpers therefore never synchronize between timed calls. They enqueue
everything back to back and read the intervals between consecutive events afterwards,
which is the kernel alone as long as Python launches faster than the GPU executes; the
paired helpers go further and replay captured CUDA graphs, which have no per-kernel
Python launch at all. This is also what training and a captured decode step pay: both
keep the GPU's queue full.
"""

from __future__ import annotations

import os
import statistics
import time

import torch

WARM_MS = float(os.environ.get("SPARTAN_BENCH_WARM_MS", "400"))


def warm_up(fn, ms: float = WARM_MS) -> None:
    """Run fn back to back for `ms` of wall time, synchronizing every fourth call.

    Never shortened. An A100 that worked a moment ago is already in its steady state, but
    an H100 drops back to its faster burst state within 50 ms of idling, so a timing that
    follows a short pause is as wrong there as one that follows a long pause on A100.
    """
    t0 = time.perf_counter()
    n = 0
    while (time.perf_counter() - t0) * 1000.0 < ms:
        fn()
        n += 1
        if n % 4 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()


def _queued(fns, repeats: int, skip: int = 3) -> list[float]:
    """Median GPU ms of each fn: all calls enqueued back to back in rotation, one
    synchronize at the end, intervals read between consecutive events. The first `skip`
    rotations (the queue filling up) are dropped."""
    n = len(fns)
    rounds = repeats + skip
    events = [torch.cuda.Event(enable_timing=True) for _ in range(rounds * n + 1)]
    events[0].record()
    k = 0
    for _ in range(rounds):
        for fn in fns:
            fn()
            k += 1
            events[k].record()
    torch.cuda.synchronize()
    return [
        statistics.median(events[i * n + j].elapsed_time(events[i * n + j + 1]) for i in range(skip, rounds))
        for j in range(n)
    ]


def time_calls(fn, repeats: int = 30, warm_ms: float = WARM_MS) -> float:
    """Median GPU milliseconds of one fn() call, after the warm-up.

    Direct calls, enqueued back to back: correct when fn launches faster than it runs
    (cuBLAS and elementwise ops at training shapes). For a Triton kernel, or anything
    that will be read as a ratio, use time_paired.
    """
    fn()  # compile / autotune outside the warm-up clock
    torch.cuda.synchronize()
    warm_up(fn, warm_ms)
    return _queued([fn], repeats)[0]


def _capture(fns):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph), torch.no_grad():
        outs = [fn() for fn in fns]
    return graph, outs


def time_graph(fns, repeats: int = 30, warm_ms: float = WARM_MS) -> float:
    """Median GPU milliseconds per call of a captured CUDA graph that runs every fn once.

    No Python launch cost is included, which is what a captured decode step pays. Pass
    functions that touch different weight copies if the weight must not sit in L2.
    """
    for fn in fns[:2]:
        fn()  # compile outside the capture
    torch.cuda.synchronize()
    graph, outs = _capture(fns)
    warm_up(graph.replay, warm_ms)
    ms = _queued([graph.replay], repeats)[0] / len(fns)
    del outs, graph
    return ms


def time_graph_paired(fns, ref_fns, repeats: int = 20, warm_ms: float = WARM_MS) -> tuple[float, float]:
    """(ms per call of fns, ms per call of ref_fns): one captured graph each, replayed in
    alternation with nothing but the two replays in the GPU's queue.

    Alternation puts both in the same clock state (a fixed warm-up does not pin it during
    a sweep: seconds of compiling between bursts are enough for an A100 to drop back),
    and replaying graphs keeps Python launch latency out of both.
    """
    for fn in fns[:2] + ref_fns[:2]:
        fn()
    torch.cuda.synchronize()
    captured = [_capture(fns), _capture(ref_fns)]
    replays = [captured[0][0].replay, captured[1][0].replay]

    def both():
        replays[0]()
        replays[1]()

    warm_up(both, warm_ms)
    a, b = _queued(replays, repeats)
    return a / len(fns), b / len(ref_fns)


def time_paired(fn, ref, repeats: int = 20, warm_ms: float = WARM_MS, calls: int = 4) -> tuple[float, float]:
    """(median ms of fn, median ms of ref): `calls` back-to-back calls of each in a
    captured graph, the two graphs replayed in alternation. See time_graph_paired."""
    return time_graph_paired([fn] * calls, [ref] * calls, repeats, warm_ms)


def time_direct_paired(fns, ref_fns, repeats: int = 20, warm_ms: float = WARM_MS) -> tuple[float, float]:
    """(ms per call of fns, ms per call of ref_fns) from direct Python calls, enqueued
    back to back in alternation, each side rotating through its list.

    For an op that cannot be captured in a CUDA graph, and for reading what a Python
    caller pays per call. Whenever a launch takes longer than the kernel runs (decode
    shapes, library calls that plan on the CPU first) the interval holds the launch
    too, so this is an upper bound on the kernel and the graph helpers are the
    kernel alone.
    """
    state = {"a": 0, "b": 0}

    def call_a():
        state["a"] += 1
        return fns[state["a"] % len(fns)]()

    def call_b():
        state["b"] += 1
        return ref_fns[state["b"] % len(ref_fns)]()

    def both():
        call_a()
        call_b()

    both()
    torch.cuda.synchronize()
    warm_up(both, warm_ms)
    a, b = _queued([call_a, call_b], repeats)
    return a, b
