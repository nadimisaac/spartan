"""Does this GPU run slower right after an idle gap, and for how long?

Runs one cuBLAS product back to back after idle gaps of several lengths and prints the
per-call time against the time since the burst started. A flat profile means short
timing bursts are trustworthy; a ramp gives the warm-up a benchmark needs before it
may start timing.

    uv run python scripts/clock_ramp.py
"""

from __future__ import annotations

import time

import torch


def main() -> None:
    dev, dtype = "cuda", torch.bfloat16
    print(torch.cuda.get_device_name(0))
    x = torch.randn(8192, 2048, device=dev, dtype=dtype)
    w = torch.randn(6144, 2048, device=dev, dtype=dtype)
    for _ in range(10):
        x @ w.t()
    torch.cuda.synchronize()
    for idle in (0.0, 0.05, 0.3, 1.0, 3.0):
        time.sleep(idle)
        t0 = time.perf_counter()
        samples = []
        while time.perf_counter() - t0 < 1.5:
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            x @ w.t()
            e.record()
            torch.cuda.synchronize()
            samples.append(((time.perf_counter() - t0) * 1000.0, s.elapsed_time(e)))
        marks = [0, 2, 5, 10, 20, 50, 100, 200, 400, 800, 1400]
        line = []
        for lo, hi in zip(marks, marks[1:]):
            window = [ms for t, ms in samples if lo <= t < hi]
            if window:
                line.append(f"{lo}-{hi}ms {sum(window) / len(window):.3f}")
        print(f"after {idle:4.2f} s idle: " + "  ".join(line))


if __name__ == "__main__":
    main()
