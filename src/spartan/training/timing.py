"""CUDA-event timing of training steps, split into MLP time and everything else.

MLPTimer hooks every module you hand it (the patched MLPs) with forward pre/post
and full-backward pre/post hooks that record CUDA events. After the step's
synchronize, elapsed times are summed: that is the GPU time spent inside the MLPs
in forward and backward, without any host-side timing noise. On CPU (tests) it
falls back to perf_counter. Step time comes from a pair of events around the
whole step, so ms/step and MLP ms/step are directly comparable.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import torch


class _Event:
    """CUDA event when available, else a wall-clock timestamp."""

    def __init__(self, cuda: bool):
        self.cuda = cuda
        self.ev = torch.cuda.Event(enable_timing=True) if cuda else None
        self.t = None

    def record(self):
        if self.cuda:
            self.ev.record()
        else:
            self.t = time.perf_counter()

    def elapsed_ms(self, other: "_Event") -> float:
        if self.cuda:
            return self.ev.elapsed_time(other.ev)
        return (other.t - self.t) * 1000.0


class MLPTimer:
    def __init__(self, modules, cuda: bool | None = None):
        self.cuda = torch.cuda.is_available() if cuda is None else cuda
        self._pairs: list[tuple[_Event, _Event]] = []
        self._open: dict[int, _Event] = {}
        self._handles = []
        for m in modules:
            self._handles += [
                m.register_forward_pre_hook(self._start),
                m.register_forward_hook(self._end),
                m.register_full_backward_pre_hook(self._start_bwd),
                m.register_full_backward_hook(self._end_bwd),
            ]
        self.step_ms: list[float] = []
        self.mlp_ms: list[float] = []

    # hooks ------------------------------------------------------------------------
    def _start(self, module, inputs):
        ev = _Event(self.cuda)
        ev.record()
        self._open[("f", id(module))] = ev

    def _end(self, module, inputs, output):
        ev = _Event(self.cuda)
        ev.record()
        self._pairs.append((self._open.pop(("f", id(module))), ev))

    def _start_bwd(self, module, grad_output):
        ev = _Event(self.cuda)
        ev.record()
        self._open[("b", id(module))] = ev

    def _end_bwd(self, module, grad_input, grad_output):
        ev = _Event(self.cuda)
        ev.record()
        self._pairs.append((self._open.pop(("b", id(module))), ev))

    # step -------------------------------------------------------------------------
    @contextmanager
    def step(self):
        """Wrap one optimizer step. Records step time and the MLP time inside it."""
        self._pairs.clear()
        self._open.clear()
        start, end = _Event(self.cuda), _Event(self.cuda)
        start.record()
        yield
        end.record()
        if self.cuda:
            torch.cuda.synchronize()
        self.step_ms.append(start.elapsed_ms(end))
        self.mlp_ms.append(sum(a.elapsed_ms(b) for a, b in self._pairs))

    def summary(self, skip: int = 0) -> dict:
        """Means over steps after `skip` warmup steps."""
        s, m = self.step_ms[skip:], self.mlp_ms[skip:]
        n = max(len(s), 1)
        return {
            "steps_measured": len(s),
            "ms_per_step": sum(s) / n,
            "mlp_ms_per_step": sum(m) / n,
            "other_ms_per_step": (sum(s) - sum(m)) / n,
            "mlp_share": (sum(m) / sum(s)) if s else float("nan"),
        }

    def close(self):
        for h in self._handles:
            h.remove()
