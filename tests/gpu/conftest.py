"""GPU test fixtures. These tests self-skip without triton + CUDA (macOS, CI)."""

import os

import pytest

# The kernels' autotuner warms the GPU for 300 ms per candidate so its ranking is not
# skewed by the idle-clock ramp (spartan/bench/timing.py). Correctness tests do not need
# the best config, and the warm-up turns a 10-minute autotuned suite into 40 minutes.
os.environ.setdefault("SPARTAN_AUTOTUNE_WARM_MS", "25")
# The kernels tune once per sparsity bucket by default. That is a speed feature; here it
# would only multiply the tunes (test_density_keyed_autotune switches it on for itself).
os.environ.setdefault("SPARTAN_V2_TUNE_BY_DENSITY", "0")


@pytest.fixture(autouse=True)
def _seeded():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
