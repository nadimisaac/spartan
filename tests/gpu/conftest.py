"""GPU test fixtures. These tests self-skip without triton + CUDA (macOS, CI)."""

import pytest


@pytest.fixture(autouse=True)
def _seeded():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
