"""Executable spec for bench/roofline.py. Same xfail convention as test_masks.py."""

import pytest

from spartan.bench.roofline import arithmetic_intensity, attainable_tflops, machine_balance

pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="hand-implementation pending")


def test_decode_is_memory_bound_training_is_not():
    # Qwen3-1.7B gate/up shape. Decode (M=1) must land near ~1 FLOP/byte;
    # training (M=16384) must land above every GPU's machine balance.
    decode = arithmetic_intensity(1, 2048, 6144, sparsity=0.0)
    train = arithmetic_intensity(16384, 2048, 6144, sparsity=0.0)
    assert decode < 2.0
    assert train > machine_balance("H100-SXM-80GB")


def test_attainable_is_min_of_roofs():
    balance = machine_balance("A100-PCIe-40GB")
    # Far below balance: bandwidth roof (linear in intensity).
    low = attainable_tflops("A100-PCIe-40GB", balance / 100)
    # Far above balance: compute roof (flat).
    high = attainable_tflops("A100-PCIe-40GB", balance * 100)
    assert low == pytest.approx(1555.0 * (balance / 100) / 1000, rel=1e-3)
    assert high == pytest.approx(312.0, rel=1e-3)
