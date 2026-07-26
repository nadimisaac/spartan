"""Sanity: the package imports cleanly on CPU-only machines and the factory works."""

import pytest
from torch import nn


def test_package_imports():
    import spartan
    import spartan.bench.roofline  # noqa: F401 — must not require triton
    import spartan.layers.linear
    import spartan.layers.masks
    import spartan.layers.mlp

    assert spartan.__version__


def test_dense_factory_returns_nn_linear():
    from spartan.layers.linear import build_linear

    layer = build_linear("dense", 64, 128)
    assert isinstance(layer, nn.Linear)
    assert layer.bias is None
    assert layer.weight.shape == (128, 64)


def test_factory_rejects_unknown_impl():
    from spartan.layers.linear import build_linear

    with pytest.raises(ValueError):
        build_linear("nonsense", 64, 128)
