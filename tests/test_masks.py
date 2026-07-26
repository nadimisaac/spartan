"""Executable spec for layers/masks.py.

Every test is marked xfail(raises=NotImplementedError): while the stub raises,
the suite is green; once you implement, passing tests show as XPASS and any
*wrong* implementation fails loudly (an AssertionError is not an expected
failure). When everything passes, delete the pytestmark line.
"""

import pytest
import torch

from spartan.layers.masks import generate_block_layout, layout_to_mask

pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="hand-implementation pending")


def test_layout_shape_and_dtype():
    layout = generate_block_layout(256, 512, block_size=64, sparsity=0.5, seed=0)
    assert layout.shape == (4, 8)
    assert layout.dtype == torch.int64
    assert set(layout.unique().tolist()) <= {0, 1}


def test_layout_determinism_and_seed_sensitivity():
    a = generate_block_layout(512, 512, block_size=32, sparsity=0.5, seed=7)
    b = generate_block_layout(512, 512, block_size=32, sparsity=0.5, seed=7)
    c = generate_block_layout(512, 512, block_size=32, sparsity=0.5, seed=8)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_layout_sparsity_fraction():
    # 4096 blocks at sparsity 0.5: keep-fraction concentrates near 0.5.
    layout = generate_block_layout(2048, 2048, block_size=32, sparsity=0.5, seed=0)
    keep = layout.float().mean().item()
    assert abs(keep - 0.5) < 0.05


def test_mask_expands_layout():
    layout = generate_block_layout(128, 128, block_size=64, sparsity=0.5, seed=3)
    mask = layout_to_mask(layout, block_size=64)
    assert mask.shape == (128, 128)
    for i in range(2):
        for j in range(2):
            block = mask[i * 64:(i + 1) * 64, j * 64:(j + 1) * 64]
            assert torch.all(block == layout[i, j].float())


def test_indivisible_dims_raise():
    with pytest.raises(ValueError):
        generate_block_layout(100, 128, block_size=64, sparsity=0.5, seed=0)
