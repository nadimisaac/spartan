"""Executable spec for the scoring -> layout path in layers/masks.py.

Conventions shared by every scoring function:
  - weight has shape (out_features, in_features) = (N, K), as nn.Linear stores it.
  - scores have shape (N // block_size, K // block_size), float32, one score per
    block, higher = more worth keeping. Scores are computed in float32 regardless
    of the weight dtype (bf16 sums of thousands of terms lose too much).
  - indivisible dims raise ValueError, exactly as generate_block_layout does.
"""

import pytest
import torch

from spartan.layers.masks import (
    block_magnitude,
    block_saliency,
    block_wanda,
    layout_from_scores,
    layout_to_mask,
    shared_gate_up_layout,
)

BS = 16


def _blocks(t: torch.Tensor, bs: int):
    """Yield (i, j, block) over the block grid of a 2-D tensor, in row-major order."""
    for i in range(t.shape[0] // bs):
        for j in range(t.shape[1] // bs):
            yield i, j, t[i * bs:(i + 1) * bs, j * bs:(j + 1) * bs]


# ---------------------------------------------------------------- layout_from_scores


def test_layout_from_scores_keeps_exactly_topk():
    g = torch.Generator().manual_seed(0)
    scores = torch.rand((8, 12), generator=g)
    for sparsity in (0.0, 0.25, 0.5, 0.8):
        layout = layout_from_scores(scores, sparsity)
        assert layout.shape == scores.shape
        assert layout.dtype == torch.int64
        expected_kept = round((1.0 - sparsity) * scores.numel())
        assert int(layout.sum()) == expected_kept
        # Every kept block scores at least as high as every dropped block.
        if 0 < expected_kept < scores.numel():
            assert scores[layout == 1].min() >= scores[layout == 0].max()


def test_layout_from_scores_is_deterministic_under_ties():
    scores = torch.zeros((4, 4))  # all tied
    a = layout_from_scores(scores, 0.5)
    b = layout_from_scores(scores, 0.5)
    assert torch.equal(a, b)
    assert int(a.sum()) == 8


def test_layout_from_scores_rejects_bad_sparsity():
    with pytest.raises(ValueError):
        layout_from_scores(torch.rand(4, 4), 1.5)
    with pytest.raises(ValueError):
        layout_from_scores(torch.rand(4, 4), -0.1)


# ---------------------------------------------------------------- block_magnitude


def test_block_magnitude_l1_and_fro_match_reference():
    g = torch.Generator().manual_seed(1)
    w = torch.randn((64, 48), generator=g)
    l1 = block_magnitude(w, BS, norm="l1")
    fro = block_magnitude(w, BS, norm="fro")
    assert l1.shape == fro.shape == (4, 3)
    assert l1.dtype == fro.dtype == torch.float32
    for i, j, blk in _blocks(w, BS):
        assert l1[i, j] == pytest.approx(blk.abs().sum().item(), rel=1e-5)
        assert fro[i, j] == pytest.approx(blk.norm().item(), rel=1e-5)


def test_block_magnitude_accepts_bf16_and_computes_in_fp32():
    w = torch.randn((32, 32)).to(torch.bfloat16)
    s = block_magnitude(w, BS, norm="l1")
    assert s.dtype == torch.float32
    assert s[0, 0] == pytest.approx(w[:BS, :BS].float().abs().sum().item(), rel=1e-5)


def test_block_magnitude_rejects_unknown_norm_and_indivisible_dims():
    with pytest.raises(ValueError):
        block_magnitude(torch.randn(32, 32), BS, norm="l2")
    with pytest.raises(ValueError):
        block_magnitude(torch.randn(40, 32), BS, norm="l1")


# ---------------------------------------------------------------- block_wanda


def test_block_wanda_matches_reference():
    # Wanda (Sun et al. 2023): element importance |w_ij| * ||x_j||_2, where x_j is
    # the j-th input feature over a calibration set. Block score = sum over the block.
    g = torch.Generator().manual_seed(2)
    w = torch.randn((48, 64), generator=g)
    act_norms = torch.rand((64,), generator=g) + 0.1  # one norm per input feature (K,)
    s = block_wanda(w, act_norms, BS)
    assert s.shape == (3, 4)
    elementwise = w.abs() * act_norms[None, :]
    for i, j, blk in _blocks(elementwise, BS):
        assert s[i, j] == pytest.approx(blk.sum().item(), rel=1e-5)


def test_block_wanda_reduces_to_magnitude_for_unit_norms():
    w = torch.randn((32, 48))
    torch.testing.assert_close(
        block_wanda(w, torch.ones(48), BS), block_magnitude(w, BS, norm="l1")
    )


def test_block_wanda_rejects_mismatched_norms():
    with pytest.raises(ValueError):
        block_wanda(torch.randn(32, 48), torch.ones(32), BS)  # norms must be length K=48


# ---------------------------------------------------------------- block_saliency


def test_block_saliency_matches_reference():
    # First-order Taylor saliency: removing w_ij changes the loss by ~ |g_ij * w_ij|.
    g = torch.Generator().manual_seed(3)
    w = torch.randn((32, 64), generator=g)
    grad = torch.randn((32, 64), generator=g)
    s = block_saliency(w, grad, BS)
    assert s.shape == (2, 4)
    for i, j, blk in _blocks((w * grad).abs(), BS):
        assert s[i, j] == pytest.approx(blk.sum().item(), rel=1e-5)


def test_block_saliency_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        block_saliency(torch.randn(32, 64), torch.randn(64, 32), BS)


# ---------------------------------------------------------------- shared gate/up layout


def test_shared_gate_up_layout_is_topk_of_summed_scores():
    g = torch.Generator().manual_seed(4)
    gate_scores = torch.rand((12, 4), generator=g)
    up_scores = torch.rand((12, 4), generator=g)
    shared = shared_gate_up_layout(gate_scores, up_scores, sparsity=0.5)
    assert shared.shape == (12, 4)
    assert int(shared.sum()) == 24
    assert torch.equal(shared, layout_from_scores(gate_scores + up_scores, 0.5))


def test_shared_gate_up_layout_is_scale_invariant_per_matrix():
    # Scores from gate and up live on different scales (different weight norms).
    # Scaling one input must not change the result: each is normalized before summing.
    g = torch.Generator().manual_seed(5)
    gate_scores = torch.rand((8, 8), generator=g)
    up_scores = torch.rand((8, 8), generator=g)
    a = shared_gate_up_layout(gate_scores, up_scores, sparsity=0.5)
    b = shared_gate_up_layout(gate_scores * 1000.0, up_scores, sparsity=0.5)
    assert torch.equal(a, b)


def test_shared_gate_up_layout_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        shared_gate_up_layout(torch.rand(8, 8), torch.rand(8, 4), sparsity=0.5)


# ---------------------------------------------------------------- end to end


def test_scores_to_mask_keeps_the_largest_blocks():
    # A weight whose block norms are known: block (i, j) filled with value i*4 + j.
    w = torch.zeros((64, 64))
    for i, j, _ in _blocks(w, BS):
        w[i * BS:(i + 1) * BS, j * BS:(j + 1) * BS] = float(i * 4 + j)
    layout = layout_from_scores(block_magnitude(w, BS, norm="l1"), sparsity=0.75)
    mask = layout_to_mask(layout, BS)
    assert int(layout.sum()) == 4
    # The four largest block values are 12..15, i.e. the whole last block-row.
    assert torch.all(layout[3] == 1) and torch.all(layout[:3] == 0)
    assert torch.all(mask[48:, :] == 1) and torch.all(mask[:48, :] == 0)
