"""Block-sparse layout and mask generation.

Specification (tests/test_masks.py is the executable version of this contract):

- A *layout* is the block-level sparsity pattern: an int64 tensor of shape
  (out_features // block_size, in_features // block_size) with entries in {0, 1}.
  1 = block is kept (dense compute), 0 = block is skipped (never loaded).
- A *mask* is the element-level expansion of a layout: float tensor of shape
  (out_features, in_features), each layout entry repeated block_size times along
  both dimensions.
- Generation is Bernoulli with keep-probability (1 - sparsity), drawn from a
  torch.Generator seeded with `seed`: same (shape, block_size, sparsity, seed)
  must reproduce the identical layout on every call, on every machine. The seed
  is a *parameter* — never hardcode it (the course repo hardcoded 11711; see
  docs/REBUILD_PLAN.md §4, the checkpoint bug: checkpoint validity depends on this metadata).
- Raise ValueError if out_features or in_features is not divisible by block_size.

Two ways to get a layout:

1. generate_block_layout: seeded Bernoulli. The random-mask condition. Approximate
   kept fraction, no row/column keep guarantee (see its docstring).
2. layout_from_scores + a block scoring function: one-shot pruning of pretrained
   weights. Exact kept count (top-k per matrix). Scorers: block_magnitude (no
   data), block_wanda (needs input activation norms from a calibration pass),
   block_saliency (needs the loss gradient w.r.t. the weight). All scorers return
   float32 (N/bs, K/bs), higher = keep, and share one reduction, block_sum.

SwiGLU note: Qwen3's MLP is down(silu(gate(x)) * up(x)). gate and up should share
one layout, because intermediate unit i is dead if its row-block is dropped in
*either* projection; use shared_gate_up_layout(gate_scores, up_scores, sparsity)
to derive it from the two matrices' combined scores. down gets its own layout
(its columns index the intermediate units; its rows are the model's hidden dims).
"""

import torch


def _block_grid(out_features: int, in_features: int, block_size: int) -> tuple[int, int]:
    """Return (row_blocks, col_blocks), or raise ValueError if a dim is not block-divisible.

    Divisibility is a hard requirement rather than something to pad around: the
    kernels index weights as whole (block_size x block_size) tiles, and a ragged
    edge would need a masked tail path in every kernel. Qwen3-1.7B's dims
    (2048, 6144) divide by every block size we sweep (16..128), so nothing is lost.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if out_features % block_size or in_features % block_size:
        raise ValueError(
            f"out_features={out_features} and in_features={in_features} must both be "
            f"divisible by block_size={block_size}"
        )
    return out_features // block_size, in_features // block_size


def generate_block_layout(
    out_features: int,
    in_features: int,
    block_size: int,
    sparsity: float,
    seed: int,
) -> torch.Tensor:
    """Return a seeded random int64 {0,1} layout of shape (out//block_size, in//block_size).

    Each block is kept independently with probability (1 - sparsity): a Bernoulli
    draw, so the *realized* kept fraction is only approximately (1 - sparsity).
    That is the random-mask condition of the course project, reproduced on
    purpose; when exact kept-block counts matter (comparing criteria at equal
    FLOPs) use layout_from_scores, which does top-k.

    Determinism: the draw comes from a CPU torch.Generator seeded with `seed`,
    never from the global RNG, so the same (shape, block_size, sparsity, seed)
    reproduces the same layout regardless of what else the process has sampled
    and regardless of which GPU (if any) is present. Checkpoint metadata stores
    these four values and rebuilds the layout from them on load.

    No row/column keep guarantee: a layout row of all zeros makes that whole
    output-channel block identically zero. We allow it (the vendored kernel
    handles empty rows: the reduction loop simply runs zero times) because
    forcing a keep would bias the realized sparsity and complicate the
    determinism story. The sparse layers validate that at least one block is
    kept overall, which is the only case the kernels cannot represent.
    """
    rows, cols = _block_grid(out_features, in_features, block_size)
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError(f"sparsity must be in [0, 1], got {sparsity}")
    g = torch.Generator(device="cpu").manual_seed(seed)
    # uniform(0,1) < keep_prob is a Bernoulli(keep_prob) draw, written out so the
    # sampling is transparent and independent of torch.bernoulli's implementation.
    keep = torch.rand((rows, cols), generator=g) < (1.0 - sparsity)
    return keep.to(torch.int64)


def layout_to_mask(layout: torch.Tensor, block_size: int) -> torch.Tensor:
    """Expand a (rows, cols) layout to a float32 element mask of shape (rows*bs, cols*bs).

    Each layout entry is repeated block_size times along both dims, so element
    (i, j) of the mask equals layout[i // block_size, j // block_size]. Two calls
    to repeat_interleave do exactly that and keep the result contiguous, which
    `weight * mask` needs. The mask stays on the layout's device; callers cast
    to the weight's dtype (the test does `.to(device, dtype)`).

    This is the IO-*unaware* view of the layout: the masked condition multiplies
    the dense weight by it every forward, so every zero block is still computed
    and loaded. The IO-aware path never materializes it; it compresses the kept
    blocks instead.
    """
    if layout.dim() != 2:
        raise ValueError(f"layout must be 2-D (row_blocks, col_blocks), got shape {tuple(layout.shape)}")
    return (
        layout.to(torch.float32)
        .repeat_interleave(block_size, dim=0)
        .repeat_interleave(block_size, dim=1)
    )


# ----------------------------------------------------------------------------------
# Scoring -> layout (one-shot block pruning). Spec: tests/test_block_scores.py.
# ----------------------------------------------------------------------------------


def layout_from_scores(scores: torch.Tensor, sparsity: float, selection: str = "matrix") -> torch.Tensor:
    """Keep exactly the round((1 - sparsity) * numel) highest-scoring blocks.

    selection="matrix": one top-k over all blocks (default, see below).
    selection="row": a top-k per block-row, each row keeping round((1-s) * cols)
    blocks. This is Wanda's "per-output" comparison group at block granularity
    (the paper shows per-layer comparison is far worse than per-output for LLMs),
    and it gives every block-row the same block count, which balances the kernel's
    grid. First measured 2026-11-04: with per-matrix selection, 50% block pruning
    of Qwen3-1.7B collapsed to ppl 1e4-1e8 for every criterion.

    Returns an int64 {0,1} layout with the same shape as `scores`. Unlike
    generate_block_layout this is exact, not Bernoulli: every criterion in the
    pruning study (random, magnitude, wanda, saliency) is compared at the same
    sparsity, and a difference of a few percent in kept blocks would be a FLOP
    difference, not a criterion difference. For a *random* layout with exact
    counts, pass random scores through this function instead of using the
    Bernoulli generator.

    Selection is a per-matrix top-k over all blocks (not per block-row), so a
    whole output-channel block can be dropped if every block in its row scores
    low. That is deliberate: for block pruning the FLOP budget is global to the
    matrix and the kernel skips blocks wherever they are.

    Ties are broken by block index via a stable descending sort, so the layout
    is a deterministic function of (scores, sparsity). torch.topk makes no such
    promise, which is why it is not used here.
    """
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError(f"sparsity must be in [0, 1], got {sparsity}")
    if scores.dim() != 2:
        raise ValueError(f"scores must be 2-D (row_blocks, col_blocks), got {tuple(scores.shape)}")
    if selection == "row":
        rows, cols = scores.shape
        k = int(round((1.0 - sparsity) * cols))
        order = torch.argsort(scores.detach().to(torch.float32), dim=1, descending=True, stable=True)
        layout = torch.zeros((rows, cols), dtype=torch.int64, device=scores.device)
        layout.scatter_(1, order[:, :k], 1)
        return layout
    if selection != "matrix":
        raise ValueError(f"selection must be 'matrix' or 'row', got {selection!r}")
    n = scores.numel()
    k = int(round((1.0 - sparsity) * n))
    flat = scores.detach().to(torch.float32).flatten()
    order = torch.argsort(flat, descending=True, stable=True)
    layout = torch.zeros(n, dtype=torch.int64, device=scores.device)
    layout[order[:k]] = 1
    return layout.view_as(scores)


def block_sum(elementwise: torch.Tensor, block_size: int) -> torch.Tensor:
    """Sum a (N, K) elementwise-importance tensor over each (block x block) tile -> (N/bs, K/bs).

    This is the one reduction every block criterion shares: compute an importance
    per element, then add it up per block. The reshape to (rows, bs, cols, bs) and
    sum over the two bs axes is a view + one reduction, so it is cheap even for
    the 6144 x 2048 Qwen3 projections. Accumulates in float32.
    """
    rows, cols = _block_grid(elementwise.shape[0], elementwise.shape[1], block_size)
    return (
        elementwise.detach()
        .to(torch.float32)
        .view(rows, block_size, cols, block_size)
        .sum(dim=(1, 3))
    )


def block_magnitude(weight: torch.Tensor, block_size: int, norm: str = "l1") -> torch.Tensor:
    """Per-block weight norm, float32 of shape (N/bs, K/bs). Higher = keep.

    norm="l1"  -> sum |w| over the block
    norm="fro" -> sqrt(sum w^2) over the block (Frobenius)

    Magnitude pruning is the zero-cost criterion: it needs no data, no forward
    pass, no gradients. Plan §6.4(b) picked it as the default for headline runs
    before the data-driven criteria below existed; the pruning study decides
    whether it holds up at block granularity.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2-D (out, in), got {tuple(weight.shape)}")
    if norm == "l1":
        return block_sum(weight.abs(), block_size)
    if norm == "fro":
        return block_sum(weight.to(torch.float32).square(), block_size).sqrt()
    raise ValueError(f"norm must be 'l1' or 'fro', got {norm!r}")


def block_wanda(weight: torch.Tensor, input_act_norms: torch.Tensor, block_size: int) -> torch.Tensor:
    """Per-block Wanda score: sum over the block of |w_ij| * ||x_j||_2. Float32 (N/bs, K/bs).

    Wanda (Sun et al., 2023, "A Simple and Effective Pruning Approach for LLMs")
    scores each weight by its magnitude times the L2 norm of the input feature it
    multiplies, measured over a calibration set. The point is that LLM activations
    have a few outlier features with huge norms; weights on those features matter
    far more than their magnitude alone suggests. `input_act_norms` has shape (K,),
    one norm per input feature, and comes from a calibration forward pass that
    accumulates sum of squares of each MLP input feature over all tokens.

    Difference from the paper: Wanda compares scores within each output row and
    prunes per row. Here scores are summed per block and the layout is chosen by
    a per-matrix top-k (layout_from_scores). With unit activation norms this
    reduces exactly to L1 block magnitude.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2-D (out, in), got {tuple(weight.shape)}")
    if input_act_norms.shape != (weight.shape[1],):
        raise ValueError(
            f"input_act_norms must have shape (in_features,) = ({weight.shape[1]},), "
            f"got {tuple(input_act_norms.shape)}"
        )
    norms = input_act_norms.detach().to(weight.device, torch.float32)
    return block_sum(weight.to(torch.float32).abs() * norms[None, :], block_size)


def block_saliency(weight: torch.Tensor, grad: torch.Tensor, block_size: int) -> torch.Tensor:
    """Per-block first-order saliency: sum over the block of |g_ij * w_ij|. Float32 (N/bs, K/bs).

    Setting w_ij to zero changes the loss by about -g_ij * w_ij to first order
    (Taylor expansion of the loss around the current weights; the Optimal Brain
    Damage lineage, Molchanov et al. 2017 for the |g*w| form). Summing the absolute
    values over a block is a conservative estimate of how much the block matters:
    it ignores cancellation between elements. `grad` is the loss gradient w.r.t.
    `weight`, accumulated over the same calibration batches as Wanda's norms.
    """
    if weight.shape != grad.shape or weight.dim() != 2:
        raise ValueError(
            f"weight and grad must be the same 2-D shape, got {tuple(weight.shape)} and "
            f"{tuple(grad.shape)}"
        )
    return block_sum((weight.to(torch.float32) * grad.to(weight.device, torch.float32)).abs(),
                     block_size)


def shared_gate_up_layout(
    gate_scores: torch.Tensor, up_scores: torch.Tensor, sparsity: float, selection: str = "matrix"
) -> torch.Tensor:
    """One layout for both SwiGLU input projections, from per-matrix-normalized summed scores.

    Why gate and up should share a layout: the MLP computes
    down(silu(gate(x)) * up(x)). Intermediate unit i is the product of gate row i
    and up row i. If a block of gate's row i is dropped but the matching block of
    up's row i is kept, the kept block's FLOPs and bytes are spent on a unit whose
    other factor has lost that input slice anyway. With independent layouts at
    sparsity s, a block survives in *both* with probability (1-s)^2, so the
    effective per-unit damage is worse than s suggests. A shared layout spends the
    block budget where both factors agree it matters, and lets the kernel reuse one
    lookup table for both projections.

    Scores from the two matrices live on different scales (different weight
    norms, different activation statistics), so each is divided by its own mean
    before summing. That makes the combination scale-invariant per matrix:
    multiplying gate_scores by a constant does not change the layout. The sum
    (rather than min or max) ranks a block by its total contribution to the unit.
    """
    if gate_scores.shape != up_scores.shape or gate_scores.dim() != 2:
        raise ValueError(
            f"gate_scores and up_scores must be the same 2-D shape, got "
            f"{tuple(gate_scores.shape)} and {tuple(up_scores.shape)}"
        )

    def _normalized(s: torch.Tensor) -> torch.Tensor:
        s = s.detach().to(torch.float32)
        mean = s.mean()
        return s / mean if mean > 0 else s

    return layout_from_scores(_normalized(gate_scores) + _normalized(up_scores), sparsity, selection)
