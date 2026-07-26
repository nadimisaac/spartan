"""Block-sparse layout and mask generation — HAND-IMPLEMENTED, Phase 1/3.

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
  docs/REBUILD_PLAN.md §4, Bug 2: checkpoint validity depends on this metadata).
- Raise ValueError if out_features or in_features is not divisible by block_size.

Design decisions left to you (document your choice in the docstring when you
implement):
- Whether to guarantee at least one kept block per layout row/column (an all-zero
  row makes that output channel identically zero; the course code allowed it).
- Whether magnitude-based layouts (§6.4 of the plan) live here as a second
  generator function or in a separate module.
"""

import torch


def generate_block_layout(
    out_features: int,
    in_features: int,
    block_size: int,
    sparsity: float,
    seed: int,
) -> torch.Tensor:
    """Return an int64 {0,1} layout of shape (out_features//block_size, in_features//block_size)."""
    raise NotImplementedError("hand-implementation pending — see module docstring")


def layout_to_mask(layout: torch.Tensor, block_size: int) -> torch.Tensor:
    """Expand a layout to a float element mask of shape (out_features, in_features)."""
    raise NotImplementedError("hand-implementation pending — see module docstring")
