"""The four linear-layer implementations — HAND-IMPLEMENTED, Phase 3.

These are the experimental conditions of the whole project, as one config axis
(docs/REBUILD_PLAN.md §5.2). All four must be numerically equivalent given the
same weights and mask — tests/gpu/test_linear_equivalence.py enforces this.

Common contract
---------------
- Constructor: (in_features, out_features, *, block_size, sparsity, seed,
  device=None, dtype=None). No bias anywhere (Qwen3 MLPs are bias-free).
- forward: input (..., in_features) -> output (..., out_features), i.e. the
  semantics of F.linear(x, weight) with weight of shape (out, in).
- Import Triton-backed kernels *lazily inside methods*, never at module top —
  this module must import cleanly on CPU-only machines (tests/CI run on macOS).

The four implementations
------------------------
"dense"        nn.Linear(bias=False). The cuBLAS/vanilla condition.

"triton_dense" Same math via kernels.dense_matmul inside a custom
               torch.autograd.Function you write:
                 forward:      Y  = X @ W.T
                 grad-input:   dX = dY @ W
                 grad-weight:  dW = dY.T @ X
               (The fair "Triton vs Triton" dense baseline.)

"masked"       Condition B — the IO-*un*aware sparse baseline. Holds a dense
               weight plus a mask buffer built from (block_size, sparsity, seed)
               via layers.masks; computes with (weight * mask) each forward but
               the kernel still loads every block. Sparsity saves nothing here,
               by design.

"io_aware"     Condition C — the intervention. Requirements (Bug 2, plan §4):
               - Holds a dense weight + layout buffer at construction; behaves
                 like "masked" until sparsify() is called.
               - sparsify() is an EXPLICIT one-time step: compresses
                 (weight * mask) into block values compatible with the Tillet
                 kernel's compressed operand format, replaces the parameter,
                 builds the kernel instance. Must be called BEFORE the optimizer
                 is constructed. forward() must never mutate parameters or
                 buffers — no lazy compression (the course repo's in-place
                 weight.data swap on first forward is the anti-pattern).
               - state_dict must round-trip: layout, block_size, sparsity, seed,
                 and a sparsified flag all serialize; loading a checkpoint whose
                 metadata mismatches the module's config must raise, loudly.

Start from the course repo's modules/triton_linear/*.py for the kernel-facing
tensor gymnastics (the 4-D reshapes and BSR values extraction), but redesign the
lifecycle per the io_aware spec above.
"""

from torch import nn

LINEAR_IMPLS = ("dense", "triton_dense", "masked", "io_aware")


def build_linear(
    impl: str,
    in_features: int,
    out_features: int,
    *,
    block_size: int = 64,
    sparsity: float = 0.5,
    seed: int = 0,
    device=None,
    dtype=None,
) -> nn.Module:
    """Factory over the four implementations. The experiment configs select `impl`."""
    if impl == "dense":
        return nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)
    if impl == "triton_dense":
        return TritonDenseLinear(
            in_features, out_features, block_size=block_size, sparsity=sparsity, seed=seed,
            device=device, dtype=dtype,
        )
    if impl == "masked":
        return MaskedTritonLinear(
            in_features, out_features, block_size=block_size, sparsity=sparsity, seed=seed,
            device=device, dtype=dtype,
        )
    if impl == "io_aware":
        return BlockSparseLinear(
            in_features, out_features, block_size=block_size, sparsity=sparsity, seed=seed,
            device=device, dtype=dtype,
        )
    raise ValueError(f"unknown impl {impl!r}; expected one of {LINEAR_IMPLS}")


class TritonDenseLinear(nn.Module):
    """Dense linear via the Triton dense matmul kernel. See module docstring."""

    def __init__(self, in_features, out_features, *, block_size=64, sparsity=0.5, seed=0,
                 device=None, dtype=None):
        super().__init__()
        raise NotImplementedError("hand-implementation pending — see module docstring")


class MaskedTritonLinear(nn.Module):
    """Condition B: sparse weights, IO-unaware execution. See module docstring."""

    def __init__(self, in_features, out_features, *, block_size=64, sparsity=0.5, seed=0,
                 device=None, dtype=None):
        super().__init__()
        raise NotImplementedError("hand-implementation pending — see module docstring")


class BlockSparseLinear(nn.Module):
    """Condition C: sparse weights, IO-aware execution via layout LUT. See module docstring."""

    def __init__(self, in_features, out_features, *, block_size=64, sparsity=0.5, seed=0,
                 device=None, dtype=None):
        super().__init__()
        raise NotImplementedError("hand-implementation pending — see module docstring")

    def sparsify(self) -> None:
        """One-time explicit compression; call before optimizer construction."""
        raise NotImplementedError
