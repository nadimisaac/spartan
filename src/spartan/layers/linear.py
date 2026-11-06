"""The four linear-layer implementations: the experimental conditions as one config axis.

All four compute F.linear(x, W) semantics, W of shape (out, in), no bias (Qwen3's
MLPs are bias-free), and must agree numerically given the same weights and mask
(tests/gpu/test_linear_equivalence.py; the same checks run on CPU through the
kernels' torch backends in tests/test_layers_cpu.py).

"dense"        nn.Linear(bias=False). cuBLAS. The vanilla condition.
"triton_dense" Same math through kernels.dense_matmul in a small autograd Function.
               The fair "Triton vs Triton" dense baseline.
"masked"       The IO-unaware sparse baseline: dense weight times a block mask every
               forward, run through the *dense* Triton kernel. Sparsity deletes
               FLOPs on paper and nothing in practice: every zero block is still
               loaded and multiplied. Any speedup of "io_aware" over this is the
               IO effect alone.
"io_aware"     The intervention: after an explicit sparsify(), the weight lives in
               compressed block form and the block-sparse kernel skips zero blocks
               in forward and both backward passes.

Lifecycle of the sparse layers (the checkpoint bug, plan §4)
------------------------------------------------------------
- At construction the layout is either generated from (block_size, sparsity, seed)
  or installed later with set_layout() from a pruning criterion (layers.masks).
- BlockSparseLinear.sparsify() is the one deliberate structural change: it
  compresses weight * mask into `w_vals` (1, nnz, bs, bs), drops the dense weight,
  and builds the kernel object. Call it before constructing the optimizer. forward()
  never mutates parameters or buffers.
- state_dict carries the layout as a buffer and {block_size, sparsity, seed,
  layout_kind, sparsified, kernel} as extra state. Loading validates all of it
  against the receiving module's config and raises on any mismatch. Loading a
  sparsified checkpoint into a fresh module sparsifies the module first, so the
  parameter shapes line up; that is the one structural change load may make, and
  it is driven by the checkpoint's own metadata.

Kernel selection for io_aware: `kernel="v2"` (ours, default), `"tillet"` (the
vendored oracle) or `"cuda"` (the CUDA extension on v2's storage, with v2's Triton
kernels for the products it does not cover yet). `backend="torch"` runs the v2
pure-torch emulation (CPU tests only). Triton-backed kernels are imported lazily inside methods, never at module
top: this module imports on CPU-only machines.
"""

from __future__ import annotations

import os

import torch
from torch import nn

from spartan.layers.masks import _block_grid, generate_block_layout, layout_to_mask

LINEAR_IMPLS = ("dense", "triton_dense", "masked", "io_aware")
SPARSE_KERNELS = ("v2", "tillet", "cuda")
DEFAULT_SPARSE_KERNEL = os.environ.get("SPARTAN_SPARSE_KERNEL", "v2")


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
    **kwargs,
) -> nn.Module:
    """Factory over the four implementations. The experiment configs select `impl`.

    `kwargs` (kernel=, backend=) reach the sparse implementations only.
    """
    if impl == "dense":
        return nn.Linear(in_features, out_features, bias=False, device=device, dtype=dtype)
    if impl == "triton_dense":
        return TritonDenseLinear(in_features, out_features, device=device, dtype=dtype,
                                 backend=kwargs.get("backend", "triton"))
    common = dict(block_size=block_size, sparsity=sparsity, seed=seed, device=device, dtype=dtype)
    if impl == "masked":
        return MaskedTritonLinear(in_features, out_features, **common,
                                  backend=kwargs.get("backend", "triton"))
    if impl == "io_aware":
        return BlockSparseLinear(in_features, out_features, **common, **kwargs)
    raise ValueError(f"unknown impl {impl!r}; expected one of {LINEAR_IMPLS}")


# ---------------------------------------------------------------------------------
# Dense Triton matmul as an autograd Function
# ---------------------------------------------------------------------------------


def _dense_mm(a: torch.Tensor, b: torch.Tensor, backend: str) -> torch.Tensor:
    """a (M, K) @ b (K, N); b may be a transposed view. Triton kernel or torch fallback."""
    if backend == "torch":
        return a @ b
    from spartan.kernels.dense_matmul import matmul  # lazy: triton required

    return matmul(a.contiguous(), b)


class _LinearFn(torch.autograd.Function):
    """y = x @ W^T with dx = dy @ W and dW = dy^T @ x, each one dense matmul call."""

    @staticmethod
    def forward(ctx, x2d, weight, backend):
        ctx.save_for_backward(x2d, weight)
        ctx.backend = backend
        return _dense_mm(x2d, weight.t(), backend)

    @staticmethod
    def backward(ctx, dy):
        x2d, weight = ctx.saved_tensors
        dx = _dense_mm(dy, weight, ctx.backend) if ctx.needs_input_grad[0] else None
        dw = _dense_mm(dy.t(), x2d, ctx.backend) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def _linear_2d(x: torch.Tensor, weight: torch.Tensor, backend: str) -> torch.Tensor:
    """Apply _LinearFn over the leading dims of x: (..., in) -> (..., out)."""
    lead = x.shape[:-1]
    y = _LinearFn.apply(x.reshape(-1, x.shape[-1]), weight, backend)
    return y.view(*lead, weight.shape[0])


class TritonDenseLinear(nn.Module):
    """Dense linear via the Triton dense matmul kernel."""

    def __init__(self, in_features, out_features, *, device=None, dtype=None, backend="triton"):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.backend = backend
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)  # nn.Linear's default init

    def forward(self, x):
        return _linear_2d(x, self.weight, self.backend)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias=False"


# ---------------------------------------------------------------------------------
# Shared sparse-layer base: layout buffer + metadata validation
# ---------------------------------------------------------------------------------


class _SparseLinearBase(nn.Module):
    """Holds a block layout and the metadata that makes a checkpoint self-describing."""

    def __init__(self, in_features, out_features, *, block_size, sparsity, seed, device=None,
                 dtype=None):
        super().__init__()
        _block_grid(out_features, in_features, block_size)  # raises on indivisible dims
        self.in_features, self.out_features = in_features, out_features
        self.block_size, self.sparsity, self.seed = int(block_size), float(sparsity), int(seed)
        self.layout_kind = "random"
        layout = generate_block_layout(out_features, in_features, block_size, sparsity, seed)
        self.register_buffer("layout", layout.to(device))
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    # -- layout --------------------------------------------------------------------

    def set_layout(self, layout: torch.Tensor, kind: str = "custom") -> None:
        """Install a layout from a pruning criterion (layers.masks.layout_from_scores).

        Must happen before sparsify(). `kind` is recorded in the checkpoint metadata
        so a loaded model knows its layout did not come from (seed, sparsity).
        """
        if getattr(self, "sparsified", False):
            raise RuntimeError("set_layout() must be called before sparsify()")
        if tuple(layout.shape) != tuple(self.layout.shape):
            raise ValueError(f"layout shape {tuple(layout.shape)} != {tuple(self.layout.shape)}")
        self.layout.copy_(layout.to(self.layout.device, torch.int64))
        self.layout_kind = kind

    def mask(self) -> torch.Tensor:
        return layout_to_mask(self.layout, self.block_size).to(self.weight.dtype)

    # -- metadata ------------------------------------------------------------------

    def _metadata(self) -> dict:
        return {
            "block_size": self.block_size,
            "sparsity": self.sparsity,
            "seed": self.seed,
            "layout_kind": self.layout_kind,
            "in_features": self.in_features,
            "out_features": self.out_features,
        }

    def _check_metadata(self, meta: dict) -> None:
        mine = self._metadata()
        for k in ("block_size", "sparsity", "seed", "in_features", "out_features"):
            if meta.get(k) != mine[k]:
                raise ValueError(
                    f"checkpoint {k}={meta.get(k)!r} does not match module {k}={mine[k]!r}"
                )

    def get_extra_state(self):
        return self._metadata()

    def set_extra_state(self, state):
        self._check_metadata(state)
        self.layout_kind = state.get("layout_kind", "random")


# ---------------------------------------------------------------------------------
# Condition B: masked (IO-unaware)
# ---------------------------------------------------------------------------------


class MaskedTritonLinear(_SparseLinearBase):
    """Sparse weights, IO-unaware execution: (weight * mask) through the dense Triton kernel."""

    def __init__(self, in_features, out_features, *, block_size=64, sparsity=0.5, seed=0,
                 device=None, dtype=None, backend="triton"):
        super().__init__(in_features, out_features, block_size=block_size, sparsity=sparsity,
                         seed=seed, device=device, dtype=dtype)
        self.backend = backend
        self.register_buffer("_mask", self.mask(), persistent=False)

    def set_layout(self, layout, kind="custom"):
        super().set_layout(layout, kind)
        self._mask = self.mask()

    def set_extra_state(self, state):
        super().set_extra_state(state)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._mask = self.mask()  # layout buffer may have changed

    def forward(self, x):
        # The mask multiply is the point: it is what the course project's condition B
        # did, and the dense kernel below cannot tell a zero block from a nonzero one.
        return _linear_2d(x, self.weight * self._mask, self.backend)


# ---------------------------------------------------------------------------------
# Condition C: io_aware (block-sparse kernel)
# ---------------------------------------------------------------------------------


def compress_weight(weight_masked: torch.Tensor, layout: torch.Tensor, block_size: int) -> torch.Tensor:
    """(out, in) masked weight -> (1, nnz, bs, bs) blocks of W^T in row-major order over layout^T.

    The kernels compute X @ B with B = W^T (in x out), so the sparse operand is B's
    layout (layout^T) and B's kept blocks. Both the vendored and the v2 kernel use
    this format.
    """
    layout_t = layout.t().contiguous()
    rows, cols = layout_t.shape
    w_t = weight_masked.t().contiguous()
    tiles = w_t.view(rows, block_size, cols, block_size).permute(0, 2, 1, 3)
    return tiles[layout_t.bool()].contiguous().unsqueeze(0)


def decompress_weight(w_vals: torch.Tensor, layout: torch.Tensor, block_size: int) -> torch.Tensor:
    """Inverse of compress_weight: (1, nnz, bs, bs) -> dense (out, in) with zeros off-layout."""
    layout_t = layout.t().contiguous()
    rows, cols = layout_t.shape
    w_t = torch.zeros((rows * block_size, cols * block_size), dtype=w_vals.dtype, device=w_vals.device)
    tiles = w_t.view(rows, block_size, cols, block_size).permute(0, 2, 1, 3)
    tiles[layout_t.bool()] = w_vals[0]
    return w_t.t().contiguous()


class BlockSparseLinear(_SparseLinearBase):
    """Sparse weights, IO-aware execution via the block-sparse kernel after sparsify()."""

    def __init__(self, in_features, out_features, *, block_size=64, sparsity=0.5, seed=0,
                 device=None, dtype=None, kernel=DEFAULT_SPARSE_KERNEL, backend="triton"):
        super().__init__(in_features, out_features, block_size=block_size, sparsity=sparsity,
                         seed=seed, device=device, dtype=dtype)
        if kernel not in SPARSE_KERNELS:
            raise ValueError(f"kernel must be one of {SPARSE_KERNELS}, got {kernel!r}")
        self.kernel = kernel
        self.backend = backend
        self.sparsified = False
        self.w_vals = None  # nn.Parameter after sparsify()
        self._mm = None

    # -- lifecycle -------------------------------------------------------------------

    def sparsify(self) -> None:
        """One-time explicit compression; call before optimizer construction."""
        if self.sparsified:
            return
        if int(self.layout.sum()) == 0:
            raise ValueError("layout keeps no blocks; the block-sparse kernel cannot represent it")
        with torch.no_grad():
            vals = compress_weight(self.weight * self.mask(), self.layout, self.block_size)
        self.w_vals = nn.Parameter(vals)
        del self.weight  # the dense parameter is gone for good; forward never recreates it
        self._build_kernel()
        self.sparsified = True

    def _build_kernel(self) -> None:
        layout_t = self.layout.t().contiguous().unsqueeze(0)
        device = self.w_vals.device
        if self.kernel == "tillet":
            from spartan.kernels.blocksparse_tillet import matmul  # lazy: triton required

            self._mm = matmul(layout_t.to(device), self.block_size, "dds", device)
        elif self.kernel == "cuda":
            from spartan.kernels.blocksparse_cuda import matmul

            self._mm = matmul(layout_t, self.block_size, "dds", device, backend=self.backend)
        else:
            from spartan.kernels.blocksparse_v2 import matmul

            self._mm = matmul(layout_t, self.block_size, "dds", device, backend=self.backend)

    def dense_weight(self) -> torch.Tensor:
        """The effective (out, in) weight, for audits and tests. Zero off-layout."""
        if self.sparsified:
            return decompress_weight(self.w_vals.detach(), self.layout, self.block_size)
        return (self.weight * self.mask()).detach()

    # -- forward -------------------------------------------------------------------------

    def forward(self, x):
        if not self.sparsified:
            # Behaves exactly like the masked condition until sparsify() is called.
            return _linear_2d(x, self.weight * self.mask(), self.backend)
        lead = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        y = self._mm(x2d.view(1, 1, *x2d.shape), self.w_vals)
        return y.view(*lead, self.out_features)

    # -- checkpointing -------------------------------------------------------------------

    def _metadata(self) -> dict:
        return {**super()._metadata(), "sparsified": self.sparsified, "kernel": self.kernel}

    def set_extra_state(self, state):
        super().set_extra_state(state)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Validate metadata before any tensor is copied, so a mismatched checkpoint
        # fails on the real reason (sparsity/block/seed) rather than on a shape error.
        meta = state_dict.get(prefix + "_extra_state")
        if meta is None:
            raise ValueError("checkpoint has no sparse-layer metadata; refusing to load")
        self._check_metadata(meta)
        if meta.get("sparsified") and not self.sparsified:
            # The checkpoint's layout decides which blocks exist; install it, then compress.
            if prefix + "layout" in state_dict:
                self.set_layout(state_dict[prefix + "layout"], meta.get("layout_kind", "random"))
            self.sparsify()
        elif not meta.get("sparsified") and self.sparsified:
            raise ValueError("cannot load an unsparsified checkpoint into a sparsified module")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        if self.sparsified:
            self._build_kernel()  # layout buffer was just loaded; rebuild the LUT from it

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"block_size={self.block_size}, sparsity={self.sparsity}, kernel={self.kernel}, "
                f"sparsified={self.sparsified}")
