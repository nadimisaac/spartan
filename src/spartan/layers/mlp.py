"""SwiGLU MLP assembled from a chosen linear implementation.

    SwiGLUMLP(hidden_size, intermediate_size, impl, *, block_size, sparsity, seed, ...)
    forward(x) = down_proj( silu(gate_proj(x)) * up_proj(x) )

Submodule names (gate_proj, up_proj, down_proj, act_fn) match HF's Qwen3MLP /
LlamaMLP so models/patch.py can swap this in and copy weights by name.

Layouts. gate_proj and up_proj are (intermediate, hidden); down_proj is
(hidden, intermediate). With shared_gate_up=True (default) gate and up get the
*same* layout: intermediate unit i is dead if its row-block is dropped in either
projection, so a block kept in only one of them is wasted FLOPs and bytes
(layers.masks.shared_gate_up_layout explains the arithmetic). down_proj always
has its own layout; its columns index the intermediate units, its rows the
hidden dims, so there is nothing to share.

Seed scheme (recorded in each layer's checkpoint metadata): gate = seed,
up = seed if shared else seed + 1, down = seed + 2. Pruning-derived layouts are
installed with set_layouts() before sparsify(); the metadata then says
layout_kind="custom" and the seed is informational only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from spartan.layers.linear import build_linear


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, impl, *, block_size=64, sparsity=0.5, seed=0,
                 shared_gate_up=True, device=None, dtype=None, **kwargs):
        super().__init__()
        self.hidden_size, self.intermediate_size = hidden_size, intermediate_size
        self.impl, self.shared_gate_up = impl, shared_gate_up
        common = dict(block_size=block_size, sparsity=sparsity, device=device, dtype=dtype, **kwargs)
        self.gate_proj = build_linear(impl, hidden_size, intermediate_size, seed=seed, **common)
        self.up_proj = build_linear(impl, hidden_size, intermediate_size,
                                    seed=seed if shared_gate_up else seed + 1, **common)
        self.down_proj = build_linear(impl, intermediate_size, hidden_size, seed=seed + 2, **common)
        self.act_fn = F.silu

    def forward(self, x):
        h = self._fused_gate_up(x)
        if h is None:
            h = self._paired_gate_up(x)
        if h is None:
            h = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(h)

    def _paired_gate_up(self, x):
        """gate, up and the activation as one differentiable launch on the v2 kernel, or None.

        The training form of the fused launch (`blocksparse_v2.swiglu_gate_up`): one
        forward launch, one elementwise backward kernel, one input-gradient launch and
        the two weight gradients. Taken with autograd on when both projections are
        sparsified on one layout with the v2 kernel, unless `blocksparse_v2.PAIR_GATE_UP`
        is off (SPARTAN_V2_PAIR=0, the ablation).
        """
        g, u = self.gate_proj, self.up_proj
        if (not torch.is_grad_enabled() or getattr(g, "kernel", None) != "v2"
                or getattr(u, "kernel", None) != "v2" or not g.sparsified or not u.sparsified):
            return None
        from spartan.kernels import blocksparse_v2 as v2

        if not v2.PAIR_GATE_UP or not self._same_layout(g, u):
            return None
        h = v2.swiglu_gate_up(x.reshape(-1, self.hidden_size), g.w_vals, u.w_vals, g._mm)
        return h.view(*x.shape[:-1], self.intermediate_size)

    def _fused_gate_up(self, x):
        """gate, up and the activation in one launch on the decode kernel, or None.

        Taken when autograd is off, both projections are sparsified on one layout with
        the same kernel ("v2" or "cuda"), and the input has at most DECODE_M (16) rows:
        the decode step, where the three separate launches cost about as much as the
        weight bytes. The torch backend takes the same path through its emulation. The
        v2 kernel takes it at any row count (prefill, evaluation) unless
        `blocksparse_v2.PAIR_GATE_UP` is off.
        """
        g, u = self.gate_proj, self.up_proj
        kernel = getattr(g, "kernel", None)
        if (torch.is_grad_enabled() or kernel not in ("v2", "cuda") or getattr(u, "kernel", None) != kernel
                or not g.sparsified or not u.sparsified):
            return None
        x2d = x.reshape(-1, self.hidden_size)
        if kernel == "cuda":
            from spartan.kernels import blocksparse_cuda as module

            extra = {}
        else:
            from spartan.kernels import blocksparse_v2 as module

            extra = {"backend": g.backend}
        if not module.fused_gate_up_supported(x2d, g.block_size) or not self._same_layout(g, u):
            return None
        h = module.fused_gate_up(x2d, g.w_vals, u.w_vals, g._mm.by_col, g.block_size, **extra)
        return h.view(*x.shape[:-1], self.intermediate_size)

    def _same_layout(self, g, u) -> bool:
        """gate and up share one block layout (checked once per layout version, since a
        decode loop calls this per token)."""
        key = (g.layout.data_ptr(), g.layout._version, u.layout.data_ptr(), u.layout._version)
        cached = getattr(self, "_same_layout_cache", None)
        if cached is None or cached[0] != key:
            same = g.layout.shape == u.layout.shape and bool(torch.equal(g.layout, u.layout))
            self._same_layout_cache = (key, same)
        return self._same_layout_cache[1]

    # -- sparse lifecycle, forwarded to whichever projections support it ------------------

    def sparse_projections(self):
        return [m for m in (self.gate_proj, self.up_proj, self.down_proj) if hasattr(m, "set_layout")]

    def set_layouts(self, gate_up_layout, down_layout, kind="custom", up_layout=None):
        """Install pruning-derived layouts. up_layout defaults to gate_up_layout (shared)."""
        if not hasattr(self.gate_proj, "set_layout"):
            raise RuntimeError(f"impl={self.impl!r} has no layouts to set")
        self.gate_proj.set_layout(gate_up_layout, kind)
        self.up_proj.set_layout(gate_up_layout if up_layout is None else up_layout, kind)
        self.down_proj.set_layout(down_layout, kind)

    def sparsify(self):
        for m in (self.gate_proj, self.up_proj, self.down_proj):
            if hasattr(m, "sparsify"):
                m.sparsify()
