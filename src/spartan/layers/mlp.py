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
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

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
