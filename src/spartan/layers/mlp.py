"""SwiGLU MLP assembled from a chosen linear implementation — HAND-IMPLEMENTED, Phase 3.

Contract:
    SwiGLUMLP(hidden_size, intermediate_size, impl, *, block_size, sparsity, seed)

    forward(x) = down( silu(gate(x)) * up(x) )

where gate, up: hidden -> intermediate and down: intermediate -> hidden are all
built through layers.linear.build_linear(impl, ...) with bias=False and
*independent layouts* (derive per-projection seeds from the base seed, e.g.
seed, seed+1, seed+2 — document the scheme; checkpoint metadata depends on it).

This must be shape- and semantics-compatible with HF's Llama-style MLP module
(Qwen3's mlp submodule) so models/patch.py (Phase 4) can swap it in directly.
Expose sparsify() that forwards to any io_aware projections.
"""

from torch import nn


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, impl, *, block_size=64, sparsity=0.5, seed=0,
                 device=None, dtype=None):
        super().__init__()
        raise NotImplementedError("hand-implementation pending — see module docstring")
