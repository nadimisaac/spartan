"""spartan's own block-sparse matmul kernel.

This module is deliberately empty of implementation. It is the centerpiece of the
project: a modern Triton block-sparse matmul written from scratch, validated by
the test/bench harness, and measured against `blocksparse_tillet` (the
baseline to beat) and cuBLAS.

Design brief
============

API contract
------------
Mirror the `matmul` class interface of `blocksparse_tillet` exactly
(`matmul(layout, block, mode, device)` -> callable on 4-D tensors), so that
tests/gpu/test_blocksparse_tillet.py can be re-pointed at this module and the
bench harness can register it as another op with zero glue changes.

Milestones (each one is a kernel-notes entry and a benchmark run)
-----------------------------------------------------------------
Forward kernel. DDS (dense = dense x sparse) forward, correctness-first: dense X times block-sparse W using a
    row-pointer/column-index LUT you design yourself (don't copy Tillet's
    increment-table encoding — design your own, then compare the two).
    Grouped/swizzled program ordering for L2 reuse, fp32 accumulation.
Backward kernels. DSD + SDD so the autograd Function covers grad-input and grad-weight;
    training-capable end to end.
Tile autotuning. Config space keyed on (K, BLOCK) — this fixes the
    block-size cliff; tiles/warps/stages must scale with block size so blocksize=128
    doesn't fall off a cliff. Add H100-flavored configs (wider tiles, more
    stages, num_warps 8).
Hopper features (cut from the one-month scope): TMA via tensor descriptors for the dense operand,
    persistent-kernel variant. This is the "does IO-awareness come back on
    H100?" experiment.
SwiGLU fusion (cut from the one-month scope): fuse silu(gate) * up into the sparse matmuls — no
    existing block-sparse library targets SwiGLU; candidate novelty for the
    paper.

References
----------
- Triton matmul tutorial (grouped ordering):
  https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
- Vendored baseline: src/spartan/kernels/blocksparse_tillet.py
- MegaBlocks (MoE as block-sparse matmul): https://arxiv.org/abs/2211.15841
- FlashAttention (IO-aware motivation, sparse-MLP remark): https://arxiv.org/abs/2205.14135
"""


class matmul:  # lowercase mirrors the vendored class name/interface on purpose
    def __init__(self, layout, block, mode, device, trans_a=False, trans_b=False, trans_c=False):
        raise NotImplementedError("hand-implementation pending — see module docstring, forward kernel")
