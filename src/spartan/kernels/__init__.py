"""Triton kernels. Requires triton — import these modules lazily on CPU-only machines.

- dense_matmul:        autotuned dense Triton matmul (fair dense baseline)
- blocksparse_tillet:  vendored IO-aware block-sparse matmul (baseline to beat)
- blocksparse_v2:      our own kernel (hand-implemented, Phase 2)
"""
