"""spartan — IO-aware block-sparse MLPs for transformers.

Import note: `spartan.kernels.*` requires triton (Linux + CUDA). Everything else
imports cleanly on CPU-only machines; keep it that way by importing kernels
lazily inside functions.
"""

__version__ = "0.1.0"
