# spartan

IO-aware block-sparse MLPs for transformers.

Sparsifying MLP weights cuts FLOPs, but a sparsity-oblivious kernel still loads
every zero block from HBM, so wall-clock time doesn't follow the math. This
project builds block-sparse Triton kernels whose memory traffic scales with the
surviving blocks — the FlashAttention idea, pointed at the MLP — and measures
when that pays on real hardware (A100 vs. H100, training vs. decode). It grew
out of a Stanford CS224N course project ("SpeedyMLP"); see
[docs/motivation.md](docs/motivation.md) for the prior results and
[docs/REBUILD_PLAN.md](docs/REBUILD_PLAN.md) for the full research plan.

## Layout

```
src/spartan/
├── kernels/     dense_matmul (fair dense baseline) · blocksparse_tillet (vendored
│                reference, the baseline to beat) · blocksparse_v2 (ours — Phase 2)
├── layers/      masks · four linear impls (the experimental conditions) · SwiGLU MLP
├── bench/       B1 GEMM sweep harness · roofline model
├── models/      Phase 4: patch sparse MLPs into HF Qwen3 (empty by design)
├── data/        Phase 5: FineWeb-Edu (empty by design)
└── training/    Phase 5: loop, timing, checkpoints (empty by design)
```

## Setup

```
uv sync                    # CPU dev (macOS fine): package + pytest + ruff
uv sync --extra gpu        # GPU box: adds triton
uv run pytest              # GPU tests self-skip without CUDA
```

## The hand-implementation workflow

The learning-critical code is deliberately unimplemented: stubs carry the full
spec in their docstrings, and the tests are the executable version of each spec,
marked `xfail(raises=NotImplementedError)`. While a stub raises, the suite stays
green; implement it and passing tests surface as `XPASS` (then delete the xfail
mark); implement it *wrong* and the tests fail loudly.

Implementation order (see the plan §8):

1. `layers/masks.py` + `bench/roofline.py` — warm-ups; specs in `tests/`
2. Wire `tillet_dds` into `bench/gemm_bench.py`, run the B1 sweep on A100/H100
3. `kernels/blocksparse_v2.py` — the main event; design brief in the module
4. `layers/linear.py` + `layers/mlp.py` — spec in `tests/gpu/test_linear_equivalence.py`

Lab notes go in [docs/kernel-notes.md](docs/kernel-notes.md).

## Attribution

`kernels/blocksparse_tillet.py` is vendored from Philippe Tillet's Triton
library and `kernels/dense_matmul.py` derives from the Triton matmul tutorial
(both MIT — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)). Thanks to
my CS224N project teammate for the collaboration that seeded this work.

## License

Apache 2.0.
