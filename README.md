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
│                reference, the baseline to beat) · blocksparse_v2 (ours)
├── layers/      masks + block-pruning scores · four linear impls (the experimental
│                conditions) · SwiGLU MLP
├── bench/       kernel sweep harness (GEMM microbenchmarks) · roofline model
├── models/      patch sparse MLPs into HF Qwen3-1.7B; one-shot block pruning
├── data/        WikiText-2 / FineWeb-Edu windows, perplexity
└── training/    CUDA-event step timing, metadata-validated checkpoints
scripts/         prune_eval.py (quality study) · train_timing.py (timing loop)
configs/bench/   kernel_sweep.yaml (full grid) · kernel_sweep_quick.yaml (smoke)
docs/            REBUILD_PLAN.md · motivation.md · kernel-notes.md · gpu-session-checklist.md
```

## Setup

```
uv sync                    # CPU dev (macOS fine): package + pytest + ruff
uv sync --extra gpu        # GPU box: adds triton
uv run pytest              # GPU tests self-skip without CUDA
```

## Status and workflow

Scope and order of work are in the plan's
[§12 one-month scope](docs/REBUILD_PLAN.md#12-one-month-scope-2026-10-27--supersedes-8):
the kernel sweep on A100/H100, our own block-sparse kernel
(`blocksparse_v2`) against the vendored Tillet baseline, a one-shot block-pruning
quality study on Qwen3-1.7B, training-step timing, and a report.

Everything is implemented and passes its spec on CPU and on GPU (A100 and H100,
first GPU session 2026-11-04; see the plan's
[§12.6 status](docs/REBUILD_PLAN.md#126-status-after-the-first-gpu-night-2026-11-04)).
Results so far: the kernel sweeps and roofline joins for both GPUs (after the
index-prefetch fix, `blocksparse_v2` at 50% MLP sparsity runs at 0.64–0.74× cuBLAS
time on A100 and 0.77–0.92× on H100 at block 128), training-step timing on H100,
CUDA-graph decode throughput at 1.7B and 8B, and a pruning study that found
one-shot block pruning of Qwen3-1.7B collapses at 50% and is brought back by a
sequential block-row refit plus a short heal; all CSVs are under `results/`. The block-sparse kernel
(`kernels/blocksparse_v2.py`) and the four layer implementations have a pure-torch
backend, so their autograd and checkpoint logic is tested on a laptop (`tests/`);
`tests/gpu/` adds the Triton kernels. Spec tests are never weakened to make code
pass. Lab notes go in [docs/kernel-notes.md](docs/kernel-notes.md); GPU sessions
are run unattended through `scripts/gpu.py`
([docs/gpu-session-checklist.md](docs/gpu-session-checklist.md)).

```
uv run pytest                      # CPU-safe suite (GPU tests self-skip)
uv run pytest tests/gpu            # on a CUDA box with `uv sync --extra gpu`
uv run ruff check .
uv sync --extra research           # transformers + datasets for the model scripts
```

## Attribution

`kernels/blocksparse_tillet.py` is vendored from Philippe Tillet's Triton
library and `kernels/dense_matmul.py` derives from the Triton matmul tutorial
(both MIT — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)). Thanks to
my CS224N project teammate for the collaboration that seeded this work.

## License

Apache 2.0.
