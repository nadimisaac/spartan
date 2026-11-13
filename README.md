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

Everything is implemented and passes its spec on CPU and on GPU (A100 and H100;
see the plan's
[§12.6 status](docs/REBUILD_PLAN.md#126-status-after-the-first-gpu-night-2026-11-04)
after the first GPU night and
[§12.7](docs/REBUILD_PLAN.md#127-status-after-the-kernel-night-2026-11-05) after the
kernel night). Results so far: the kernel sweeps and roofline joins for both GPUs; a
product-by-product budget of the MLP under a steady-state paired timer (at 50% MLP
sparsity the nine matrix products of a Qwen3-1.7B MLP take 0.67–0.71× the cuBLAS
time on A100 and 0.75–0.99× on H100; at 80%, 0.31–0.32× and 0.40–0.47×);
training-step timing on both GPUs (9–11% faster than dense at 50% and 21–22% at 80%
on A100, 1–7% and 13–15% on H100); CUDA-graph decode throughput at 1.7B and 8B (8B on
H100: +17% tokens/s at 50% and +34% at 80% at batch 1); and a pruning study that found
one-shot block pruning of Qwen3-1.7B collapses at 50% and is brought back by a
sequential block-row refit plus a short heal; and two baselines measured on 2026-11-06
([§12.8](docs/REBUILD_PLAN.md#128-status-after-the-baseline-day-2026-11-06)): against
NVIDIA's 2:4 kernel at 50% the block-sparse kernel is ahead in training and in decode
and level or behind on large forward products, and a dense Qwen3-0.6B given the same
fine-tune reads a better perplexity (13.8) than the block-pruned Qwen3-1.7B at 50%
(24.5) or 80% (47.8), so the speed results are not yet a quality claim; and the first
day of a dedicated accuracy track
([§12.9](docs/REBUILD_PLAN.md#129-status-after-the-first-accuracy-day-2026-11-06)):
under an out-of-domain protocol (FineWeb-Edu training, WikiText-2 test unseen) with
distillation at a tenfold higher learning rate, attention trainable and gradual
pruning, a mixed distillation loss and sparsity falling with depth, 131M tokens
(about $10 on an H100) take the block-pruned 1.7B at 50% to 19.0 on WikiText-2 against
18.6 for the distilled dense 0.6B and 16.8 for the dense 1.7B, and to 16.6 on held-out
FineWeb against 18.4 and 16.3, and at 80% to 23.9 and 19.3, both still falling; 33M
tokens had left them at 26.2 and 35.2, so the remaining gaps are priced at about $0.08
per million recovery tokens; and a Triton-only kernel round on 2026-11-12
([§12.12](docs/REBUILD_PLAN.md#1212-the-triton-round-2026-11-12)): Triton 3.9, a
gate/up pair launch for training and an autotune key that carries the sparsity take
the training step to 5-10% faster than dense at 50% and 16-18% at 80% on the H100
(14-15% and 24-25% on the A100), and 8B decode on the H100 to +22% and +40% tokens/s;
all CSVs are under `results/`. The block-sparse kernel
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
