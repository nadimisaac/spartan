# Spartan

**IO-aware block-sparse kernels for SwiGLU transformer MLPs on A100 and H100.**

Paper: **[Spartan: An IO-Aware Block-Sparse Kernel for Transformer MLP Inference on A100 and H100 (PDF)](paper/spartan.pdf)** · Background: **[docs/motivation.md](docs/motivation.md)**

Sparsifying transformer MLP weights removes FLOPs on paper, but a sparsity-oblivious dense kernel still stores, fetches, and multiplies every zero block — yielding neither wall-clock speedup nor memory savings. Spartan implements an IO-aware block-sparse matrix-multiplication kernel in Triton for SwiGLU MLPs where surviving \(b \times b\) weight blocks are packed contiguously with a CSR/CSC block index so HBM traffic scales with kept weights.

## Highlights

- **Decoupled compute and sparsity tiles (`blocksparse_v2`):** Iterating over a compacted reduction index decouples the Triton compute tile `(TILE_M, TILE_N, TILE_K)` from the sparsity block size `b`, avoiding both the small-block MMA/LUT cliff (`b = 16, 32`) and the large-block register-accumulator cliff (`b = 128`), with a dedicated split-K / direct-store decode path for `M <= 16`.
- **Index prefetching & fused SwiGLU launches:** Software-pipelining the next step's block indices one K-tile ahead hides indirect-addressing latency, while fusing the `gate_proj`, `up_proj`, and `silu(gate) * up` epilogue into a single kernel launch shares the input activation load and halves MLP launch count in decode (with an analogous paired forward/backward path for training).
- **Steady-state paired measurement (`spartan.bench.timing`):** Sub-millisecond GPU bursts after idle pauses are biased in opposite directions on A100 (~24% slow clock ramp) and H100 (~12% fast initial boost), and per-call synchronization charges Python launch overhead to the kernel. All ratios are measured after a 400 ms continuous warm-up by replaying captured CUDA graphs in alternation with cuBLAS.
- **Headline results (NVIDIA A100-SXM4-80GB & H100 80GB HBM3, PyTorch 2.15, Triton 3.9, bf16):**
  - **Qwen3-8B batch-1 decode (CUDA-graph replay):** **+21%** (50% MLP sparsity) and **+40%** (80% sparsity) tokens/s on H100, and **+33%** and **+57%** on A100 (\(p = 0.0043\), exact two-sided Mann–Whitney U across 5 runs), while reducing peak model memory to ~2/3 and ~1/2 of dense. Captured MLP latency drops to **0.56× / 0.30×** dense on H100 and **0.51× / 0.26×** on A100 — outperforming NVIDIA's 2:4 `cuSPARSELt` kernel at 50% (0.78× A100, 1.26× H100) and matching a reduced-width dense MLP.
  - **Compute-bound prefill (`M = 8192`) & training:** Forward MLP products run at **0.55–0.66×** cuBLAS at 50% sparsity and **0.22–0.29×** at 80% on A100, and **0.65–0.74×** (`b = 128`) / **0.87–0.98×** (`b = 64`) at 50% on H100. Full Qwen3-1.7B training steps (including sparse input and weight gradients) run **13–15%** faster at 50% and **22–23%** faster at 80% on A100 (**5–10%** and **16–18%** on H100).
  - **Structured controls & accuracy recovery (Qwen3-1.7B):** Alongside speed, we evaluate equal-budget distillation recovery on FineWeb-Edu against 2:4 sparsity and whole-neuron width pruning. At 50% sparsity after 8M recovery tokens, block structure is harder to recover (27.50 WikiText-2 perplexity vs. 21.55 for whole neurons and 17.26 for 2:4); extending recovery to 131M tokens brings block-64 to **18.98** WikiText-2 and **16.58** held-out FineWeb-Edu (vs. 16.78 / 16.34 for the dense teacher).

## Repository Layout

```
src/spartan/
├── kernels/     blocksparse_v2 (ours: Triton + pure-PyTorch reference backend)
│                blocksparse_tillet (vendored Triton reference) · dense_matmul (fair Triton baseline)
│                blocksparse_tma (Hopper TMA experiment) · blocksparse_cuda (CUDA mma.sync control)
├── layers/      Seeded & score-based block masks (Wanda, magnitude, saliency),
│                four linear conditions (dense, triton_dense, masked, io_aware), SwiGLU MLP
├── bench/       Paired CUDA-graph timing, GEMM sweep harness, HBM/L2 roofline model
├── models/      HF Qwen3 MLP patching, sequential least-squares refit, neuron narrowing
├── data/        WikiText-2 and streamed FineWeb-Edu token windows, perplexity evaluation
└── training/    CUDA-event MLP/step timers, metadata-validated sparse checkpoints
scripts/         paper_round.sh (frozen paper benchmark driver) · accuracy_round.sh
                 decode_bench.py · mlp_budget.py · train_timing.py · kernel_probe.py
                 two_four_baseline.py · prune_eval.py · heal.py · significance.py
configs/bench/   GEMM sweep configurations (Qwen3-1.7B and Qwen3-8B shapes)
results/         Canonical CSVs backing every table and figure in the paper
paper/           spartan.pdf
tests/           CPU test suite (torch emulation backend) + tests/gpu/ (Triton & CUDA parity)
```

## Setup

```bash
uv sync                      # CPU install (macOS/Linux): core package + pytest + ruff
uv sync --extra gpu          # CUDA Linux box: adds triton>=3.9 and ninja
uv sync --extra research     # Model & dataset scripts: adds transformers, datasets, wandb
```

Run the test suite and linter:

```bash
uv run pytest                # CPU suite runs everywhere; GPU tests self-skip without CUDA
uv run pytest tests/gpu      # Full Triton & CUDA parity suite against fp32/dense references
uv run ruff check .
```

## Reproducing Paper Results

`scripts/paper_round.sh` drives every stage of the frozen benchmark suite (`budget`, `blocks`, `step`, `step_trials`, `decode`, `decode_trials`, `two_four`, `ladder`, `same_model`, `significance`) for `<a100|h100>` and writes `results/paper_*_<gpu>.csv`:

```bash
bash scripts/paper_round.sh h100 decode
bash scripts/paper_round.sh h100 budget
bash scripts/paper_round.sh h100 ladder
bash scripts/paper_round.sh h100 significance
```

Individual benchmarks and recovery runs can also be invoked directly:

```bash
# End-to-end CUDA-graph decode throughput (Qwen3-8B, 50% and 80% block-64 sparsity)
uv run python scripts/decode_bench.py --cuda-graph --model Qwen/Qwen3-8B \
    --impl io_aware --kernel v2 --sparsity 0.5 --block-size 64 --batch-sizes 1 4 16 32 64

# Per-product MLP budget paired against cuBLAS (with reduced-width dense control)
uv run python scripts/mlp_budget.py --sparsity 0.5 --layers 28 --reduced-width

# NVIDIA 2:4 (cuSPARSELt) comparison across algorithm IDs
uv run python scripts/two_four_baseline.py --regime decode --hidden 4096 --inter 12288 --m 1 64 --alg-sweep

# Sequential block-row refit + distillation recovery on FineWeb-Edu
uv run python scripts/heal.py --data fineweb-edu --train-tokens 20000000 \
    --block-size 64 --sparsity 0.5 --distill --ce-weight 0.5 --lr 3e-4 \
    --train-scope layers --other-lr-scale 0.33 --steps 1000 --gradual-until 0.5 --depth-span -0.4
```

### Kernel Ablation Switches

Each component in the paper's ablation ladder can be toggled via environment variables (all enabled by default):

- `SPARTAN_V2_PREFETCH=0` — disable one-step-ahead block-index prefetching
- `SPARTAN_V2_FUSED_DECODE=0` — disable fused `gate + up + SiLU` launch in decode (`M <= 16`)
- `SPARTAN_V2_DECODE_EVICT=0` — disable `evict_first` L2 streaming hints on decode weight loads
- `SPARTAN_V2_PAIR=0` — disable paired `gate + up` forward/backward kernel in training
- `SPARTAN_V2_TUNE_BY_DENSITY=0` — omit sparsity bucket from the Triton autotuner cache key

## Attribution & License

`src/spartan/kernels/blocksparse_tillet.py` is vendored from Philippe Tillet's Triton blocksparse implementation and `src/spartan/kernels/dense_matmul.py` derives from the official Triton matrix-multiplication tutorial (both MIT — see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)). Special thanks to my Stanford CS224N project teammate for the early collaboration that motivated this direction.

Code in this repository is licensed under [Apache 2.0](LICENSE).
