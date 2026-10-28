# Motivation

## The claim under test

The FlashAttention paper's future-directions discussion observes that dense MLP
layers are compute-bound, that MLPs with *sparse weight matrices* become
memory-bound, and that their speedup is therefore not proportional to their
sparsity — and suggests an IO-aware implementation would close that gap. This
project builds and measures exactly that.

The causal chain: a dense GEMM has no avoidable memory traffic (cuBLAS already
tiles optimally), so the only lever is deleting FLOPs — sparsifying weights. But
deleting FLOPs without deleting bytes gains nothing: a kernel that computes
`X @ (W * mask)` still streams every zero block through HBM. Block sparsity plus
a layout-aware kernel (BSR compression + lookup table) deletes the bytes too,
while keeping each surviving block a dense, tensor-core-shaped tile with
contiguous loads. Wall-clock then tracks the surviving math.

## Prior results (CS224N course project, GPT-2 small, A100)

- Training speedups of 4–7% in like-for-like Triton comparisons at 0.5
  sparsity, up to 27% vs. dense PyTorch at 0.2 sparsity, statistically
  significant, with task accuracy non-inferior — the same mask was applied in
  baseline and intervention, so the comparison isolates pure execution cost.
- The effect compounds with FlashAttention (up to 18%): both attack HBM traffic
  in complementary components.
- Block size 64 was the sweet spot; ≥128 fell off a cliff — traced to fixed
  kernel tile configs, an autotuning gap, not physics.
- Profiling put MLPs at ≈49% of GPU time: the ceiling for any MLP-side win.
- **On H100 the training win vanished.** Higher compute-to-bandwidth ratio,
  larger L2, and TMA moved GPT-2's small matmuls out of the memory-bound
  regime. Caveat discovered later: those H100 runs used a de-tuned kernel
  (autotuning off, compiler hints stripped) — re-measuring properly is the
  first experiment here.

## Why the setting here is stronger

GPT-2 small's 768x3072 MLP matrices (≈4.7 MB) could hide in an H100's 50 MB L2,
muting weight-IO effects. Qwen3-1.7B carries ≈75 MB of MLP weights per layer
(≈2 GB total): no cache hides them. And per-token weight traffic is regime-
dependent: training/prefill amortize one weight load over thousands of token
rows, while autoregressive decode streams the full weight matrix per generated
token — the most weight-IO-bound regime there is. The kernel sweep measures both.

## Positioning

- **Contextual sparsity** (Deja Vu, PowerInfer, LLM-in-a-Flash, TEAL) skips
  whole neurons per input at inference: same block/slice-sparse GEMM substrate,
  but the layout is chosen at runtime by a predictor. This project's static
  masks target *training* — a lane that literature does not occupy.
- **MoE** is block-sparse MLP at expert granularity with a learned router;
  MegaBlocks implements it as block-sparse matmul. Same kernel family.
- **Quantization** is the strongest competitor for the same bytes (4x fewer
  bytes per weight, zero irregularity); it composes with sparsity, but any
  decode-side claim must be argued against it.

## References

- Dao et al., *FlashAttention* (2022): https://arxiv.org/abs/2205.14135
- Gale et al., *MegaBlocks* (2022): https://arxiv.org/abs/2211.15841
- Tillet et al., *Triton* (2019): https://triton-lang.org
- Course report: "SpeedyMLP: Extending IO-Awareness to Sparse MLPs in
  Transformers", Stanford CS224N, 2026 (available on request).
