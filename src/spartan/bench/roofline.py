"""Roofline analysis — HAND-IMPLEMENTED, Phase 1 (this *is* the systems learning).

The roofline model answers, per benchmark cell: is this op limited by the ALUs
or by HBM? Attainable throughput = min(peak_compute, intensity * peak_bandwidth).
An op whose arithmetic intensity (FLOPs per byte of ideal traffic) is below the
GPU's machine balance (peak_flops / peak_bandwidth) is memory-bound — that is
the regime where IO-aware weight skipping can pay.

Implement:
- arithmetic_intensity(M, K, N, sparsity, bytes_per_el=2) -> float
    Useful FLOPs = 2*M*K*N*(1-sparsity).
    Ideal bytes  = bytes_per_el * (M*K + (1-sparsity)*K*N + M*N).
    Worth doing by hand: derive why decode (M=1) lands ~1 FLOP/byte and
    training (M=16k) lands in the hundreds — that asymmetry is plan §6.3.
- attainable_tflops(gpu: str, intensity: float) -> float
    min(peak, intensity * bandwidth / 1000) using GPU_SPECS.
- machine_balance(gpu: str) -> float
- A plot or table joining a gemm_bench CSV against the model, per GPU: measured
  TFLOP/s vs. attainable — the headline B1 figure.

PCIe vs SXM matters (it changed the course results); record the exact variant.
"""

# Peak dense bf16 tensor-core TFLOP/s (no sparsity feature) and HBM GB/s.
# Verify against vendor datasheets for the exact rented variant before publishing.
GPU_SPECS: dict[str, dict[str, float]] = {
    "A100-PCIe-40GB": {"bf16_tflops": 312.0, "hbm_gbps": 1555.0},
    "A100-SXM-80GB": {"bf16_tflops": 312.0, "hbm_gbps": 2039.0},
    "H100-PCIe-80GB": {"bf16_tflops": 756.0, "hbm_gbps": 2000.0},
    "H100-SXM-80GB": {"bf16_tflops": 989.0, "hbm_gbps": 3350.0},
}


def arithmetic_intensity(M: int, K: int, N: int, sparsity: float, bytes_per_el: int = 2) -> float:
    raise NotImplementedError("hand-implementation pending — see module docstring")


def machine_balance(gpu: str) -> float:
    raise NotImplementedError("hand-implementation pending — see module docstring")


def attainable_tflops(gpu: str, intensity: float) -> float:
    raise NotImplementedError("hand-implementation pending — see module docstring")
