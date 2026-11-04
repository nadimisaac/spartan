"""Roofline analysis (this *is* the systems learning).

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
  TFLOP/s vs. attainable — the headline kernel-sweep figure.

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


def _spec(gpu: str) -> dict[str, float]:
    try:
        return GPU_SPECS[gpu]
    except KeyError:
        raise KeyError(f"unknown GPU {gpu!r}; known: {sorted(GPU_SPECS)}") from None


def arithmetic_intensity(M: int, K: int, N: int, sparsity: float, bytes_per_el: int = 2) -> float:
    """Useful FLOPs per byte of *ideal* traffic for Y(M,N) = X(M,K) @ W(K,N) with W block-sparse.

    FLOPs  = 2 * M * K * N * (1 - sparsity)            (one multiply-add per kept weight per row)
    bytes  = bytes_per_el * (M*K + (1-sparsity)*K*N + M*N)   (read X once, read kept W once, write Y)

    Why decode and training sit on opposite sides of the roofline: for M = 1,
    FLOPs ~ 2KN and bytes ~ 2KN (the weights), so intensity ~ 1 FLOP/byte
    regardless of K, N. Every byte of weight is used exactly once. For M = 16k,
    FLOPs grow 16k-fold while weight bytes stay fixed and the X/Y terms stay
    small relative to W, so intensity ~ M/2 ~ hundreds of FLOP/byte. That is the
    §6.3 asymmetry: at decode the GPU is a weight-streaming machine and skipping
    zero blocks saves time in proportion; at training the ALUs are the limit and
    skipping bytes only helps if it also skips FLOPs (it does) *and* the kernel
    can keep the tensor cores busy with the irregular work that remains.

    Note that sparsity scales FLOPs and the W term equally, so for M = 1 the
    intensity is nearly sparsity-independent; what changes is the absolute
    bytes, i.e. the time at the bandwidth roof.
    """
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError(f"sparsity must be in [0, 1], got {sparsity}")
    keep = 1.0 - sparsity
    flops = 2.0 * M * K * N * keep
    nbytes = bytes_per_el * (M * K + keep * K * N + M * N)
    return flops / nbytes


def machine_balance(gpu: str) -> float:
    """FLOP/byte at which the compute roof and the bandwidth roof meet.

    = peak_flops / peak_bandwidth. Below it an op is bandwidth-bound, above it
    compute-bound. A100-SXM: 312e12 / 2039e9 ~ 153. H100-SXM: 989e12 / 3350e9
    ~ 295: Hopper roughly doubled the balance, which is the regime shift that
    moved the course project's matmuls out of the memory-bound zone.
    """
    spec = _spec(gpu)
    return (spec["bf16_tflops"] * 1e12) / (spec["hbm_gbps"] * 1e9)


def attainable_tflops(gpu: str, intensity: float) -> float:
    """Roofline: min(peak compute, intensity * peak bandwidth), in TFLOP/s.

    The bandwidth roof is intensity [FLOP/byte] * bandwidth [GB/s] = GFLOP/s,
    hence the / 1000 to land in TFLOP/s.
    """
    spec = _spec(gpu)
    return min(spec["bf16_tflops"], intensity * spec["hbm_gbps"] / 1000.0)


def bound(gpu: str, intensity: float) -> str:
    """'memory' if the op sits below the machine balance, else 'compute'."""
    return "memory" if intensity < machine_balance(gpu) else "compute"


def roofline_table(csv_path: str, gpu: str, bytes_per_el: int = 2) -> list[dict]:
    """Join a gemm_bench CSV against the roofline model for one GPU spec.

    Adds per row: `intensity`, `attainable_tflops`, `roofline_frac` (= measured /
    attainable, the headline number: 1.0 means the kernel is at the roof for its
    regime), and `bound`. Rows with NaN measurements (OOM, errors) pass through
    with NaN fractions. Pure Python + csv so it runs anywhere, including on the
    laptop over a CSV copied back from the GPU box.
    """
    import csv
    import math

    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            M, K, N = int(r["M"]), int(r["K"]), int(r["N"])
            sp = float(r["sparsity"])
            inten = arithmetic_intensity(M, K, N, sp, bytes_per_el)
            att = attainable_tflops(gpu, inten)
            try:
                measured = float(r["tflops"])
            except (KeyError, ValueError):
                measured = math.nan
            rows.append({
                **r,
                "intensity": inten,
                "attainable_tflops": att,
                "roofline_frac": measured / att if not math.isnan(measured) else math.nan,
                "bound": bound(gpu, inten),
            })
    return rows


def main() -> None:
    """CLI: python -m spartan.bench.roofline results/kernel_sweep_a100.csv --gpu A100-SXM-80GB"""
    import argparse
    import csv
    import sys

    p = argparse.ArgumentParser(description="Join a kernel-sweep CSV against the roofline model.")
    p.add_argument("csv")
    p.add_argument("--gpu", required=True, choices=sorted(GPU_SPECS))
    p.add_argument("--out", help="write the joined table here (default: stdout)")
    args = p.parse_args()
    rows = roofline_table(args.csv, args.gpu)
    out = open(args.out, "w", newline="") if args.out else sys.stdout
    w = csv.DictWriter(out, fieldnames=list(rows[0].keys()) if rows else [])
    w.writeheader()
    w.writerows(rows)
    if args.out:
        out.close()


if __name__ == "__main__":
    main()
