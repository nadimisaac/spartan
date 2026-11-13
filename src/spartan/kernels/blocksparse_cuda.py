"""Block-sparse matmul in CUDA on blocksparse_v2's storage: the same (Z=1, nnz, block,
block) value tensor, the same `BSRIndex`, the same `matmul(layout, block, mode, device)`
interface, so `layers/linear.py` switches kernels with `kernel="cuda"` and the accuracy
side produces weights exactly as before.

What runs where (docs/kernel-notes.md, 2026-11-06 design entry):

- M <= DECODE_M rows (decode): `cuda/blocksparse.cu::bsr_decode`, one launch per product.
  A CTA per (block-row, split of its compacted K range), cp.async stages of whole-block
  width, ldmatrix + mma.sync, fp32 partials reduced by the last CTA of each block-row.
- M > DECODE_M (training): `cuda/blocksparse.cu::bsr_train`, one CTA per (block-row,
  tile of TRAIN rows of A), the same cp.async / ldmatrix / mma.sync pipeline over whole
  blocks, output tile in registers. Forward and input gradient; the two intra-block
  layouts are the S_TRANS template switch.
- Weight gradient: blocksparse_v2's Triton kernel.
- `fused_gate_up` (decode, inference): silu(x @ B_gate) * (x @ B_up) for two stores on one
  layout in one launch, the gate and up weight streams and the activation together;
  layers/mlp.py takes it for M <= DECODE_M rows with autograd off.

The extension is compiled on first use with torch.utils.cpp_extension.load (ninja, nvcc
on the pod; nothing here imports on a CPU-only machine until a product is called).
SPARTAN_CUDA_VERBOSE=1 prints the build log.

Scratch for split-K (fp32 partials and one counter per block-row) is cached per
(device, block-rows, split, M, block) and reused by every product with those sizes:
the counters are reset by the kernel itself, which is safe as long as such products
run on one stream, as training and a captured decode step do.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from spartan.kernels import blocksparse_v2 as v2
from spartan.kernels.blocksparse_v2 import BSRIndex

DECODE_M = 16
DECODE_TILE_K = {64: 64, 128: 64}
DECODE_STAGES = {64: 3, 128: 3}
DECODE_MIN_STEPS_PER_CTA = 3
DECODE_MAX_SPLIT = 64
# Training tiles (M > DECODE_M): TILE_M rows of A per CTA, WARPS warps (TILE_M 128 with
# 4 or 8, 256 with 8), TILE_K reduction rows per stage (32 or 64), STAGES in flight.
# From the probes (results/probe_cuda_train_{h100,a100}.csv): TILE_K 64 first in every
# cell on both GPUs (TILE_K 32 costs 10-25%); at block 64 a 128-row tile with 4 warps,
# at block 128 a 256-row tile with 8 warps (10% ahead on the A100, level on the H100);
# STAGES 3 against 4 is noise, and 4 stages at 256 x 64 x 128 exceed the A100's 164 KB.
TRAIN_CONFIG = {64: dict(TILE_M=128, TILE_K=64, STAGES=3, WARPS=4),
                128: dict(TILE_M=256, TILE_K=64, STAGES=3, WARPS=8)}
# Explicit configs for scripts/kernel_probe.py, or None for the heuristic:
# decode: dict(TILE_K=, STAGES=, SPLIT_K=); train: dict(TILE_M=, TILE_K=, STAGES=, WARPS=).
CONFIG_OVERRIDE: dict = {"decode": None, "train": None}
# When set, M > DECODE_M raises instead of falling back to v2 (tests of the dispatch).
STRICT = os.environ.get("SPARTAN_CUDA_STRICT", "0") == "1"

_ext = None
_scratch: dict = {}
_sm_count_cache: dict = {}


def _find_cuda_home() -> None:
    """Point torch's extension builder at a toolkit when nothing on PATH or CUDA_HOME does.

    RunPod's pytorch images ship the toolkit at /usr/local/cuda-<ver> without the
    /usr/local/cuda symlink torch looks for, so a bare `uv run` would fail to find nvcc.
    """
    import glob
    import shutil

    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or shutil.which("nvcc"):
        return
    if os.path.exists("/usr/local/cuda/bin/nvcc"):
        return
    candidates = sorted(glob.glob("/usr/local/cuda-*/bin/nvcc"))
    if candidates:
        os.environ["CUDA_HOME"] = str(Path(candidates[-1]).parent.parent)


def _extension():
    """Build (once per process) and return the compiled extension module."""
    global _ext
    if _ext is None:
        _find_cuda_home()
        from torch.utils.cpp_extension import load

        src = Path(__file__).resolve().parent / "cuda" / "blocksparse.cu"
        _ext = load(
            name="spartan_blocksparse_cuda",
            sources=[str(src)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3", "-std=c++17", "-lineinfo", "--expt-relaxed-constexpr"],
            verbose=os.environ.get("SPARTAN_CUDA_VERBOSE", "0") == "1",
        )
    return _ext


def _sm_count(device) -> int:
    key = torch.device(device).index
    if key not in _sm_count_cache:
        _sm_count_cache[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _sm_count_cache[key]


def _smem_per_sm(device) -> int:
    props = torch.cuda.get_device_properties(device)
    per_sm = getattr(props, "shared_memory_per_multiprocessor", None)
    if per_sm:
        return int(per_sm)
    return (227 if props.major >= 9 else 164) * 1024


def _resident_ctas(block: int, tile_k: int, stages: int, n_stores: int, device) -> int:
    """CTAs of the decode kernel that fit on one SM by shared memory (1 KB reserved each)."""
    smem = stages * (DECODE_M * tile_k * 2 + n_stores * tile_k * block * 2) + 1024
    return max(1, min(16, _smem_per_sm(device) // smem))


def decode_config(M: int, index: BSRIndex, block: int, device, n_stores: int = 1) -> dict:
    """TILE_K, STAGES and SPLIT_K for the decode kernel (n_stores = 2 for the fused gate/up).

    The product is a weight stream, so the rule is about bytes in flight and the tail:
    the largest power-of-two split whose grid (block-rows x splits) still fits in one
    resident wave (CTAs per SM by shared memory, times SMs), backed off while a CTA would
    average fewer than DECODE_MIN_STEPS_PER_CTA pipeline steps. The H100 probe (results/
    probe_cuda_decode_h100.csv) put 384 to 768 CTAs with 3 to 5 steps each ahead in every
    cell: split 4 to 8, by 17% over split 1 at 80% sparsity, where the first rule (2 CTAs
    per SM, 8 steps per CTA) stayed at split 1; a grid one CTA over a wave (768 CTAs at
    5 per SM) lost 10% to the same grid at 7 per SM with one stage fewer.
    """
    override = CONFIG_OVERRIDE["decode"]
    if override:
        return dict(override)
    tile_k = DECODE_TILE_K[block]
    stages = DECODE_STAGES[block]
    steps_total = index.nnz * (block // tile_k)
    wave = _resident_ctas(block, tile_k, stages, n_stores, device) * _sm_count(device)
    split = 1
    while index.n_rows * split * 2 <= wave and split * 2 <= DECODE_MAX_SPLIT:
        split *= 2
    while split > 1 and steps_total < DECODE_MIN_STEPS_PER_CTA * index.n_rows * split:
        split //= 2
    return dict(TILE_K=tile_k, STAGES=stages, SPLIT_K=split)


def train_config(M: int, index: BSRIndex, block: int, device) -> dict:
    """TILE_M, TILE_K, STAGES and WARPS for the training kernel (refined by kernel_probe.py)."""
    override = CONFIG_OVERRIDE["train"]
    if override:
        return dict(override)
    return dict(TRAIN_CONFIG[block])


def _decode_scratch(index: BSRIndex, split: int, M: int, block: int, device, n_stores: int = 1):
    key = (torch.device(device).index, index.n_rows, split, M, block, n_stores)
    if key not in _scratch:
        n = _extension().decode_scratch_floats(index.n_rows, split, M, block, n_stores)
        _scratch[key] = (
            torch.empty(max(int(n), 1), dtype=torch.float32, device=device),
            torch.zeros(index.n_rows, dtype=torch.int32, device=device),
        )
    return _scratch[key]


def _supported(A3: torch.Tensor, out3: torch.Tensor) -> bool:
    return (A3.shape[0] == 1 and A3.stride(2) == 1 and out3.stride(2) == 1
            and A3.stride(1) % 8 == 0 and out3.stride(1) % 8 == 0
            and A3.data_ptr() % 16 == 0 and out3.data_ptr() % 16 == 0
            and A3.dtype in (torch.float16, torch.bfloat16))


def dense_times_bsr(A3, vals, index: BSRIndex, s_i, s_j, out3, block):
    """v2's dense_times_bsr contract: out[0, m, r*block + i] = sum_j A[0, m, j] * S[i, j]."""
    M = A3.shape[1]
    if (s_i, s_j) not in ((1, block), (block, 1)):
        raise ValueError(f"block strides must be (1, block) or (block, 1), got {(s_i, s_j)}")
    if block not in (64, 128) or not _supported(A3, out3):
        if STRICT:
            raise NotImplementedError(f"no CUDA path for M={M}, block={block}, strides {A3.stride()}")
        return v2.dense_times_bsr(A3, vals, index, s_i, s_j, out3, block)
    if M > DECODE_M:
        cfg = train_config(M, index, block, A3.device)
        _extension().bsr_train(
            A3[0], vals[0], index.ptr, index.idx, index.bid, out3[0],
            block, s_i == 1, int(cfg["TILE_M"]), int(cfg["TILE_K"]), int(cfg["STAGES"]),
            int(cfg["WARPS"]),
        )
        return out3
    cfg = decode_config(M, index, block, A3.device)
    split = int(cfg["SPLIT_K"])
    scratch, counters = _decode_scratch(index, split, M, block, A3.device)
    _extension().bsr_decode(
        A3[0], vals[0], index.ptr, index.idx, index.bid, out3[0], scratch, counters,
        block, s_i == 1, split, int(cfg["TILE_K"]), int(cfg["STAGES"]),
    )
    return out3


def fused_gate_up_supported(x2d: torch.Tensor, block: int) -> bool:
    """Whether `fused_gate_up` takes this input: M <= DECODE_M rows, a 2-D bf16/fp16 view
    with unit column stride, block 64 or 128."""
    return (x2d.dim() == 2 and 1 <= x2d.shape[0] <= DECODE_M and block in (64, 128)
            and x2d.stride(1) == 1 and x2d.stride(0) % 8 == 0 and x2d.data_ptr() % 16 == 0
            and x2d.dtype in (torch.float16, torch.bfloat16))


def fused_gate_up(x2d: torch.Tensor, gate_vals: torch.Tensor, up_vals: torch.Tensor,
                  index: BSRIndex, block: int) -> torch.Tensor:
    """h = silu(x @ B_gate) * (x @ B_up) in one launch: (M, n_rows*block) for x2d (M, K).

    `gate_vals` and `up_vals` are the two projections' (1, nnz, block, block) stores over
    one layout; `index` is that layout's by-column index (the forward's). Inference only:
    nothing is saved for a backward pass.
    """
    M = x2d.shape[0]
    if not fused_gate_up_supported(x2d, block):
        raise NotImplementedError(f"fused gate/up takes M <= {DECODE_M} bf16/fp16 rows, got {tuple(x2d.shape)}")
    out = torch.empty((M, index.n_rows * block), dtype=x2d.dtype, device=x2d.device)
    cfg = decode_config(M, index, block, x2d.device, n_stores=2)
    split = int(cfg["SPLIT_K"])
    scratch, counters = _decode_scratch(index, split, M, block, x2d.device, n_stores=2)
    _extension().bsr_decode_gate_up(
        x2d, gate_vals[0], up_vals[0], index.ptr, index.idx, index.bid, out, scratch, counters,
        block, split, int(cfg["TILE_K"]), int(cfg["STAGES"]),
    )
    return out


class matmul(v2.matmul):
    """v2's matmul with the dense x sparse products routed to the CUDA kernels.

    Same constructor, same modes, same storage. The weight gradient (sdd) and any
    operand view the CUDA kernel does not take stay on the Triton kernels.
    """

    def __init__(self, layout, block, mode, device, trans_a=False, trans_b=False, trans_c=False,
                 backend="triton"):
        if backend != "triton":
            raise ValueError("the CUDA kernel has no torch emulation; backend must be 'triton'")
        super().__init__(layout, block, mode, device, trans_a, trans_b, trans_c, backend)

    def _dxs(self, A3, vals, index, s_i, s_j, out3):
        return dense_times_bsr(A3, vals, index, s_i, s_j, out3, self.block)
