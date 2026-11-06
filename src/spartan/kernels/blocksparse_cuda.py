"""Block-sparse matmul in CUDA on blocksparse_v2's storage: the same (Z=1, nnz, block,
block) value tensor, the same `BSRIndex`, the same `matmul(layout, block, mode, device)`
interface, so `layers/linear.py` switches kernels with `kernel="cuda"` and the accuracy
side produces weights exactly as before.

What runs where (docs/kernel-notes.md, 2026-11-06 design entry):

- M <= DECODE_M rows (decode): `cuda/blocksparse.cu::bsr_decode`, one launch per product.
  A CTA per (block-row, split of its compacted K range), cp.async stages of whole-block
  width, ldmatrix + mma.sync, fp32 partials reduced by the last CTA of each block-row.
- M > DECODE_M (training): blocksparse_v2's Triton kernels until the CUDA training
  kernel lands, so `kernel="cuda"` already trains end to end.
- Weight gradient: blocksparse_v2's Triton kernel.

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
DECODE_STAGES = {64: 4, 128: 3}
DECODE_CTAS_PER_SM = 2
DECODE_MIN_STEPS_PER_CTA = 8
DECODE_MAX_SPLIT = 64
# Explicit config for scripts/kernel_probe.py: dict(TILE_K=, STAGES=, SPLIT_K=) or None.
CONFIG_OVERRIDE: dict = {"decode": None}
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


def decode_config(M: int, index: BSRIndex, block: int, device) -> dict:
    """TILE_K, STAGES and SPLIT_K for the decode kernel.

    The product is a weight stream, so the rule is about bytes in flight: enough CTAs to
    put DECODE_CTAS_PER_SM on every SM (the grid is block-rows x splits), but never a
    split so fine that a CTA runs fewer than DECODE_MIN_STEPS_PER_CTA pipeline steps,
    since a short loop is all prologue and epilogue. Refined by kernel_probe.py.
    """
    override = CONFIG_OVERRIDE["decode"]
    if override:
        return dict(override)
    tile_k = DECODE_TILE_K[block]
    stages = DECODE_STAGES[block]
    steps_total = index.nnz * (block // tile_k)
    want = DECODE_CTAS_PER_SM * _sm_count(device)
    split = 1
    while (index.n_rows * split < want and split < DECODE_MAX_SPLIT
           and steps_total >= DECODE_MIN_STEPS_PER_CTA * index.n_rows * split * 2):
        split *= 2
    return dict(TILE_K=tile_k, STAGES=stages, SPLIT_K=split)


def _decode_scratch(index: BSRIndex, split: int, M: int, block: int, device):
    key = (torch.device(device).index, index.n_rows, split, M, block)
    if key not in _scratch:
        n = _extension().decode_scratch_floats(index.n_rows, split, M, block)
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
    if M > DECODE_M or block not in (64, 128) or not _supported(A3, out3):
        if STRICT:
            raise NotImplementedError(f"no CUDA path for M={M}, block={block}, strides {A3.stride()}")
        return v2.dense_times_bsr(A3, vals, index, s_i, s_j, out3, block)
    cfg = decode_config(M, index, block, A3.device)
    split = int(cfg["SPLIT_K"])
    scratch, counters = _decode_scratch(index, split, M, block, A3.device)
    _extension().bsr_decode(
        A3[0], vals[0], index.ptr, index.idx, index.bid, out3[0], scratch, counters,
        block, s_i == 1, split, int(cfg["TILE_K"]), int(cfg["STAGES"]),
    )
    return out3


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
