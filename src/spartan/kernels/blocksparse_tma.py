"""Block-sparse GEMM on the Hopper load path: TMA descriptor loads by block coordinate.

Hypothesis under test (docs/kernel-notes.md, "full sweeps on A100 and H100"): on H100
the gather-compacted kernel (`blocksparse_v2`) loses ~45% against Triton's dense
kernel because its loads are per-element pointer arithmetic from a block index,
which keeps them off the TMA + wgmma pipeline that Hopper needs to reach its peak.
This kernel keeps the weight in its *dense* (N, K) layout plus a CSR block index
and skips bytes by coordinate: for every kept block (r, j) of W it issues one TMA
box load of X[m0:m0+TILE_M, j*BS : j*BS+TILE_K] and one of
W[r*BS+n0 : +TILE_N, j*BS : +TILE_K], and accumulates X_box @ W_box^T. A dropped
block is never addressed. No compaction, no gather; the address generation,
swizzling and asynchronous completion are done by the TMA unit, and `tl.dot`
reads the swizzled shared-memory tiles with wgmma.

    y[m, r*BS + i] = sum over kept (r, j) and jj of x[m, j*BS + jj] * w[r*BS + i, j*BS + jj]

Scope: forward only, Z = 1, row-major contiguous x (M, K), w (N, K), y (M, N),
16-bit dtypes. Constraints from TMA: K and N multiples of 8 (16-byte strides),
TILE_K <= 64 elements (128-byte swizzle span), so a 128-wide block is read as two
boxes along K and a 16-wide block as one 16-wide box (the small-block cliff is
back by construction: this kernel targets block >= 64, which is where the
reconstruction study says quality no longer depends on block size).

Memory is not saved by this layout (zeros stay in the tensor); only the bytes
loaded are. The compacted layout of `blocksparse_v2` stays the storage format for
the layers; this kernel is the H100 experiment for the forward pass. If it wins,
the gradient kernels follow the same pattern (dX: boxes of dY and W by the column
index; dW: per kept block, dY^T box times X box over M).

Pre-Hopper GPUs: Triton lowers descriptor loads to ordinary loads there, so the
kernel runs (the test suite uses it as a correctness check) but measures nothing
about TMA.
"""

from __future__ import annotations

import os

import torch

from spartan.kernels.blocksparse_v2 import BSRIndex

DECODE_M = 16
# Loop-structure switches for the experiment (read once per process, see the kernel).
# SPARTAN_TMA_PREFETCH: 1 = prefetch the block index one iteration ahead when the
# block-row loop is long enough to amortize it (measured on H100, isolated passes:
# +10-25% per FLOP at block 128 with >= 16 kept blocks per row, but 10-15% slower on
# gate/up at 80% sparsity with ~3-6 kept blocks per row); 0 = never; "always" = always.
PREFETCH_INDEX = os.environ.get("SPARTAN_TMA_PREFETCH", "1")
PREFETCH_MIN_BLOCKS_PER_ROW = 8
DENSE_INDEX = os.environ.get("SPARTAN_TMA_DENSE_INDEX", "0") == "1"  # sparsity-0 diagnostic only
_triton_mod = None


def _triton():
    global _triton_mod
    if _triton_mod is not None:
        return _triton_mod

    import itertools
    import types

    import triton
    import triton.language as tl

    def _alloc(size: int, alignment: int, stream):
        # Device-side tensor descriptors live in global memory that the kernel asks the
        # runtime to allocate; the tutorial's allocator, verbatim in spirit.
        return torch.empty(size, dtype=torch.int8, device="cuda")

    triton.set_allocator(_alloc)

    @triton.jit
    def _dense_times_blocksparse_kernel(
        X, W, Y, PTR, IDX,
        M, N, K, RI,
        BS: tl.constexpr,
        TILE_M: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        PREFETCH_INDEX: tl.constexpr, DENSE_INDEX: tl.constexpr,
    ):
        SUB: tl.constexpr = BS // TILE_N      # output sub-tiles per block-row of W
        KSUB: tl.constexpr = BS // TILE_K     # boxes along K per kept block
        dtype: tl.constexpr = Y.dtype.element_ty

        pid = tl.program_id(0)
        num_m = tl.cdiv(M, TILE_M)
        num_i = RI * SUB
        num_in_group = GROUP_M * num_i
        group_id = pid // num_in_group
        first_m = group_id * GROUP_M
        group_m = tl.minimum(num_m - first_m, GROUP_M)
        pid_m = first_m + (pid % num_in_group) % group_m
        pid_i = (pid % num_in_group) // group_m
        r = pid_i // SUB
        sub = pid_i % SUB

        x_desc = tl.make_tensor_descriptor(
            X, shape=[M, K], strides=[K, 1], block_shape=[TILE_M, TILE_K]
        )
        w_desc = tl.make_tensor_descriptor(
            W, shape=[N, K], strides=[K, 1], block_shape=[TILE_N, TILE_K]
        )
        y_desc = tl.make_tensor_descriptor(
            Y, shape=[M, N], strides=[N, 1], block_shape=[TILE_M, TILE_N]
        )

        off_m = pid_m * TILE_M
        off_n = r * BS + sub * TILE_N
        start = tl.load(PTR + r)
        end = tl.load(PTR + r + 1)

        acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
        # Loop-structure experiment (kernel-notes, TMA entry). The TMA coordinates of
        # iteration `slot` depend on a scalar index load in the same iteration, which
        # is what the software pipeliner has to hide. PREFETCH_INDEX loads the next
        # slot's index one iteration ahead by hand; DENSE_INDEX drops the index load
        # altogether (valid only when the layout is all ones: the sparsity-0 ceiling
        # with and without the indirect load).
        j = tl.load(IDX + start, mask=start < end, other=0)
        for slot in range(start, end):
            if DENSE_INDEX:
                off_k = (slot - start) * BS
            elif PREFETCH_INDEX:
                j_next = tl.load(IDX + slot + 1, mask=slot + 1 < end, other=0)
                off_k = j * BS
            else:
                off_k = tl.load(IDX + slot) * BS
            for kk in tl.static_range(KSUB):
                a = x_desc.load([off_m, off_k + kk * TILE_K])
                b = w_desc.load([off_n, off_k + kk * TILE_K])
                acc = tl.dot(a, b.T, acc)
            if PREFETCH_INDEX and not DENSE_INDEX:
                j = j_next

        y_desc.store([off_m, off_n], acc.to(dtype))

    def _configs():
        cfgs = []
        for tm, tn, tk, w, st in itertools.product(
            (16, 64, 128, 256), (16, 32, 64, 128), (16, 32, 64), (4, 8), (3, 4)
        ):
            cfgs.append(triton.Config(
                {"TILE_M": tm, "TILE_N": tn, "TILE_K": tk, "GROUP_M": 8},
                num_warps=w, num_stages=st,
            ))
        return cfgs

    def _prune(configs, named_args, **kwargs):
        args = {**named_args, **kwargs}
        M, BS = args["M"], args["BS"]
        keep = []
        for c in configs:
            k = c.kwargs
            if k["TILE_N"] > BS or k["TILE_K"] > BS:
                continue
            if k["TILE_K"] != min(BS, 64):  # one box per block along K, or two for block 128
                continue
            if M <= DECODE_M and k["TILE_M"] != 16:
                continue
            if M > DECODE_M and k["TILE_M"] == 16:
                continue
            if k["TILE_M"] == 16 and c.num_warps == 8:
                continue
            if k["TILE_M"] * k["TILE_N"] >= 256 * 128 and c.num_warps == 4:
                continue
            keep.append(c)
        return keep

    def _pinned(env_name):
        raw = os.environ.get(env_name)
        if not raw:
            return None
        kv = dict(item.split("=") for item in raw.split(","))
        nw, ns = int(kv.pop("num_warps", 4)), int(kv.pop("num_stages", 3))
        return [triton.Config({k: int(v) for k, v in kv.items()}, num_warps=nw, num_stages=ns)]

    pinned = _pinned("SPARTAN_TMA_CONFIG")
    kernel = triton.autotune(
        configs=pinned or _configs(),
        key=["M", "RI", "BS"],
        prune_configs_by=None if pinned else {"early_config_prune": _prune},
    )(_dense_times_blocksparse_kernel)

    _triton_mod = types.SimpleNamespace(triton=triton, kernel=kernel)
    return _triton_mod


class WeightIndex:
    """CSR over the block-rows of a dense (N, K) weight's layout (N/BS, K/BS)."""

    def __init__(self, layout: torch.Tensor, block: int, device):
        layout = torch.as_tensor(layout)
        if layout.dim() == 3:
            if layout.shape[0] != 1:
                raise NotImplementedError("H > 1 layouts are not supported")
            layout = layout[0]
        self.layout = layout.to(torch.int64)
        self.block = int(block)
        self.by_row = BSRIndex(self.layout, "row", device)
        self.n_rows = self.by_row.n_rows


def dense_times_blocksparse_weight(x: torch.Tensor, w: torch.Tensor, index: WeightIndex,
                                   out: torch.Tensor | None = None) -> torch.Tensor:
    """y = x @ (w restricted to the kept blocks of index.layout)^T, x (M, K), w (N, K)."""
    if x.dim() != 2 or w.dim() != 2:
        raise ValueError("x and w must be 2-D (M, K) and (N, K)")
    if not (x.is_contiguous() and w.is_contiguous()):
        raise ValueError("x and w must be contiguous row-major (TMA descriptors)")
    if x.dtype not in (torch.float16, torch.bfloat16) or w.dtype != x.dtype:
        raise ValueError("x and w must share a 16-bit dtype")
    M, K = x.shape
    N, K2 = w.shape
    bs = index.block
    if K2 != K or K % 8 or N % 8 or K % bs or N % bs:
        raise ValueError(f"shapes must be block- and 16-byte-aligned, got x {tuple(x.shape)} w {tuple(w.shape)}")
    if tuple(index.layout.shape) != (N // bs, K // bs):
        raise ValueError(f"layout {tuple(index.layout.shape)} does not match w grid {(N // bs, K // bs)}")
    if out is None:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    t = _triton()
    grid = lambda meta: (t.triton.cdiv(M, meta["TILE_M"]) * index.n_rows * (bs // meta["TILE_N"]),)
    if DENSE_INDEX and int(index.layout.sum()) != index.layout.numel():
        raise ValueError("SPARTAN_TMA_DENSE_INDEX=1 is a sparsity-0 diagnostic; the layout is not all ones")
    if PREFETCH_INDEX == "always":
        prefetch = True
    elif PREFETCH_INDEX == "1":
        prefetch = index.by_row.nnz >= PREFETCH_MIN_BLOCKS_PER_ROW * index.n_rows
    else:
        prefetch = False
    t.kernel[grid](
        x, w, out, index.by_row.ptr, index.by_row.idx,
        M, N, K, index.n_rows,
        BS=bs, PREFETCH_INDEX=prefetch, DENSE_INDEX=DENSE_INDEX,
    )
    return out
