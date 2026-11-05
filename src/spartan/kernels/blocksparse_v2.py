"""spartan's own block-sparse matmul: gather-compacted BSR GEMM in Triton.

Interface mirrors `blocksparse_tillet.matmul(layout, block, mode, device)` so the
tests and the bench harness swap kernels with no glue changes. Tensors follow
the same conventions: dense operands are 4-D (Z, H=1, rows, cols); a sparse
operand is (Z, nnz, block, block) holding the kept blocks of its matrix in
row-major order over its layout (the layout is (H=1, R, C) or (R, C)).

    dds:  dense  = dense x sparse     (the MLP forward: X @ W_compressed)
    dsd:  dense  = sparse x dense
    sdd:  sparse = dense x dense      (the weight gradient)

Design in one paragraph
-----------------------
Every block-sparse GEMM here is a *dense* GEMM over a compacted index space plus
one gather. Take Y = X @ B with B (K x N) block-sparse. For output block-column
n, the kept blocks (k_0, n), (k_1, n), ... stacked along k form a dense
(nnz_n * block) x block matrix; the only irregularity is that the matching X
columns are gathered in runs of `block`. The kernel therefore iterates a
compacted k index ck in [0, nnz_n * block) in steps of TILE_K, and maps it with
two integer ops: block slot = ck // block, offset = ck % block, then the X
column = col_idx[slot] * block + offset and the B element lives in block
blk_id[slot]. Because ck is just an integer range, the compute tile
(TILE_M, TILE_N, TILE_K) is independent of the sparsity block size: TILE_K can
span several 16-wide blocks (fixing the small-block cliff: no more 16-wide
MMAs and one pointer-chase per 16 columns), TILE_N can be a fraction of a
128-wide block (fixing the large-block cliff: no more 128 x 256 fp32
accumulators), and the range splits trivially for split-K in the decode regime
(M <= 16) where the whole op is a weight stream and N/block programs cannot
fill the GPU. The weight gradient uses the same trick on its output side: a
program computes a (block x TILE_J) slab of *compacted* output columns for one
block-row and scatters the finished blocks.

Lookup table: plain CSR plus a CSC permutation over the same block storage
(`BSRIndex`), i.e. for each block-row: a pointer range into (col_idx, blk_id).
Forward uses the index over one axis, the input gradient the index over the
other axis, and strides inside a block (stride_si, stride_sj) say whether a
block is read as stored or transposed. No increment tables, no padding games;
the vendored kernel's encoding (docstring of `dsd_lut` there) is the point of
comparison.

Where IO-awareness lives: the gather touches only kept blocks of B and only the
X columns those blocks need; a zero block is never addressed. X *rows* are
still read once per output block-row tile, so L2 reuse of X is bounded by the
block size (see docs/kernel-notes.md, "L2 reuse bound"); that bound, not the
LUT, is what limits block 16 in the compute-bound regime.

Two backends share all the plumbing: `backend="triton"` launches the kernels;
`backend="torch"` runs an exact pure-PyTorch emulation of each kernel from the
same index arrays and stride arguments, so the autograd plumbing is tested on a
CPU laptop and the GPU session only has to validate the two @triton.jit bodies.

Not supported (raise NotImplementedError): trans_a/trans_b/trans_c, H > 1.
Neither the MLP layers nor the bench use them.
"""

from __future__ import annotations

import torch

# ---------------------------------------------------------------------------------
# Lookup table
# ---------------------------------------------------------------------------------


class BSRIndex:
    """CSR-style index over one axis of a 2-D block layout.

    `by="row"` indexes block-rows: for row r the kept blocks are slots
    ptr[r]..ptr[r+1] of (idx, bid) where idx = block-column and bid = position of
    that block in row-major storage (so bid is just 0..nnz-1 in order).
    `by="col"` indexes block-columns the same way, with idx = block-row and bid
    the row-major storage position (a permutation). Both views address the same
    (nnz, block, block) value tensor; nothing is copied or re-laid-out.
    """

    def __init__(self, layout2d: torch.Tensor, by: str, device):
        if layout2d.dim() != 2:
            raise ValueError(f"layout must be 2-D, got shape {tuple(layout2d.shape)}")
        layout2d = layout2d.to("cpu", torch.int64)
        R, C = layout2d.shape
        nz = layout2d.nonzero()  # row-major order == storage order of the value tensor
        rows, cols = nz[:, 0], nz[:, 1]
        nnz = nz.shape[0]
        if by == "row":
            counts = layout2d.sum(dim=1)
            idx, bid = cols, torch.arange(nnz)
        elif by == "col":
            counts = layout2d.sum(dim=0)
            perm = torch.argsort(cols * R + rows, stable=True)  # sort by (col, row)
            idx, bid = rows[perm], perm
        else:
            raise ValueError("by must be 'row' or 'col'")
        ptr = torch.zeros(counts.numel() + 1, dtype=torch.int64)
        ptr[1:] = torch.cumsum(counts, 0)
        self.by = by
        self.n_rows = int(counts.numel())
        self.nnz = int(nnz)
        self.max_nnz = int(counts.max()) if nnz else 0
        self.ptr = ptr.to(device, torch.int32)
        self.idx = idx.to(device, torch.int32)
        self.bid = bid.to(device, torch.int32)


# ---------------------------------------------------------------------------------
# Pure-torch emulation of the two kernels (CPU-testable, exact plumbing)
# ---------------------------------------------------------------------------------


def _blocks_as_ij(vals: torch.Tensor, s_i: int, s_j: int, block: int) -> torch.Tensor:
    """View (Z, nnz, block, block) storage as blocks indexed [z, b, i_in, j_in].

    The kernels address block element (i_in, j_in) at b*block^2 + i_in*s_i + j_in*s_j.
    (s_i, s_j) == (block, 1) reads a block as stored; (1, block) reads it transposed.
    """
    if (s_i, s_j) == (block, 1):
        return vals
    if (s_i, s_j) == (1, block):
        return vals.transpose(2, 3)
    raise ValueError(f"block strides must be (block,1) or (1,block), got {(s_i, s_j)}")


def _torch_dense_times_bsr(A, vals, index, s_i, s_j, out, block):
    """out[z, m, r*block + i] = sum_j A[z, m, j] * S[z, i, j], S given by (vals, index, strides)."""
    Z = A.shape[0]
    blocks = _blocks_as_ij(vals, s_i, s_j, block)
    ptr, idx, bid = index.ptr.tolist(), index.idx.long(), index.bid.long()
    ar = torch.arange(block, device=A.device)
    for r in range(index.n_rows):
        lo, hi = ptr[r], ptr[r + 1]
        if hi == lo:
            out[:, :, r * block:(r + 1) * block].zero_()
            continue
        cols = (idx[lo:hi, None] * block + ar[None, :]).reshape(-1)  # gathered A columns
        for z in range(Z):
            # compacted S for this row: (nnz_r, block_i, block_j) -> (nnz_r*block_j, block_i)
            s_c = blocks[z, bid[lo:hi]].permute(0, 2, 1).reshape(-1, block)
            out[z, :, r * block:(r + 1) * block] = (
                A[z][:, cols].float() @ s_c.float()
            ).to(out.dtype)


def _torch_bsr_from_dense(A, B, index, s_i, s_j, vals_out, block):
    """vals_out holds S[i, j] = sum_m A[z, m, i] * B[z, m, j] for every kept block."""
    Z = A.shape[0]
    blocks = _blocks_as_ij(vals_out, s_i, s_j, block)  # a view: writes land in vals_out
    ptr, idx, bid = index.ptr.tolist(), index.idx.long(), index.bid.long()
    ar = torch.arange(block, device=A.device)
    for r in range(index.n_rows):
        lo, hi = ptr[r], ptr[r + 1]
        if hi == lo:
            continue
        cols = (idx[lo:hi, None] * block + ar[None, :]).reshape(-1)
        for z in range(Z):
            res = A[z][:, r * block:(r + 1) * block].float().t() @ B[z][:, cols].float()
            res = res.view(block, hi - lo, block).permute(1, 0, 2)  # (nnz_r, i_in, j_in)
            blocks[z, bid[lo:hi]] = res.to(vals_out.dtype)


# ---------------------------------------------------------------------------------
# Triton kernels (imported lazily: triton has no macOS wheels)
# ---------------------------------------------------------------------------------

_triton_mod = None


def _triton():
    """Build the autotuned kernels on first use; cached in a module-level namespace."""
    global _triton_mod
    if _triton_mod is not None:
        return _triton_mod

    import itertools
    import os
    import types

    import triton
    import triton.language as tl

    # ---- dense x sparse ------------------------------------------------------------

    @triton.jit
    def _dense_times_bsr_kernel(
        A, S, OUT, PTR, IDX, BID,
        M, RI, LEN_MAX,
        stride_az, stride_am, stride_aj,
        stride_sz, s_i, s_j,
        stride_oz, stride_om, stride_oi,
        BS: tl.constexpr, ATOMIC: tl.constexpr,
        TILE_M: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
        GROUP_M: tl.constexpr, SPLIT_K: tl.constexpr,
        PREFETCH_INDEX: tl.constexpr,
        SCALAR_INDEX: tl.constexpr, A_CONTIG: tl.constexpr, S_T: tl.constexpr,
        TRANS_DOT: tl.constexpr, DENSE_INDEX: tl.constexpr,
        UNMASKED: tl.constexpr, M_POW2: tl.constexpr,
    ):
        # out[m, r*BS + i] = sum over kept blocks (r, j_blk) of A[m, j_blk*BS + jj] * S_blk[i, jj]
        SUB: tl.constexpr = BS // TILE_N  # output sub-tiles per block-row
        pid = tl.program_id(0)
        zs = tl.program_id(1)
        z = zs // SPLIT_K
        split = zs % SPLIT_K

        # Grouped ordering (as in the Triton matmul tutorial): GROUP_M row-tiles of
        # A are swept across all block-rows before moving on, so those A rows stay
        # in L2 while the compacted weights stream through.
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

        start = tl.load(PTR + r)
        end = tl.load(PTR + r + 1)
        length = (end - start) * BS  # compacted K extent of this block-row
        # split-K over the compacted range: chunk is a multiple of TILE_K so tiles never straddle
        chunk = tl.cdiv(tl.cdiv(length, SPLIT_K), TILE_K) * TILE_K
        k_begin = split * chunk
        k_end = tl.minimum(k_begin + chunk, length)

        offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
        mask_m = offs_m < M
        offs_i = sub * TILE_N + tl.arange(0, TILE_N)  # column offset inside the block

        A += z.to(tl.int64) * stride_az
        S += z.to(tl.int64) * stride_sz
        OUT += z.to(tl.int64) * stride_oz
        a_rows = A + offs_m[:, None].to(tl.int64) * stride_am

        # TRANS_DOT accumulates the transposed tile, acc^T (TILE_N, TILE_M) = s^T @ a^T. The
        # output tile is capped at one block-row along N, so at block 64 it is 256 x 64:
        # the short side is the one the tensor-core instruction wants as its row count
        # (64 rows per warp group on Hopper, up to 256 columns). Same loads, same result.
        if TRANS_DOT:
            acc = tl.zeros((TILE_N, TILE_M), dtype=tl.float32)
        else:
            acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
        # Load masks are only needed for ragged shapes. M_POW2 is the largest power of two
        # dividing M (capped), so M_POW2 % TILE_M == 0 means no row tile hangs over; and a
        # block-row's compacted length is a multiple of BS, so when TILE_K divides BS no K
        # tile hangs over either. UNMASKED drops the masks in those cases: a mask that
        # varies along a tile's last dimension keeps the compiler from proving that a
        # 16-byte load is all-or-nothing.
        MASK_M: tl.constexpr = (not UNMASKED) or (M_POW2 % TILE_M != 0)
        MASK_K: tl.constexpr = (not UNMASKED) or (BS % TILE_K != 0)
        # The A and S addresses of a K step depend on the index vectors loaded in that
        # step, and the pipeliner does not pull those loads forward (measured on the
        # TMA kernel, kernel-notes 2026-11-04). PREFETCH_INDEX loads the next step's
        # index vectors one iteration ahead and carries them.
        if SCALAR_INDEX and BS % TILE_K == 0:
            # TILE_K divides BS, so every K step lies inside one kept block: its block
            # column and storage id are scalars and both operand tiles are contiguous
            # runs. The pointers are then (scalar + arange), which the compiler can prove
            # contiguous and load 16 bytes at a time; the vector-index form below hides
            # the same addresses behind a loaded index vector. No K mask is needed either
            # (the compacted length and every split-K chunk are multiples of TILE_K).
            has_k = k_begin < k_end
            j_s = tl.load(IDX + start + k_begin // BS, mask=has_k, other=0)
            b_s = tl.load(BID + start + k_begin // BS, mask=has_k, other=0)
            for ck0 in range(k_begin, k_end, TILE_K):
                k_in = ck0 % BS + tl.arange(0, TILE_K)
                if PREFETCH_INDEX:
                    has_next = ck0 + TILE_K < k_end
                    j_n = tl.load(IDX + start + (ck0 + TILE_K) // BS, mask=has_next, other=0)
                    b_n = tl.load(BID + start + (ck0 + TILE_K) // BS, mask=has_next, other=0)
                else:
                    j_s = tl.load(IDX + start + ck0 // BS)
                    b_s = tl.load(BID + start + ck0 // BS)
                if A_CONTIG:
                    a_ptrs = a_rows + (j_s * BS + k_in)[None, :]
                else:
                    a_ptrs = a_rows + (j_s * BS + k_in)[None, :] * stride_aj
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                blk = S + b_s.to(tl.int64) * (BS * BS)
                if S_T:
                    # stored element (i, k) at i*BS + k: the contiguous run is along k
                    s = tl.trans(tl.load(blk + offs_i[:, None] * BS + k_in[None, :]))
                else:
                    # stored element (i, k) at k*BS + i: the contiguous run is along i
                    s = tl.load(blk + k_in[:, None] * BS + offs_i[None, :])
                if TRANS_DOT:
                    acc = tl.dot(tl.trans(s), tl.trans(a), acc)
                else:
                    acc = tl.dot(a, s, acc)
                if PREFETCH_INDEX:
                    j_s = j_n
                    b_s = b_n
        else:
            offs_ck = k_begin + tl.arange(0, TILE_K)
            mask_k = offs_ck < k_end
            j_blk = tl.load(IDX + start + offs_ck // BS, mask=mask_k, other=0)
            b_id = tl.load(BID + start + offs_ck // BS, mask=mask_k, other=0)
            for ck0 in range(k_begin, k_end, TILE_K):
                offs_ck = ck0 + tl.arange(0, TILE_K)
                mask_k = offs_ck < k_end
                jj = offs_ck % BS
                if PREFETCH_INDEX:
                    offs_nk = offs_ck + TILE_K
                    mask_nk = offs_nk < k_end
                    j_next = tl.load(IDX + start + offs_nk // BS, mask=mask_nk, other=0)
                    b_next = tl.load(BID + start + offs_nk // BS, mask=mask_nk, other=0)
                else:
                    j_blk = tl.load(IDX + start + offs_ck // BS, mask=mask_k, other=0)
                    b_id = tl.load(BID + start + offs_ck // BS, mask=mask_k, other=0)
                if DENSE_INDEX:
                    # Ceiling diagnostic, valid only for a layout that keeps every block:
                    # the compacted K position is then the dense column, so the A tile is a
                    # provably contiguous run (16-byte loads) instead of a gathered one.
                    a_cols = offs_ck
                else:
                    a_cols = j_blk * BS + jj
                a_ptrs = a_rows + a_cols[None, :] * stride_aj
                if MASK_M and MASK_K:
                    a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                elif MASK_M:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                elif MASK_K:
                    a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
                else:
                    a = tl.load(a_ptrs)
                s_ptrs = (
                    S + b_id[:, None].to(tl.int64) * (BS * BS)
                    + jj[:, None] * s_j + offs_i[None, :] * s_i
                )
                if MASK_K:
                    s = tl.load(s_ptrs, mask=mask_k[:, None], other=0.0)
                else:
                    s = tl.load(s_ptrs)
                if TRANS_DOT:
                    acc = tl.dot(tl.trans(s), tl.trans(a), acc)
                else:
                    acc = tl.dot(a, s, acc)
                if PREFETCH_INDEX:
                    j_blk = j_next
                    b_id = b_next

        if TRANS_DOT:
            acc = tl.trans(acc)

        out_ptrs = (
            OUT + offs_m[:, None].to(tl.int64) * stride_om
            + (r * BS + offs_i)[None, :] * stride_oi
        )
        if ATOMIC:
            tl.atomic_add(out_ptrs, acc, mask=mask_m[:, None])
        elif MASK_M:
            tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=mask_m[:, None])
        else:
            tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))

    # ---- sparse = dense^T x dense (weight gradient) --------------------------------

    @triton.jit
    def _bsr_from_dense_kernel(
        A, B, S, SCR, PTR, IDX, BID,
        M_BEGIN, M_END, ROWS, RI,
        stride_az, stride_am, stride_ai,
        stride_bz, stride_bm, stride_bj,
        stride_sz, s_i, s_j,
        BS: tl.constexpr, ACCUM: tl.constexpr,
        TILE_M: tl.constexpr, TILE_I: tl.constexpr, TILE_J: tl.constexpr,
        J_FAST: tl.constexpr,
    ):
        # S_blk[i, jj] for kept block (r, j_blk) = sum_m A[m, r*BS + i] * B[m, j_blk*BS + jj]
        #
        # One launch sums rows [M_BEGIN, M_END). ACCUM says what happens to the tile:
        #   0  the launch covers all of M: store to S in its dtype (the single-launch form)
        #   1  first chunk of several:     store the fp32 partial sum to the scratch SCR
        #   2  a middle chunk:             SCR += partial sum
        #   3  the last chunk:             S = (SCR + partial sum) in S's dtype
        # Launches run one after another and each output tile belongs to one program, so
        # the read-modify-write needs no atomics (atomic split-M was 1.5-2x slower: A100,
        # 2026-11-05). ROWS, the nominal rows per launch, is only the autotuner's key.
        SUB: tl.constexpr = BS // TILE_I
        # Launch order. J_FAST = 1 puts the compacted-column tile on the fast grid axis, so
        # programs that run together share one block-row's A column strip.
        if J_FAST:
            pid_j = tl.program_id(0)
            pid_i = tl.program_id(1)
        else:
            pid_i = tl.program_id(0)
            pid_j = tl.program_id(1)
        z = tl.program_id(2)
        r = pid_i // SUB
        sub = pid_i % SUB

        start = tl.load(PTR + r)
        end = tl.load(PTR + r + 1)
        length = (end - start) * BS
        cj0 = pid_j * TILE_J
        if cj0 >= length:
            return

        offs_cj = cj0 + tl.arange(0, TILE_J)
        mask_j = offs_cj < length
        slot = offs_cj // BS
        jj = offs_cj % BS
        j_blk = tl.load(IDX + start + slot, mask=mask_j, other=0)
        b_id = tl.load(BID + start + slot, mask=mask_j, other=0)
        b_cols = j_blk * BS + jj
        i_in = sub * TILE_I + tl.arange(0, TILE_I)
        offs_i = r * BS + i_in

        A += z.to(tl.int64) * stride_az
        B += z.to(tl.int64) * stride_bz
        S += z.to(tl.int64) * stride_sz
        SCR += z.to(tl.int64) * stride_sz

        acc = tl.zeros((TILE_I, TILE_J), dtype=tl.float32)
        for m0 in range(M_BEGIN, M_END, TILE_M):
            offs_m = m0 + tl.arange(0, TILE_M)
            mask_m = offs_m < M_END
            a = tl.load(
                A + offs_m[:, None].to(tl.int64) * stride_am + offs_i[None, :] * stride_ai,
                mask=mask_m[:, None], other=0.0,
            )
            b = tl.load(
                B + offs_m[:, None].to(tl.int64) * stride_bm + b_cols[None, :] * stride_bj,
                mask=mask_m[:, None] & mask_j[None, :], other=0.0,
            )
            acc = tl.dot(tl.trans(a), b, acc)

        tile = b_id[None, :].to(tl.int64) * (BS * BS) + i_in[:, None] * s_i + jj[None, :] * s_j
        mask_t = mask_j[None, :]
        if ACCUM == 0:
            tl.store(S + tile, acc.to(S.dtype.element_ty), mask=mask_t)
        elif ACCUM == 1:
            tl.store(SCR + tile, acc, mask=mask_t)
        elif ACCUM == 2:
            tl.store(SCR + tile, tl.load(SCR + tile, mask=mask_t, other=0.0) + acc, mask=mask_t)
        else:
            total = tl.load(SCR + tile, mask=mask_t, other=0.0) + acc
            tl.store(S + tile, total.to(S.dtype.element_ty), mask=mask_t)

    # ---- weight gradient, whole-block form -----------------------------------------

    @triton.jit
    def _bsr_from_dense_blocks_kernel(
        A, B, S, PTR, IDX, BID,
        M, RI,
        stride_az, stride_am, stride_ai,
        stride_bz, stride_bm, stride_bj,
        stride_sz, s_i, s_j,
        BS: tl.constexpr, A_CONTIG: tl.constexpr, B_CONTIG: tl.constexpr,
        TILE_M: tl.constexpr, TILE_I: tl.constexpr, NB: tl.constexpr,
    ):
        # Same product as _bsr_from_dense_kernel. A program owns TILE_I rows of block-row r
        # and NB whole kept blocks of it. Each block's B columns are one contiguous run
        # (scalar block index, no gathered column vector), the A tile is loaded once per
        # M step and reused by all NB blocks, and each block has its own accumulator.
        SUB: tl.constexpr = BS // TILE_I
        pid_i = tl.program_id(0)
        pid_g = tl.program_id(1)
        z = tl.program_id(2)
        r = pid_i // SUB
        sub = pid_i % SUB

        start = tl.load(PTR + r)
        end = tl.load(PTR + r + 1)
        slot0 = start + pid_g * NB
        if slot0 >= end:
            return

        i_in = sub * TILE_I + tl.arange(0, TILE_I)
        jj = tl.arange(0, BS)
        A += z.to(tl.int64) * stride_az
        B += z.to(tl.int64) * stride_bz
        S += z.to(tl.int64) * stride_sz

        j0 = tl.load(IDX + slot0)
        id0 = tl.load(BID + slot0)
        acc0 = tl.zeros((TILE_I, BS), dtype=tl.float32)
        if NB >= 2:
            ok1 = slot0 + 1 < end
            j1 = tl.load(IDX + slot0 + 1, mask=ok1, other=0)
            id1 = tl.load(BID + slot0 + 1, mask=ok1, other=0)
            acc1 = tl.zeros((TILE_I, BS), dtype=tl.float32)
        if NB >= 4:
            ok2 = slot0 + 2 < end
            j2 = tl.load(IDX + slot0 + 2, mask=ok2, other=0)
            id2 = tl.load(BID + slot0 + 2, mask=ok2, other=0)
            acc2 = tl.zeros((TILE_I, BS), dtype=tl.float32)
            ok3 = slot0 + 3 < end
            j3 = tl.load(IDX + slot0 + 3, mask=ok3, other=0)
            id3 = tl.load(BID + slot0 + 3, mask=ok3, other=0)
            acc3 = tl.zeros((TILE_I, BS), dtype=tl.float32)

        for m0 in range(0, M, TILE_M):
            offs_m = m0 + tl.arange(0, TILE_M)
            mask_m = (offs_m < M)[:, None]
            rows_a = A + offs_m[:, None].to(tl.int64) * stride_am
            rows_b = B + offs_m[:, None].to(tl.int64) * stride_bm
            if A_CONTIG:
                a = tl.load(rows_a + (r * BS + i_in)[None, :], mask=mask_m, other=0.0)
            else:
                a = tl.load(rows_a + (r * BS + i_in)[None, :] * stride_ai, mask=mask_m, other=0.0)
            at = tl.trans(a)
            if B_CONTIG:
                b0 = tl.load(rows_b + (j0 * BS + jj)[None, :], mask=mask_m, other=0.0)
            else:
                b0 = tl.load(rows_b + (j0 * BS + jj)[None, :] * stride_bj, mask=mask_m, other=0.0)
            acc0 = tl.dot(at, b0, acc0)
            if NB >= 2:
                if B_CONTIG:
                    b1 = tl.load(rows_b + (j1 * BS + jj)[None, :], mask=mask_m, other=0.0)
                else:
                    b1 = tl.load(rows_b + (j1 * BS + jj)[None, :] * stride_bj, mask=mask_m, other=0.0)
                acc1 = tl.dot(at, b1, acc1)
            if NB >= 4:
                if B_CONTIG:
                    b2 = tl.load(rows_b + (j2 * BS + jj)[None, :], mask=mask_m, other=0.0)
                    b3 = tl.load(rows_b + (j3 * BS + jj)[None, :], mask=mask_m, other=0.0)
                else:
                    b2 = tl.load(rows_b + (j2 * BS + jj)[None, :] * stride_bj, mask=mask_m, other=0.0)
                    b3 = tl.load(rows_b + (j3 * BS + jj)[None, :] * stride_bj, mask=mask_m, other=0.0)
                acc2 = tl.dot(at, b2, acc2)
                acc3 = tl.dot(at, b3, acc3)

        in_blk = i_in[:, None] * s_i + jj[None, :] * s_j
        all_true = in_blk >= 0
        dtype = S.dtype.element_ty
        tl.store(S + id0.to(tl.int64) * (BS * BS) + in_blk, acc0.to(dtype))
        if NB >= 2:
            tl.store(S + id1.to(tl.int64) * (BS * BS) + in_blk, acc1.to(dtype), mask=all_true & ok1)
        if NB >= 4:
            tl.store(S + id2.to(tl.int64) * (BS * BS) + in_blk, acc2.to(dtype), mask=all_true & ok2)
            tl.store(S + id3.to(tl.int64) * (BS * BS) + in_blk, acc3.to(dtype), mask=all_true & ok3)

    # ---- autotune spaces -----------------------------------------------------------
    # The tile is decoupled from the block, so the config space is one product
    # filtered per call by (M, BS): the filter is the block-size-aware part of the
    # Bug-3 fix, not a hardcoded table per block size.

    def _dxs_configs():
        cfgs = []
        # ~100 configs survive the per-call filter at most; stages 3-4 only (2 rarely wins
        # on A100/H100 for matmul-shaped loops) and split-K in powers of 4 keep tuning time
        # within the GPU session budget. Widen here if the sweep shows a config at an edge.
        for tm, tn, tk, w, st in itertools.product(
            (16, 64, 128, 256), (16, 32, 64, 128), (32, 64, 128), (4, 8), (3, 4)
        ):
            for sk in ((1, 4, 16) if tm == 16 else (1,)):
                cfgs.append(triton.Config(
                    {"TILE_M": tm, "TILE_N": tn, "TILE_K": tk, "GROUP_M": 8, "SPLIT_K": sk,
                     "TRANS_DOT": 0},
                    num_warps=w, num_stages=st,
                ))
        # Transposed product, acc^T (TILE_N, TILE_M) += S_tile^T @ A_tile^T, on tall tiles.
        # On H100 the 512 x 64 tile in this form is 12-20% faster than the best plain tile
        # at block 64 (forward 1.04 -> 0.92x cuBLAS at 50% sparsity, input gradient
        # 1.15 -> 0.93x), and 256 x 128 about 5% at block 128; on A100 it is slower
        # (0.83 vs 0.71x), so it is an autotuned choice, not a default (2026-11-05).
        for tm, tn, tk, st in itertools.product((256, 512), (64, 128), (32, 64), (3, 4)):
            cfgs.append(triton.Config(
                {"TILE_M": tm, "TILE_N": tn, "TILE_K": tk, "GROUP_M": 8, "SPLIT_K": 1,
                 "TRANS_DOT": 1},
                num_warps=8, num_stages=st,
            ))
        return cfgs

    def _dxs_prune(configs, named_args, **kwargs):
        args = {**named_args, **kwargs}
        M, BS, atomic = args["M"], args["BS"], args["ATOMIC"]
        small = M <= DECODE_M
        keep = []
        for c in configs:
            k = c.kwargs
            if k["TILE_N"] > BS:
                continue  # a program covers at most one block-row
            per_thread = k["TILE_M"] * k["TILE_N"] // (32 * c.num_warps)  # fp32 acc registers
            if small:
                # Decode regime: M <= 16 rows, so TILE_M = 16, 4 warps, and no lower bound
                # on work per thread (with BS = 16 it would empty the list). Split-K only
                # on the atomic path; with direct stores the grid is RI * BS/TILE_N programs,
                # already hundreds at TILE_N = 16, so split-K buys nothing but launches.
                if k["TILE_M"] != 16 or c.num_warps != 4:
                    continue
                if not atomic and k["SPLIT_K"] != 1:
                    continue
            else:
                if k["TILE_M"] == 16 or k["SPLIT_K"] != 1:
                    continue
                if k["TILE_M"] > 64 and M <= 64:
                    continue
                if per_thread < 8:
                    continue  # too little work per thread
            if per_thread > 128:
                continue  # register pressure -> spills
            keep.append(c)
        assert keep, f"autotune filter left no configs for M={M}, BS={BS}, atomic={atomic}"
        return keep

    def _sdd_configs():
        return [
            triton.Config({"TILE_M": tm, "TILE_I": ti, "TILE_J": tj, "J_FAST": 0},
                          num_warps=w, num_stages=st)
            # TILE_J = 256 is there for block 64: TILE_I is capped at the block, and the
            # 64 x 256 tile is 10-15% faster than 64 x 128 on A100 (paired probe, 2026-11-05).
            for tm, ti, tj, w, st in itertools.product(
                (32, 64, 128), (16, 32, 64, 128), (32, 64, 128, 256), (4, 8), (3, 4)
            )
        ]

    def _sdd_blocks_configs():
        return [
            triton.Config({"TILE_M": tm, "TILE_I": ti, "NB": nb}, num_warps=w, num_stages=st)
            for tm, ti, nb, w, st in itertools.product(
                (32, 64, 128), (16, 32, 64, 128), (1, 2, 4), (4, 8), (3, 4)
            )
        ]

    def _sdd_blocks_prune(configs, named_args, **kwargs):
        args = {**named_args, **kwargs}
        BS = args["BS"]
        keep = []
        for c in configs:
            k = c.kwargs
            if k["TILE_I"] > BS:
                continue
            per_thread = k["NB"] * k["TILE_I"] * BS // (32 * c.num_warps)
            if per_thread > 128 or (per_thread < 8 and BS > 16):
                continue
            keep.append(c)
        assert keep, f"autotune filter left no configs for BS={BS}"
        return keep

    def _sdd_prune(configs, named_args, **kwargs):
        args = {**named_args, **kwargs}
        BS = args["BS"]
        keep = []
        for c in configs:
            k = c.kwargs
            if k["TILE_I"] > BS:
                continue
            per_thread = k["TILE_I"] * k["TILE_J"] // (32 * c.num_warps)
            if per_thread > 128 or per_thread < 8:
                continue
            keep.append(c)
        assert keep, f"autotune filter left no configs for BS={BS}"
        return keep

    # No on-disk autotune cache (cache_results): with a key that omits the matrix
    # shape, a cache written by one process (the GPU tests, on 8x6-block matrices)
    # was reused by the next (the sweep, on 1.7B shapes) and picked TILE_M=64,
    # TILE_N=16 for every M=256 cell: 2.4x slower than a fresh tune (A100, 2026-11-04).
    autotune_kwargs = {}
    # Each candidate is timed after a warm-up. The default (25 ms) is shorter than the
    # GPU's idle-clock ramp (bench/timing.py), so a candidate timed right after its own
    # compile ran up to 24% slow and the ranking depended on compile times.
    import inspect

    if "do_bench" in inspect.signature(triton.autotune).parameters:
        import triton.testing

        warm_ms = float(os.environ.get("SPARTAN_AUTOTUNE_WARM_MS", "300"))
        autotune_kwargs["do_bench"] = lambda kernel_call, quantiles: triton.testing.do_bench(
            kernel_call, warmup=warm_ms, rep=100, quantiles=quantiles
        )

    # Single-config mode for compile debugging and A/B timing:
    #   SPARTAN_V2_CONFIG="TILE_M=64,TILE_N=64,TILE_K=64,SPLIT_K=1,GROUP_M=8,num_warps=4,num_stages=3"
    #   SPARTAN_V2_SDD_CONFIG="TILE_M=64,TILE_I=64,TILE_J=64,num_warps=4,num_stages=3"
    # Pinned configs skip the filter, so TILE_N/TILE_I must respect the block size.
    def _pinned(env_name):
        raw = os.environ.get(env_name)
        if not raw:
            return None
        kv = dict(item.split("=") for item in raw.split(","))
        nw, ns = int(kv.pop("num_warps", 4)), int(kv.pop("num_stages", 3))
        if env_name == "SPARTAN_V2_SDD_CONFIG":
            kv.setdefault("J_FAST", 0)
        if env_name == "SPARTAN_V2_CONFIG":
            kv.setdefault("TRANS_DOT", 0)
        return [triton.Config({k: int(v) for k, v in kv.items()}, num_warps=nw, num_stages=ns)]

    # Autotune key: one tune per (rows, block-rows of the sparse operand, block,
    # regime). RI separates the GPU-test matrices from the model shapes and gate/up
    # from down. LEN_MAX (sparsity) is left out: it changes the loop count, not the
    # tile choice, and keying on it cost ~40 s per new shape on A100 (the GPU test
    # suite went from 2 min pinned to 44 min autotuned).
    pinned = _pinned("SPARTAN_V2_CONFIG")
    dense_times_bsr = triton.autotune(
        configs=pinned or _dxs_configs(),
        key=["M", "RI", "BS", "ATOMIC", "S_T", "SCALAR_INDEX"],
        prune_configs_by=None if pinned else {"early_config_prune": _dxs_prune},
        reset_to_zero=["OUT"],  # atomic path accumulates; keep tuning runs honest
        **autotune_kwargs,
    )(_dense_times_bsr_kernel)

    pinned_sdd = _pinned("SPARTAN_V2_SDD_CONFIG")
    bsr_from_dense = triton.autotune(
        configs=pinned_sdd or _sdd_configs(),
        key=["ROWS", "RI", "BS"],
        prune_configs_by=None if pinned_sdd else {"early_config_prune": _sdd_prune},
        **autotune_kwargs,
    )(_bsr_from_dense_kernel)

    pinned_blocks = _pinned("SPARTAN_V2_SDD_BLOCKS_CONFIG")
    bsr_from_dense_blocks = triton.autotune(
        configs=pinned_blocks or _sdd_blocks_configs(),
        key=["M", "RI", "BS", "B_CONTIG"],
        prune_configs_by=None if pinned_blocks else {"early_config_prune": _sdd_blocks_prune},
        **autotune_kwargs,
    )(_bsr_from_dense_blocks_kernel)

    _triton_mod = types.SimpleNamespace(
        triton=triton, dense_times_bsr=dense_times_bsr, bsr_from_dense=bsr_from_dense,
        bsr_from_dense_blocks=bsr_from_dense_blocks,
    )
    return _triton_mod


DECODE_M = 16  # at or below this many rows the forward is a weight stream (decode regime)
# Decode path. "direct": one TILE_M=16 program per (block-row, TILE_N sub-tile) streams
# its whole compacted row and stores bf16. "atomic": split-K programs add fp32 partial
# sums into a scratch buffer (3 launches: zero, kernel, copy). Measured on A100 at
# M=1, 50% sparsity (results/quick_a100_v2_{direct,atomic}.csv, 2026-11-04):
#   gate/up (N=6144, 384 direct programs at TILE_N=16): direct 0.024 ms, atomic 0.040
#   down    (N=2048, 128 direct programs):                direct 0.040 ms, atomic 0.038
# So direct wins once there are enough programs to cover the SMs about twice over,
# and split-K is what fills the machine below that. "auto" applies that rule.
DECODE_MODE = __import__("os").environ.get("SPARTAN_V2_DECODE", "auto")  # auto|direct|atomic
DECODE_PROGRAMS_PER_SM = 2
# Index prefetch in the forward kernel: "1" = when the block-rows keep >= 8 blocks on
# average (short loops do not amortize the extra masked loads), "always", "0" = never.
PREFETCH_INDEX = __import__("os").environ.get("SPARTAN_V2_PREFETCH", "1")
PREFETCH_MIN_BLOCKS_PER_ROW = 8
# Scalar-index contiguous loads in the forward kernel whenever TILE_K divides the block
# ("1"), or the vector-index gather everywhere ("0"). See the kernel body.
SCALAR_INDEX = __import__("os").environ.get("SPARTAN_V2_SCALAR_INDEX", "0") == "1"
# Drop load and store masks in the forward kernel where the shapes make them all-true
# (see the kernel body). "0" keeps every mask.
UNMASKED_LOADS = __import__("os").environ.get("SPARTAN_V2_UNMASKED", "0") == "1"
# Explicit-config override for scripts/kernel_probe.py: when a kernel's entry is a dict of
# constexprs plus num_warps / num_stages, the wrapper launches the un-tuned kernel with
# exactly that config instead of the autotuner's pick. None (the default) = autotune.
CONFIG_OVERRIDE: dict = {"dense_times_bsr": None, "bsr_from_dense": None,
                         "bsr_from_dense_blocks": None}
# Weight-gradient kernel form: "gather" (compacted-column tile, the original) or "blocks"
# (whole kept blocks per program, contiguous loads; see _bsr_from_dense_blocks_kernel).
SDD_FORM = __import__("os").environ.get("SPARTAN_V2_SDD_FORM", "gather")
# Weight-gradient row blocking: sum M in chunks of this many rows, one launch per chunk,
# partial sums carried in an fp32 scratch (0 = one launch over all of M). A chunk's rows
# of both dense operands then fit in L2 while every output tile reads them. See
# _bsr_from_dense_kernel.
SDD_CHUNK_ROWS = int(__import__("os").environ.get("SPARTAN_V2_SDD_CHUNK_ROWS", "0"))
_sm_count_cache: dict = {}


def _sm_count(device) -> int:
    key = torch.device(device).index
    if key not in _sm_count_cache:
        _sm_count_cache[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _sm_count_cache[key]


def _use_atomic(M: int, n_cols: int, device) -> bool:
    if M > DECODE_M:
        return False
    if DECODE_MODE != "auto":
        return DECODE_MODE == "atomic"
    direct_programs = n_cols // 16  # TILE_N=16 is the finest sub-tile the autotuner may pick
    return direct_programs < DECODE_PROGRAMS_PER_SM * _sm_count(device)


def dense_times_bsr(A, vals, index: BSRIndex, s_i, s_j, out, block, backend="triton"):
    """out[z, m, r*block + i] = sum_j A[z, m, j] * S[z, i, j]  (A: (Z, M, J), out: (Z, M, RI*block)).

    S is the block-sparse matrix described by `index` (one entry per block-row r,
    listing block-columns j_blk and storage ids) and the (Z, nnz, block, block)
    `vals`, read with intra-block strides (s_i, s_j). A and out may be
    non-contiguous views (that is how dsd/sdd and the gradients reuse this one
    kernel); only their strides are passed down.
    """
    Z, M, _ = A.shape
    if backend == "torch":
        _torch_dense_times_bsr(A, vals, index, s_i, s_j, out, block)
        return out
    t = _triton()
    atomic = _use_atomic(M, out.shape[-1], A.device)
    target = out
    if atomic:
        # split-K partial sums land in fp32 via atomics; cast into the real output after
        target = torch.zeros(out.shape, dtype=torch.float32, device=out.device)
    grid = lambda meta: (
        t.triton.cdiv(M, meta["TILE_M"]) * index.n_rows * (block // meta["TILE_N"]),
        Z * meta["SPLIT_K"],
    )
    if PREFETCH_INDEX == "always":
        prefetch = True
    elif PREFETCH_INDEX == "1":
        prefetch = index.nnz >= PREFETCH_MIN_BLOCKS_PER_ROW * index.n_rows
    else:
        prefetch = False
    override = CONFIG_OVERRIDE["dense_times_bsr"]
    kernel = t.dense_times_bsr.fn if override else t.dense_times_bsr
    consts = dict(
        BS=block, ATOMIC=atomic, PREFETCH_INDEX=prefetch,
        SCALAR_INDEX=SCALAR_INDEX and (s_i, s_j) in ((1, block), (block, 1)),
        A_CONTIG=A.stride(2) == 1, S_T=s_i == block and block > 1,
        DENSE_INDEX=False, UNMASKED=UNMASKED_LOADS, M_POW2=min(M & -M, 1024),
    )
    if override:  # an explicit config bypasses the autotuner, which otherwise sets TRANS_DOT
        consts = {"TRANS_DOT": 0, **consts, **override}
    kernel[grid](
        A, vals, target, index.ptr, index.idx, index.bid,
        M, index.n_rows, index.max_nnz * block,
        A.stride(0), A.stride(1), A.stride(2),
        vals.stride(0), s_i, s_j,
        target.stride(0), target.stride(1), target.stride(2),
        **consts,
    )
    if atomic:
        out.copy_(target)
    return out


def bsr_from_dense(A, B, index: BSRIndex, s_i, s_j, vals_out, block, backend="triton"):
    """vals_out[z, blk(i_blk, j_blk)][i, j] = sum_m A[z, m, i_blk*block + i] * B[z, m, j_blk*block + j].

    A: (Z, M, RI*block), B: (Z, M, J). Every kept block is written exactly once.
    """
    Z, M, _ = A.shape
    if backend == "torch":
        _torch_bsr_from_dense(A, B, index, s_i, s_j, vals_out, block)
        return vals_out
    t = _triton()
    if SDD_FORM == "blocks":
        def grid_blocks(meta):
            return (index.n_rows * (block // meta["TILE_I"]),
                    t.triton.cdiv(max(index.max_nnz, 1), meta["NB"]), Z)

        override = CONFIG_OVERRIDE["bsr_from_dense_blocks"]
        kernel = t.bsr_from_dense_blocks.fn if override else t.bsr_from_dense_blocks
        kernel[grid_blocks](
            A, B, vals_out, index.ptr, index.idx, index.bid,
            M, index.n_rows,
            A.stride(0), A.stride(1), A.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            vals_out.stride(0), s_i, s_j,
            BS=block, A_CONTIG=A.stride(2) == 1, B_CONTIG=B.stride(2) == 1, **(override or {}),
        )
        return vals_out

    def grid(meta):
        n_i = index.n_rows * (block // meta["TILE_I"])
        n_j = t.triton.cdiv(max(index.max_nnz, 1) * block, meta["TILE_J"])
        return (n_j, n_i, Z) if meta["J_FAST"] else (n_i, n_j, Z)

    override = dict(CONFIG_OVERRIDE["bsr_from_dense"] or {})
    chunk_rows = override.pop("CHUNK_ROWS", SDD_CHUNK_ROWS)
    kernel = t.bsr_from_dense.fn if override else t.bsr_from_dense
    if override:
        override.setdefault("J_FAST", 0)
    bounds = list(range(0, M, chunk_rows)) + [M] if 0 < chunk_rows < M else [0, M]
    chunked = len(bounds) > 2
    # fp32 partial sums between launches; never read before the first chunk writes it
    scratch = torch.empty(vals_out.shape, dtype=torch.float32, device=vals_out.device) if chunked else vals_out
    for c in range(len(bounds) - 1):
        accum = 0 if not chunked else 1 if c == 0 else 3 if c == len(bounds) - 2 else 2
        kernel[grid](
            A, B, vals_out, scratch, index.ptr, index.idx, index.bid,
            bounds[c], bounds[c + 1], chunk_rows if chunked else M, index.n_rows,
            A.stride(0), A.stride(1), A.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            vals_out.stride(0), s_i, s_j,
            BS=block, ACCUM=accum, **override,
        )
    return vals_out


# ---------------------------------------------------------------------------------
# Autograd plumbing: every mode and gradient is one of the two kernels with the
# right operand views, index axis and intra-block strides.
# ---------------------------------------------------------------------------------


def _as3(x4: torch.Tensor) -> torch.Tensor:
    """(Z, 1, rows, cols) -> (Z, rows, cols) view."""
    if x4.dim() != 4 or x4.shape[1] != 1:
        raise NotImplementedError(f"dense operands must be (Z, 1, rows, cols); got {tuple(x4.shape)}")
    return x4[:, 0]


class _BlockSparseMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, mm: "matmul"):
        ctx.save_for_backward(a, b)
        ctx.mm = mm
        return mm._forward(a, b)

    @staticmethod
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        mm = ctx.mm
        da = mm._grad_a(a, b, dc) if ctx.needs_input_grad[0] else None
        db = mm._grad_b(a, b, dc) if ctx.needs_input_grad[1] else None
        return da, db, None


class matmul:  # lowercase mirrors the vendored class name/interface on purpose
    """Callable block-sparse matmul for one (layout, block, mode); see module docstring.

    `layout` is (H=1, R, C) or (R, C) over the *sparse operand's* block grid:
        dds: B is (K x N) -> layout (K/block, N/block)
        dsd: A is (M x K) -> layout (M/block, K/block)
        sdd: C is (M x N) -> layout (M/block, N/block)
    The sparse operand's values are (Z, nnz, block, block), blocks in row-major
    layout order, each block stored as it appears in the matrix (not transposed).
    """

    def __init__(self, layout, block, mode, device, trans_a=False, trans_b=False, trans_c=False,
                 backend="triton"):
        if mode not in ("sdd", "dsd", "dds"):
            raise NotImplementedError("Supported modes are: sdd, dsd, dds")
        if trans_a or trans_b or trans_c:
            raise NotImplementedError("transposed operands are not supported; pass views instead")
        if backend not in ("triton", "torch"):
            raise ValueError(f"backend must be 'triton' or 'torch', got {backend!r}")
        layout = torch.as_tensor(layout)
        if layout.dim() == 3:
            if layout.shape[0] != 1:
                raise NotImplementedError("H > 1 layouts are not supported")
            layout = layout[0]
        self.layout = layout.to(torch.int64)
        self.block = int(block)
        self.mode = mode
        self.device = device
        self.backend = backend
        self.spdims = (1, *self.layout.shape)
        self.nnz = int(self.layout.sum())
        if self.nnz == 0:
            raise ValueError("layout has no kept blocks; the compressed operand would be empty")
        self.by_row = BSRIndex(self.layout, "row", device)
        self.by_col = BSRIndex(self.layout, "col", device)

    # -- helpers --------------------------------------------------------------------

    def _dense_out(self, like, rows, cols):
        return torch.empty((like.shape[0], 1, rows, cols), dtype=like.dtype, device=like.device)

    def _sparse_out(self, like):
        return torch.empty((like.shape[0], self.nnz, self.block, self.block),
                           dtype=like.dtype, device=like.device)

    def _dxs(self, A3, vals, index, s_i, s_j, out3):
        return dense_times_bsr(A3, vals, index, s_i, s_j, out3, self.block, self.backend)

    def _sdd(self, A3, B3, index, s_i, s_j, vals_out):
        return bsr_from_dense(A3, B3, index, s_i, s_j, vals_out, self.block, self.backend)

    # -- forward ----------------------------------------------------------------------

    def _forward(self, a, b):
        bs, R, C = self.block, *self.layout.shape
        if self.mode == "dds":
            # c[m, n] = sum_k a[m, k] B[k, n]; B over (RK=R, RN=C). Rows of S are n: index by col.
            # Block element (i=n_in, j=k_in) is stored at k_in*bs + n_in -> (s_i, s_j) = (1, bs).
            A3 = _as3(a)
            c = self._dense_out(a, A3.shape[1], C * bs)
            self._dxs(A3, b, self.by_col, 1, bs, _as3(c))
            return c
        if self.mode == "dsd":
            # c[m, n] = sum_k A[m, k] b[k, n]; A over (RM=R, RK=C). Compute c^T[n, m] =
            # sum_k b^T[n, k] A[m, k]: dense operand b^T, S rows are m: index by row,
            # block element (i=m_in, j=k_in) at m_in*bs + k_in -> (bs, 1); write c^T view.
            B3 = _as3(b)
            c = self._dense_out(b, R * bs, B3.shape[2])
            self._dxs(B3.transpose(1, 2), a, self.by_row, bs, 1, _as3(c).transpose(1, 2))
            return c
        # sdd: C[m, n] = sum_k a[m, k] b[k, n]; C over (RM=R, RN=C). S[i=m, j=n] = sum_k a^T[k, m] b[k, n].
        A3, B3 = _as3(a), _as3(b)
        c = self._sparse_out(a)
        self._sdd(A3.transpose(1, 2), B3, self.by_row, bs, 1, c)
        return c

    # -- backward ---------------------------------------------------------------------

    def _grad_a(self, a, b, dc):
        bs = self.block
        if self.mode == "dds":
            # da[m, k] = sum_n dc[m, n] B[k, n]: S rows are k: index by row; element
            # (i=k_in, j=n_in) at k_in*bs + n_in -> (bs, 1).
            da = torch.empty_like(a)
            self._dxs(_as3(dc), b, self.by_row, bs, 1, _as3(da))
            return da
        if self.mode == "dsd":
            # da (sparse over (RM, RK)): block[m, k] = sum_n dc[m, n] b[k, n]
            #   = sum_n dc^T[n, m] b^T[n, k]  -> sdd with A'=dc^T, B'=b^T, rows m, (bs, 1).
            da = self._sparse_out(dc)
            self._sdd(_as3(dc).transpose(1, 2), _as3(b).transpose(1, 2), self.by_row, bs, 1, da)
            return da
        # sdd: da[m, k] = sum_n C[m, n] b[k, n]. Compute da^T[k, m] = sum_n b[k, n] C[m, n]:
        # dense operand b (K x N), S rows are m: index by row, element (i=m_in, j=n_in) -> (bs, 1).
        da = torch.empty_like(a)
        self._dxs(_as3(b), dc, self.by_row, bs, 1, _as3(da).transpose(1, 2))
        return da

    def _grad_b(self, a, b, dc):
        bs = self.block
        if self.mode == "dds":
            # db (sparse over (RK, RN)): block[k, n] = sum_m a[m, k] dc[m, n] -> sdd rows k, (bs, 1).
            db = self._sparse_out(dc)
            self._sdd(_as3(a), _as3(dc), self.by_row, bs, 1, db)
            return db
        if self.mode == "dsd":
            # db[k, n] = sum_m A[m, k] dc[m, n]. Compute db^T[n, k] = sum_m dc^T[n, m] A[m, k]:
            # dense operand dc^T, S rows are k: index by col, element (i=k_in, j=m_in) at
            # m_in*bs + k_in -> (1, bs); write db^T view.
            db = torch.empty_like(b)
            self._dxs(_as3(dc).transpose(1, 2), a, self.by_col, 1, bs, _as3(db).transpose(1, 2))
            return db
        # sdd: db[k, n] = sum_m a[m, k] C[m, n]: dense operand a^T (K x M), S rows are n:
        # index by col, element (i=n_in, j=m_in) at m_in*bs + n_in -> (1, bs).
        db = torch.empty_like(b)
        self._dxs(_as3(a).transpose(1, 2), dc, self.by_col, 1, bs, _as3(db))
        return db

    def __call__(self, a, b, out=None):
        if out is not None:
            raise NotImplementedError("out= is not supported")
        return _BlockSparseMatmul.apply(a, b, self)
