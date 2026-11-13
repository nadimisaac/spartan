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
        A, A2, S, S2, OUT, OUT2, OUT3, PTR, IDX, BID,
        M, RI, LEN_MAX,
        stride_az, stride_am, stride_aj,
        stride_sz, s_i, s_j,
        stride_oz, stride_om, stride_oi,
        BS: tl.constexpr, ATOMIC: tl.constexpr, FUSE: tl.constexpr,
        TILE_M: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
        GROUP_M: tl.constexpr, SPLIT_K: tl.constexpr,
        PREFETCH_INDEX: tl.constexpr, TRANS_DOT: tl.constexpr,
        UNMASKED: tl.constexpr, M_POW2: tl.constexpr,
        LOOP_STAGES: tl.constexpr, LOOP_UNROLL: tl.constexpr,
        EVICT_A: tl.constexpr, EVICT_S: tl.constexpr,
        S_T: tl.constexpr,  # not read here: the autotuner's key for "S is read transposed"
        DENSITY: tl.constexpr,  # not read here: the autotuner's key for the kept-blocks bucket
    ):
        # out[m, r*BS + i] = sum over kept blocks (r, j_blk) of A[m, j_blk*BS + jj] * S_blk[i, jj]
        #
        # FUSE joins two products that share the index into one launch (the gate and up
        # projections of a SwiGLU MLP keep the same blocks):
        #   0  one product, the kernel as it always was (A2, S2, OUT2, OUT3 are never read).
        #   1  gate, up and the activation for inference: S2 is the up store, read at the
        #      same offsets as S into a second accumulator over the *same* A tile, and
        #      OUT = silu(acc) * acc2.
        #   2  the same for training: OUT = silu(acc) * acc2 and the two pre-activations are
        #      kept for the backward pass, OUT2 = acc (gate), OUT3 = acc2 (up).
        #   3  the input gradient of the pair: a second dense operand A2 with its own store
        #      S2 is added into the one accumulator, OUT = A @ S + A2 @ S2.
        # In 1 and 2 an A tile is loaded once and used by two products, which is the only
        # way an output tile gets wider than one block of this layout: at block 64 the
        # tile is capped at 64 columns (kernel-notes 2026-11-05) and the pair makes each
        # loaded A byte do the work of a 128-column tile. Direct stores only for 1 and 2
        # (the epilogue is not additive, so no split-K).
        TWO_ACC: tl.constexpr = (FUSE == 1) or (FUSE == 2)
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
        if FUSE != 0:
            S2 += z.to(tl.int64) * stride_sz
        OUT += z.to(tl.int64) * stride_oz
        a_rows = A + offs_m[:, None].to(tl.int64) * stride_am
        if FUSE == 2:
            OUT2 += z.to(tl.int64) * stride_oz
            OUT3 += z.to(tl.int64) * stride_oz
        if FUSE == 3:
            A2 += z.to(tl.int64) * stride_az
            a2_rows = A2 + offs_m[:, None].to(tl.int64) * stride_am

        # TRANS_DOT accumulates the transposed tile, acc^T (TILE_N, TILE_M) = s^T @ a^T:
        # same loads, same result, but the product's row count is the short side of the
        # tile. The output tile is capped at one block-row along N, so at block 64 the
        # plain form is a tall 256 x 64 or 512 x 64 product. Hopper's tensor-core
        # instruction takes 64 rows per warp group and up to 256 columns, which is my
        # reading of why the transposed 64 x 512 form is 12-20% faster there; on A100 it
        # is slower. The autotuner chooses (see _dxs_configs).
        if TRANS_DOT:
            acc = tl.zeros((TILE_N, TILE_M), dtype=tl.float32)
        else:
            acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
        if TWO_ACC:
            acc2 = tl.zeros_like(acc)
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
        offs_ck = k_begin + tl.arange(0, TILE_K)
        mask_k = offs_ck < k_end
        j_blk = tl.load(IDX + start + offs_ck // BS, mask=mask_k, other=0)
        b_id = tl.load(BID + start + offs_ck // BS, mask=mask_k, other=0)
        # LOOP_STAGES / LOOP_UNROLL are tl.range's own loop attributes. Left at None the
        # loop is the plain range it always was. LOOP_STAGES asks the pipeliner to stage
        # most loads of the loop, the index vectors included, where the kernel-level
        # num_stages only stages the loads that feed tl.dot; LOOP_UNROLL unrolls the body.
        # EVICT_A / EVICT_S are L2 eviction hints on the two tile loads ("", "evict_first",
        # "evict_last"): in decode the weight is streamed once per token and A is reused
        # by every program. All four are probe switches, off by default (2026-11-12).
        for ck0 in tl.range(k_begin, k_end, TILE_K, num_stages=LOOP_STAGES,
                            loop_unroll_factor=LOOP_UNROLL):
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
            a_cols = j_blk * BS + jj
            a_ptrs = a_rows + a_cols[None, :] * stride_aj
            if MASK_M and MASK_K:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0,
                            eviction_policy=EVICT_A)
            elif MASK_M:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0, eviction_policy=EVICT_A)
            elif MASK_K:
                a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0, eviction_policy=EVICT_A)
            else:
                a = tl.load(a_ptrs, eviction_policy=EVICT_A)
            s_off = (
                b_id[:, None].to(tl.int64) * (BS * BS)
                + jj[:, None] * s_j + offs_i[None, :] * s_i
            )
            if MASK_K:
                s = tl.load(S + s_off, mask=mask_k[:, None], other=0.0, eviction_policy=EVICT_S)
            else:
                s = tl.load(S + s_off, eviction_policy=EVICT_S)
            if TRANS_DOT:
                acc = tl.dot(tl.trans(s), tl.trans(a), acc)
            else:
                acc = tl.dot(a, s, acc)
            if FUSE != 0:
                # the second store sits at the same offsets: one index, two block stores
                if MASK_K:
                    s2 = tl.load(S2 + s_off, mask=mask_k[:, None], other=0.0,
                                 eviction_policy=EVICT_S)
                else:
                    s2 = tl.load(S2 + s_off, eviction_policy=EVICT_S)
            if TWO_ACC:
                # same A tile, second product: this is the load the pair saves
                if TRANS_DOT:
                    acc2 = tl.dot(tl.trans(s2), tl.trans(a), acc2)
                else:
                    acc2 = tl.dot(a, s2, acc2)
            if FUSE == 3:
                # second dense operand, same columns, added into the one accumulator
                a2_ptrs = a2_rows + a_cols[None, :] * stride_aj
                if MASK_M and MASK_K:
                    a2 = tl.load(a2_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0,
                                 eviction_policy=EVICT_A)
                elif MASK_M:
                    a2 = tl.load(a2_ptrs, mask=mask_m[:, None], other=0.0, eviction_policy=EVICT_A)
                elif MASK_K:
                    a2 = tl.load(a2_ptrs, mask=mask_k[None, :], other=0.0, eviction_policy=EVICT_A)
                else:
                    a2 = tl.load(a2_ptrs, eviction_policy=EVICT_A)
                if TRANS_DOT:
                    acc = tl.dot(tl.trans(s2), tl.trans(a2), acc)
                else:
                    acc = tl.dot(a2, s2, acc)
            if PREFETCH_INDEX:
                j_blk = j_next
                b_id = b_next

        if TRANS_DOT:
            acc = tl.trans(acc)
        out_off = (
            offs_m[:, None].to(tl.int64) * stride_om
            + (r * BS + offs_i)[None, :] * stride_oi
        )
        if TWO_ACC:
            if TRANS_DOT:
                acc2 = tl.trans(acc2)
            if FUSE == 2:  # training keeps the two pre-activations for the backward pass
                if MASK_M:
                    tl.store(OUT2 + out_off, acc.to(OUT2.dtype.element_ty), mask=mask_m[:, None])
                    tl.store(OUT3 + out_off, acc2.to(OUT3.dtype.element_ty), mask=mask_m[:, None])
                else:
                    tl.store(OUT2 + out_off, acc.to(OUT2.dtype.element_ty))
                    tl.store(OUT3 + out_off, acc2.to(OUT3.dtype.element_ty))
            acc = acc * tl.sigmoid(acc) * acc2  # silu(gate) * up, in fp32

        out_ptrs = OUT + out_off
        if ATOMIC:
            tl.atomic_add(out_ptrs, acc, mask=mask_m[:, None])
        elif MASK_M:
            tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=mask_m[:, None])
        else:
            tl.store(out_ptrs, acc.to(OUT.dtype.element_ty))

    # ---- sparse = dense^T x dense (weight gradient) --------------------------------

    @triton.jit
    def _bsr_from_dense_kernel(
        A, B, S, PTR, IDX, BID,
        M, RI,
        stride_az, stride_am, stride_ai,
        stride_bz, stride_bm, stride_bj,
        stride_sz, s_i, s_j,
        BS: tl.constexpr,
        TILE_M: tl.constexpr, TILE_I: tl.constexpr, TILE_J: tl.constexpr,
        UNMASKED: tl.constexpr, M_POW2: tl.constexpr,
        LOOP_STAGES: tl.constexpr, LOOP_UNROLL: tl.constexpr,
        DENSITY: tl.constexpr,  # not read here: the autotuner's key for the kept-blocks bucket
    ):
        # S_blk[i, jj] for kept block (r, j_blk) = sum_m A[m, r*BS + i] * B[m, j_blk*BS + jj]
        SUB: tl.constexpr = BS // TILE_I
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

        # Same rule as the forward kernel: no row mask when no row tile hangs over M.
        MASK_M: tl.constexpr = (not UNMASKED) or (M_POW2 % TILE_M != 0)
        acc = tl.zeros((TILE_I, TILE_J), dtype=tl.float32)
        # LOOP_STAGES / LOOP_UNROLL: tl.range's loop attributes, as in the forward kernel
        # (None = the plain range this loop always was).
        for m0 in tl.range(0, M, TILE_M, num_stages=LOOP_STAGES, loop_unroll_factor=LOOP_UNROLL):
            offs_m = m0 + tl.arange(0, TILE_M)
            a_ptrs = A + offs_m[:, None].to(tl.int64) * stride_am + offs_i[None, :] * stride_ai
            b_ptrs = B + offs_m[:, None].to(tl.int64) * stride_bm + b_cols[None, :] * stride_bj
            if MASK_M:
                mask_m = offs_m < M
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                b = tl.load(b_ptrs, mask=mask_m[:, None] & mask_j[None, :], other=0.0)
            else:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs, mask=mask_j[None, :], other=0.0)
            acc = tl.dot(tl.trans(a), b, acc)

        s_ptrs = (
            S + b_id[None, :].to(tl.int64) * (BS * BS)
            + i_in[:, None] * s_i + jj[None, :] * s_j
        )
        tl.store(s_ptrs, acc.to(S.dtype.element_ty), mask=mask_j[None, :])

    # ---- backward of h = silu(g) * u, both gradients from one pass ------------------

    @triton.jit
    def _swiglu_backward_kernel(DH, G, U, DG, DU, n, BLOCK: tl.constexpr):
        # dg = dh * u * silu'(g) and du = dh * silu(g). Autograd runs this as three
        # elementwise kernels (two for the multiply, one for silu) that read six tensors
        # and write three; this reads three and writes two. The elementwise work is the
        # part of the MLP that weight sparsity does not shrink (10-15% of the dense MLP,
        # kernel-notes 2026-11-05), so its bytes are worth halving.
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
        dh = tl.load(DH + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        tl.store(DU + offs, (dh * silu).to(DU.dtype.element_ty), mask=mask)
        # silu'(g) = sig * (1 + g * (1 - sig)) = sig + silu * (1 - sig)
        tl.store(DG + offs, (dh * u * (sig + silu * (1.0 - sig))).to(DG.dtype.element_ty), mask=mask)

    swiglu_backward_kernel = triton.autotune(
        configs=[triton.Config({"BLOCK": b}, num_warps=w) for b, w in ((1024, 4), (2048, 4), (4096, 8))],
        key=["n"],
    )(_swiglu_backward_kernel)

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
        two_stores = 2 if args.get("FUSE") in (FUSE_GATE_UP_ACT, FUSE_GATE_UP_KEEP) else 1
        small = M <= DECODE_M
        keep = []
        for c in configs:
            k = c.kwargs
            if k["TILE_N"] > BS:
                continue  # a program covers at most one block-row
            per_thread = two_stores * k["TILE_M"] * k["TILE_N"] // (32 * c.num_warps)  # fp32 acc registers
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
            triton.Config({"TILE_M": tm, "TILE_I": ti, "TILE_J": tj}, num_warps=w, num_stages=st)
            # TILE_J = 256 is there for block 64: TILE_I is capped at the block, and the
            # 64 x 256 tile is 10-15% faster than 64 x 128 on A100 (paired probe, 2026-11-05).
            for tm, ti, tj, w, st in itertools.product(
                (32, 64, 128), (16, 32, 64, 128), (32, 64, 128, 256), (4, 8), (3, 4)
            )
        ]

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
    # Timing candidates as a replayed CUDA graph instead (bench/timing.time_graph) was
    # tried on 2026-11-05: the same picks on A100, two different weight-gradient picks
    # on H100, and the same training step either way (307.4 against 308.5 ms), so
    # Triton's benchmark stays.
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
        if env_name == "SPARTAN_V2_CONFIG":
            kv.setdefault("TRANS_DOT", 0)
        return [triton.Config({k: int(v) for k, v in kv.items()}, num_warps=nw, num_stages=ns)]

    # Autotune key: one tune per (rows, block-rows of the sparse operand, block,
    # regime). RI separates the GPU-test matrices from the model shapes and gate/up
    # from down. LEN_MAX (sparsity) is left out: it changes the loop count, not the
    # tile choice, and keying on it cost ~40 s per new shape on A100 (the GPU test
    # suite went from 2 min pinned to 44 min autotuned). DENSITY is the coarse
    # alternative: 0 unless TUNE_BY_DENSITY is on, else log2 of the kept blocks per
    # block-row, so 50%, 80% and 90% at one shape tune separately and nothing else does.
    pinned = _pinned("SPARTAN_V2_CONFIG")
    dense_times_bsr = triton.autotune(
        configs=pinned or _dxs_configs(),
        key=["M", "RI", "BS", "ATOMIC", "S_T", "FUSE", "DENSITY"],
        prune_configs_by=None if pinned else {"early_config_prune": _dxs_prune},
        reset_to_zero=["OUT"],  # atomic path accumulates; keep tuning runs honest
        **autotune_kwargs,
    )(_dense_times_bsr_kernel)

    pinned_sdd = _pinned("SPARTAN_V2_SDD_CONFIG")
    bsr_from_dense = triton.autotune(
        configs=pinned_sdd or _sdd_configs(),
        key=["M", "RI", "BS", "DENSITY"],
        prune_configs_by=None if pinned_sdd else {"early_config_prune": _sdd_prune},
        **autotune_kwargs,
    )(_bsr_from_dense_kernel)

    _triton_mod = types.SimpleNamespace(
        triton=triton, dense_times_bsr=dense_times_bsr, bsr_from_dense=bsr_from_dense,
        swiglu_backward=swiglu_backward_kernel,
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
# Index prefetch in the forward kernel, on unless SPARTAN_V2_PREFETCH=0 (the ablation).
# It used to be gated on block-rows keeping >= 8 blocks on average, on the reasoning
# that short loops do not amortize the extra masked loads. Measured with the paired
# timer from sparsity 0 to 90% it wins on both GPUs (forward, block 64, 80%: A100 0.291
# vs 0.335 ms, H100 0.160 vs 0.172; decode at 80% about 20%), with one exception inside
# 4%: the A100 forward at block 128 and >= 80%, about 3 kept blocks per row
# (results/probe_sparsity_prefetch_{always,never}_*.csv, probe_decode_prefetch*, 2026-11-05).
PREFETCH_INDEX = __import__("os").environ.get("SPARTAN_V2_PREFETCH", "1") != "0"
# Drop the row and K masks of a load or store where the shapes make them all-true (see
# the forward kernel). The same tile then loads 16 bytes at a time without the compiler
# having to prove it through a mask: the best config of every probed cell is 1-4% faster
# on A100 and H100 (results/probe_unmasked_*.csv, 2026-11-05). "0" keeps every mask.
UNMASKED_LOADS = __import__("os").environ.get("SPARTAN_V2_UNMASKED", "1") != "0"
# Two products that share an index in one launch (the kernel's FUSE constexpr).
FUSE_NONE, FUSE_GATE_UP_ACT, FUSE_GATE_UP_KEEP, FUSE_SUM = 0, 1, 2, 3
# The gate/up pair in training and at any row count, on unless SPARTAN_V2_PAIR=0 (the
# ablation): layers/mlp.py runs gate, up and the activation as one launch (FUSE 2, or
# FUSE 1 without autograd) and the activation's backward as one elementwise kernel.
# Measured 2026-11-12 in a Qwen3-1.7B training step: the MLP's time falls 7-22% and the
# step gains 2-4 points on both GPUs (H100 block 64 at 50%: 298.9 to 290.8 ms; A100:
# 625.2 to 595.7), results/train_timing_*_t39_pair*.csv. With it off, the fused launch
# is taken only for inference at M <= 16 (measured 2026-11-06).
PAIR_GATE_UP = __import__("os").environ.get("SPARTAN_V2_PAIR", "1") != "0"
# SPARTAN_V2_FUSED_DECODE=0 is the ablation of the fused inference launch: the MLP then
# runs gate, up and the activation as three ops under no_grad at every row count.
FUSED_DECODE = __import__("os").environ.get("SPARTAN_V2_FUSED_DECODE", "1") != "0"
# The pair's input gradient as one launch (FUSE 3), SPARTAN_V2_PAIR_SUM=1. Off: it runs
# as two products and an add. The one-launch form cannot use the tall 512-row tile (two
# dense operands share the staged shared memory); alone it is 7-32% slower on the A100
# in every cell and 6% slower on the H100 at block 64 and 50%, 5-11% faster in the other
# three H100 cells, and in the training step it is never ahead by more than 2 ms and
# behind by 2-11 ms at 50% (results/probe_pair_*_t39.csv, train_timing_*_t39_pair1.csv).
PAIR_SUM = __import__("os").environ.get("SPARTAN_V2_PAIR_SUM", "0") == "1"
# Tune per sparsity bucket, on unless SPARTAN_V2_TUNE_BY_DENSITY=0. Keyed on shape alone,
# a process that runs several sparsities reuses the first one's pick. A model pruned
# with a depth profile has a different sparsity in every layer, and a gradual-pruning
# run moves through all of them. Measured 2026-11-12 with 50%, 80%, 90% in one process:
# the weight gradient is 15-21% faster at 80% and 40-42% at 90% on both GPUs with the
# bucket in the key, and nothing moves at the first sparsity
# (results/probe_density{0,1}_*_t39.csv). The cost is one more tune per bucket, which is
# why tests/gpu/conftest.py turns it off for the correctness suite.
TUNE_BY_DENSITY = __import__("os").environ.get("SPARTAN_V2_TUNE_BY_DENSITY", "1") != "0"

def _env_int_or_none(name: str):
    raw = __import__("os").environ.get(name, "")
    return int(raw) if raw else None


# Probe switches on the kernels' reduction loops and tile loads (see the forward kernel):
# tl.range's num_stages and loop_unroll_factor, and L2 eviction hints for the A and S
# loads. None / "" leave the kernel as it was. scripts/kernel_probe.py sweeps them
# through CONFIG_OVERRIDE; the environment variables set them for a whole process.
LOOP_KNOBS: dict = {
    "LOOP_STAGES": _env_int_or_none("SPARTAN_V2_LOOP_STAGES"),
    "LOOP_UNROLL": _env_int_or_none("SPARTAN_V2_LOOP_UNROLL"),
}
EVICT_HINTS: dict = {
    "EVICT_A": __import__("os").environ.get("SPARTAN_V2_EVICT_A", ""),
    "EVICT_S": __import__("os").environ.get("SPARTAN_V2_EVICT_S", ""),
}
# In the decode regime (M <= DECODE_M) the weight is streamed once per token, so its
# loads are marked evict_first unless SPARTAN_V2_EVICT_S names another policy or
# SPARTAN_V2_DECODE_EVICT=0. At the 8B shapes on the H100 that is 1-2% at M = 1 and 3-5%
# at M = 16 in every probed tile; on the A100 it changes nothing; the same hint on A
# does nothing on either (results/probe_evict_*_t39.csv, 2026-11-12).
DECODE_EVICT_FIRST = __import__("os").environ.get("SPARTAN_V2_DECODE_EVICT", "1") != "0"
# Explicit-config override for scripts/kernel_probe.py: when a kernel's entry is a dict of
# constexprs plus num_warps / num_stages, the wrapper launches the un-tuned kernel with
# exactly that config instead of the autotuner's pick. None (the default) = autotune.
CONFIG_OVERRIDE: dict = {"dense_times_bsr": None, "bsr_from_dense": None}
_sm_count_cache: dict = {}


def _sm_count(device) -> int:
    key = torch.device(device).index
    if key not in _sm_count_cache:
        _sm_count_cache[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _sm_count_cache[key]


def _density_bucket(index: BSRIndex) -> int:
    """The autotune key's sparsity bucket: 0 when TUNE_BY_DENSITY is off, else the rounded
    log2 of the mean kept blocks per block-row (16 kept -> 4, 6 -> 3, 3 -> 2)."""
    if not TUNE_BY_DENSITY:
        return 0
    import math

    return round(math.log2(max(index.nnz / max(index.n_rows, 1), 1.0)))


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
    if backend == "torch":
        _torch_dense_times_bsr(A, vals, index, s_i, s_j, out, block)
        return out
    atomic = _use_atomic(A.shape[1], out.shape[-1], A.device)
    return _launch_dense_times_bsr(A, vals, index, s_i, s_j, out, block, atomic=atomic)


def _launch_dense_times_bsr(A, vals, index, s_i, s_j, out, block, *, atomic, fuse=FUSE_NONE,
                            A2=None, vals2=None, out2=None, out3=None):
    """One launch of the forward kernel. `fuse` picks what the second operands mean (the
    kernel's FUSE comment); operands a mode does not read are passed as their first
    twin so every pointer argument is a real tensor."""
    Z, M, _ = A.shape
    t = _triton()
    target = out
    if atomic:
        # split-K partial sums land in fp32 via atomics; cast into the real output after
        target = torch.zeros(out.shape, dtype=torch.float32, device=out.device)
    grid = lambda meta: (
        t.triton.cdiv(M, meta["TILE_M"]) * index.n_rows * (block // meta["TILE_N"]),
        Z * meta["SPLIT_K"],
    )
    override = CONFIG_OVERRIDE["dense_times_bsr"]
    kernel = t.dense_times_bsr.fn if override else t.dense_times_bsr
    consts = dict(
        BS=block, ATOMIC=atomic, FUSE=fuse, PREFETCH_INDEX=PREFETCH_INDEX,
        UNMASKED=UNMASKED_LOADS, M_POW2=min(M & -M, 1024),
        S_T=s_i == block and block > 1, DENSITY=_density_bucket(index),
        **LOOP_KNOBS, **EVICT_HINTS,
    )
    if M <= DECODE_M and DECODE_EVICT_FIRST and not consts["EVICT_S"]:
        consts["EVICT_S"] = "evict_first"
    if override:  # an explicit config bypasses the autotuner, which otherwise sets TRANS_DOT
        consts = {"TRANS_DOT": 0, **consts, **override}
    kernel[grid](
        A, A if A2 is None else A2, vals, vals if vals2 is None else vals2,
        target, target if out2 is None else out2, target if out3 is None else out3,
        index.ptr, index.idx, index.bid,
        M, index.n_rows, index.max_nnz * block,
        A.stride(0), A.stride(1), A.stride(2),
        vals.stride(0), s_i, s_j,
        target.stride(0), target.stride(1), target.stride(2),
        **consts,
    )
    if atomic:
        out.copy_(target)
    return out


def fused_gate_up_supported(x2d: torch.Tensor, block: int) -> bool:
    """Whether `fused_gate_up` takes this input: a 2-D view of at most DECODE_M rows, or of
    any row count once the pair is switched on (PAIR_GATE_UP)."""
    if not FUSED_DECODE:
        return False
    return x2d.dim() == 2 and x2d.shape[0] >= 1 and (x2d.shape[0] <= DECODE_M or PAIR_GATE_UP)


def fused_gate_up(x2d: torch.Tensor, gate_vals: torch.Tensor, up_vals: torch.Tensor,
                  index: BSRIndex, block: int, backend: str = "triton") -> torch.Tensor:
    """h = silu(x @ B_gate) * (x @ B_up) in one launch: (M, n_rows*block) for x2d (M, K).

    `gate_vals` and `up_vals` are the two projections' (1, nnz, block, block) stores over
    one layout; `index` is that layout's by-column index (the forward's). The kernel
    reads both stores at every step of one pass over A and applies the activation in
    the epilogue, so the decode step's gate, up and silu*mul are one launch instead of
    three. Inference only: nothing is saved for a backward pass. Direct stores (no
    split-K), whatever `_use_atomic` would say, since the epilogue is not additive.
    """
    M = x2d.shape[0]
    if not fused_gate_up_supported(x2d, block):
        raise NotImplementedError(f"fused gate/up takes M <= {DECODE_M} rows, got {tuple(x2d.shape)}")
    A3 = x2d.reshape(1, M, -1)
    out = torch.empty((1, M, index.n_rows * block), dtype=x2d.dtype, device=x2d.device)
    if backend == "torch":
        gate = torch.empty_like(out)
        _torch_dense_times_bsr(A3, gate_vals, index, 1, block, gate, block)
        _torch_dense_times_bsr(A3, up_vals, index, 1, block, out, block)
        out.mul_(torch.nn.functional.silu(gate.float()).to(out.dtype))
        return out[0]
    _launch_dense_times_bsr(A3, gate_vals, index, 1, block, out, block, atomic=False,
                            fuse=FUSE_GATE_UP_ACT, vals2=up_vals)
    return out[0]


# ---------------------------------------------------------------------------------
# The gate/up pair for training: three launches for what autograd runs as eleven
# ---------------------------------------------------------------------------------
# A SwiGLU MLP computes h = silu(x @ B_gate) * (x @ B_up) and the two projections keep
# the same blocks. As separate layers a training step runs, for this half of the MLP:
# two forward products, silu, a multiply; then three elementwise kernels backward, two
# input-gradient products, the add that joins them, and two weight-gradient products.
# The pair runs: one forward launch (FUSE 2: one pass over x feeds both accumulators and
# the activation is the epilogue), one elementwise backward kernel, one input-gradient
# launch (FUSE 3: both products into one accumulator and one output), and the two
# weight-gradient products as before. What that removes is dense-operand traffic, the
# part of a sparse product that sparsity does not shrink (kernel-notes 2026-11-05, "the
# fixed term" and "the SiLU-and-multiply does not shrink at all").


def gate_up_keep(x2d: torch.Tensor, gate_vals: torch.Tensor, up_vals: torch.Tensor,
                 index: BSRIndex, block: int, backend: str = "triton"):
    """(h, g, u) with g = x @ B_gate, u = x @ B_up, h = silu(g) * u, from one launch.

    The training form of `fused_gate_up`: the pre-activations are stored too, because the
    backward pass needs them. `index` is the layout's by-column index. Each result is
    (M, n_rows*block) in x2d's dtype; h is computed from the fp32 accumulators, so it is
    at least as accurate as the three separate ops.
    """
    M = x2d.shape[0]
    A3 = x2d.reshape(1, M, -1)
    shape = (1, M, index.n_rows * block)
    if backend == "torch":
        g32 = torch.empty(shape, dtype=torch.float32, device=x2d.device)
        u32 = torch.empty_like(g32)
        _torch_dense_times_bsr(A3, gate_vals, index, 1, block, g32, block)
        _torch_dense_times_bsr(A3, up_vals, index, 1, block, u32, block)
        h = (torch.nn.functional.silu(g32) * u32).to(x2d.dtype)
        return h[0], g32.to(x2d.dtype)[0], u32.to(x2d.dtype)[0]
    h, g, u = (torch.empty(shape, dtype=x2d.dtype, device=x2d.device) for _ in range(3))
    _launch_dense_times_bsr(A3, gate_vals, index, 1, block, h, block, atomic=False,
                            fuse=FUSE_GATE_UP_KEEP, vals2=up_vals, out2=g, out3=u)
    return h[0], g[0], u[0]


def dense_times_bsr_sum(A, A2, vals, vals2, index: BSRIndex, s_i, s_j, out, block,
                        backend="triton"):
    """out = A @ S + A2 @ S2 for two stores over one index, in one launch (FUSE 3).

    Same conventions as `dense_times_bsr`; A and A2 must have the same shape and strides.
    Used for the input gradient of the gate/up pair, dx = dg @ B_gate^T + du @ B_up^T:
    one output write instead of two, and no add afterwards.
    """
    if A.shape != A2.shape or A.stride() != A2.stride():
        raise ValueError("the two dense operands must share shape and strides")
    if backend == "torch":
        first = torch.empty(out.shape, dtype=torch.float32, device=out.device)
        second = torch.empty_like(first)
        _torch_dense_times_bsr(A, vals, index, s_i, s_j, first, block)
        _torch_dense_times_bsr(A2, vals2, index, s_i, s_j, second, block)
        out.copy_(first + second)
        return out
    return _launch_dense_times_bsr(A, vals, index, s_i, s_j, out, block, atomic=False,
                                   fuse=FUSE_SUM, A2=A2, vals2=vals2)


def swiglu_backward(dh: torch.Tensor, g: torch.Tensor, u: torch.Tensor, backend="triton"):
    """(dg, du) for h = silu(g) * u: dg = dh * u * silu'(g), du = dh * silu(g), one kernel."""
    if backend == "torch":
        g32, u32, dh32 = g.float(), u.float(), dh.float()
        sig = torch.sigmoid(g32)
        silu = g32 * sig
        return (dh32 * u32 * (sig + silu * (1.0 - sig))).to(g.dtype), (dh32 * silu).to(u.dtype)
    t = _triton()
    dh, g, u = dh.contiguous(), g.contiguous(), u.contiguous()
    dg, du = torch.empty_like(g), torch.empty_like(u)
    n = g.numel()
    t.swiglu_backward[lambda meta: (t.triton.cdiv(n, meta["BLOCK"]),)](dh, g, u, dg, du, n)
    return dg, du


class _SwiGLUGateUp(torch.autograd.Function):
    """h = silu(x @ B_gate) * (x @ B_up) with the pair's three backward launches."""

    @staticmethod
    def forward(ctx, x2d, gate_vals, up_vals, mm: "matmul"):
        h, g, u = gate_up_keep(x2d, gate_vals, up_vals, mm.by_col, mm.block, mm.backend)
        ctx.save_for_backward(x2d, gate_vals, up_vals)
        ctx.g, ctx.u, ctx.mm = g, u, mm  # intermediates: first-order gradients only
        return h

    @staticmethod
    def backward(ctx, dh):
        x2d, gate_vals, up_vals = ctx.saved_tensors
        mm, bs = ctx.mm, ctx.mm.block
        dg, du = swiglu_backward(dh, ctx.g, ctx.u, mm.backend)
        dx = d_gate = d_up = None
        if ctx.needs_input_grad[0]:
            # dx[m, k] = sum_n dg[m, n] B_gate[k, n] + du[m, n] B_up[k, n]: S rows are k
            # (index by row), block element (k_in, n_in) as stored -> strides (bs, 1).
            dx = torch.empty_like(x2d)
            if PAIR_SUM:
                dense_times_bsr_sum(dg[None], du[None], gate_vals, up_vals, mm.by_row, bs, 1,
                                    dx[None], bs, mm.backend)
            else:
                dense_times_bsr(dg[None], gate_vals, mm.by_row, bs, 1, dx[None], bs, mm.backend)
                second = torch.empty_like(dx)
                dense_times_bsr(du[None], up_vals, mm.by_row, bs, 1, second[None], bs, mm.backend)
                dx += second
        x3 = x2d[None]
        if ctx.needs_input_grad[1]:
            d_gate = torch.empty_like(gate_vals)
            bsr_from_dense(x3, dg[None], mm.by_row, bs, 1, d_gate, bs, mm.backend)
        if ctx.needs_input_grad[2]:
            d_up = torch.empty_like(up_vals)
            bsr_from_dense(x3, du[None], mm.by_row, bs, 1, d_up, bs, mm.backend)
        return dx, d_gate, d_up, None


def swiglu_gate_up(x2d: torch.Tensor, gate_vals: torch.Tensor, up_vals: torch.Tensor,
                   mm: "matmul") -> torch.Tensor:
    """The differentiable gate/up pair: h (M, N) for x2d (M, K). `mm` is the "dds" matmul
    object of either projection (they share the layout, so they share its two indices)."""
    if mm.mode != "dds":
        raise ValueError("the pair needs the forward ('dds') matmul object of a projection")
    return _SwiGLUGateUp.apply(x2d, gate_vals, up_vals, mm)


def bsr_from_dense(A, B, index: BSRIndex, s_i, s_j, vals_out, block, backend="triton"):
    """vals_out[z, blk(i_blk, j_blk)][i, j] = sum_m A[z, m, i_blk*block + i] * B[z, m, j_blk*block + j].

    A: (Z, M, RI*block), B: (Z, M, J). Every kept block is written exactly once.
    """
    Z, M, _ = A.shape
    if backend == "torch":
        _torch_bsr_from_dense(A, B, index, s_i, s_j, vals_out, block)
        return vals_out
    t = _triton()
    grid = lambda meta: (
        index.n_rows * (block // meta["TILE_I"]),
        t.triton.cdiv(max(index.max_nnz, 1) * block, meta["TILE_J"]),
        Z,
    )
    override = CONFIG_OVERRIDE["bsr_from_dense"]
    kernel = t.bsr_from_dense.fn if override else t.bsr_from_dense
    consts = dict(BS=block, UNMASKED=UNMASKED_LOADS, M_POW2=min(M & -M, 1024),
                  DENSITY=_density_bucket(index), **LOOP_KNOBS)
    consts.update(override or {})
    kernel[grid](
        A, B, vals_out, index.ptr, index.idx, index.bid,
        M, index.n_rows,
        A.stride(0), A.stride(1), A.stride(2),
        B.stride(0), B.stride(1), B.stride(2),
        vals_out.stride(0), s_i, s_j,
        **consts,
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
