// spartan's block-sparse products in CUDA, on the same compacted block storage and
// CSR block index as kernels/blocksparse_v2.py (BSRIndex): a (nnz, BS, BS) value
// tensor, and per block-row r the slots ptr[r]..ptr[r+1] of (idx = the other block
// coordinate, bid = position of the block in storage).
//
//   out[m, r*BS + i] = sum over kept slots s of row r, and jj in [0, BS):
//                      A[m, idx[s]*BS + jj] * S_blk(bid[s])[i, jj]
//
// where a block is read as stored (S_TRANS: the reduction index jj is the block's
// row, element (i, jj) at jj*BS + i; v2's strides (1, BS), the forward) or transposed
// (element (i, jj) at i*BS + jj; v2's strides (BS, 1), the input gradient).
//
// Decode kernel (M <= DECODE_ROWS). One CTA of 4 warps per (block-row, split of its compacted
// K range). Each pipeline stage holds TILE_K reduction rows of the block store (a
// contiguous chunk of the block when S_TRANS) and the matching gathered 16 x TILE_K
// slab of A, copied with cp.async into XOR-swizzled shared memory; the compute is
// ldmatrix + mma.sync m16n8k16 (bf16 or fp16 in, fp32 accumulate), each warp owning
// BS/4 output columns. With split_k > 1 every CTA writes its fp32 partial tile to a
// scratch buffer, and the last CTA to arrive on a block-row (atomic counter, the
// threadfence-reduction pattern) sums the partials and writes the output: one launch,
// no memset and no cast kernel. The block index of a stage is read one iteration
// before the stage is issued. docs/kernel-notes.md, 2026-11-06 design entry.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace {

// ------------------------------------------------------------------------------------
// PTX wrappers
// ------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(uint32_t smem_addr, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// mma.sync m16n8k16, row.col, fp32 accumulate. A fragment: 4 regs, B: 2 regs, C/D: 4 fp32.
template <typename T>
struct Mma;

template <>
struct Mma<__nv_bfloat16> {
  __device__ __forceinline__ static void run(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
  __device__ __forceinline__ static uint32_t pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
  }
};

template <>
struct Mma<__half> {
  __device__ __forceinline__ static void run(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
  __device__ __forceinline__ static uint32_t pack(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
  }
};

// ------------------------------------------------------------------------------------
// Shared-memory tiles: rows of ROW_BYTES, 16-byte chunks XOR-swizzled so that the eight
// rows an ldmatrix phase reads at one logical chunk land in eight different bank groups.
// ------------------------------------------------------------------------------------

template <int ROW_BYTES>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
  if constexpr (ROW_BYTES >= 128) {
    return chunk ^ (row & 7);
  } else if constexpr (ROW_BYTES == 64) {
    return chunk ^ ((row >> 1) & 3);
  } else if constexpr (ROW_BYTES == 32) {
    return chunk ^ ((row >> 2) & 1);
  } else {
    return chunk;
  }
}

// Byte offset of element (row, col) in a tile of 16-bit elements; col is a multiple of 8.
template <int ROW_BYTES>
__device__ __forceinline__ int tile_offset(int row, int col) {
  return row * ROW_BYTES + swizzle_chunk<ROW_BYTES>(row, col >> 3) * 16;
}

// ------------------------------------------------------------------------------------
// Decode kernel
// ------------------------------------------------------------------------------------

constexpr int DECODE_THREADS = 128;
constexpr int DECODE_ROWS = 16;  // the M rows padded to one mma tile

template <int BS, int TILE_K, int STAGES, int NB>
struct DecodeSmem {
  static constexpr int A_ROW_BYTES = TILE_K * 2;
  static constexpr int A_TILE_BYTES = DECODE_ROWS * A_ROW_BYTES;
  static constexpr int B_TILE_BYTES = TILE_K * BS * 2;
  static constexpr int BYTES = STAGES * (A_TILE_BYTES + NB * B_TILE_BYTES);
};

__device__ __forceinline__ float silu_f(float x) { return x / (1.f + __expf(-x)); }

// NB = 1: out = A x S. NB = 2 (the fused gate/up product of an MLP whose gate and up
// projections share one layout): the same A tile and block index drive two block
// stores S and S2, and with SILU_MUL the epilogue writes silu(A x S) * (A x S2), so a
// decode step's gate, up and activation are one launch over one weight stream.
template <typename T, int BS, int TILE_K, int STAGES, bool S_TRANS, int NB, bool SILU_MUL>
__global__ void __launch_bounds__(DECODE_THREADS) bsr_decode_kernel(
    const T* __restrict__ A, int64_t lda,
    const T* __restrict__ S, const T* __restrict__ S2,
    const int* __restrict__ ptr, const int* __restrict__ idx, const int* __restrict__ bid,
    T* __restrict__ out, int64_t ldo,
    float* __restrict__ scratch, unsigned* __restrict__ counters,
    int M, int split_k) {
  static_assert(NB == 1 || NB == 2, "one or two block stores");
  static_assert(!SILU_MUL || NB == 2, "silu(g) * u needs two block stores");
  using Sm = DecodeSmem<BS, TILE_K, STAGES, NB>;
  constexpr int A_ROW_BYTES = Sm::A_ROW_BYTES;
  constexpr int A_TILE_BYTES = Sm::A_TILE_BYTES;
  constexpr int B_TILE_BYTES = Sm::B_TILE_BYTES;
  constexpr int B_ROW_BYTES = S_TRANS ? BS * 2 : TILE_K * 2;  // S_TRANS: rows are jj; else rows are i
  constexpr int B_CHUNKS_PER_ROW = B_ROW_BYTES / 16;
  constexpr int B_CHUNKS = B_TILE_BYTES / 16;
  constexpr int A_CHUNKS_PER_ROW = A_ROW_BYTES / 16;
  constexpr int WARP_COLS = BS / 4;      // output columns per warp
  constexpr int NT = WARP_COLS / 8;      // n8 tiles per warp: 2 at BS 64, 4 at BS 128
  static_assert(NT % 2 == 0, "two n8 tiles per ldmatrix.x4");
  static_assert(TILE_K % 16 == 0 && BS % TILE_K == 0, "TILE_K must divide BS in multiples of 16");

  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* sA = smem;
  unsigned char* sB = smem + STAGES * A_TILE_BYTES;
  __shared__ int s_last;

  const int r = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const int start = ptr[r];
  const int end = ptr[r + 1];
  constexpr int STEPS_PER_BLOCK = BS / TILE_K;
  const int total_steps = (end - start) * STEPS_PER_BLOCK;
  const int per_split = (total_steps + split_k - 1) / split_k;
  const int step0 = split * per_split;
  const int n_steps = max(0, min(total_steps, step0 + per_split) - step0);

  // The A tiles are zeroed once; the copies below write rows < M only, so rows >= M stay
  // zero in every stage and their output rows are never stored.
  for (int i = tid * 16; i < STAGES * A_TILE_BYTES; i += DECODE_THREADS * 16) {
    *reinterpret_cast<int4*>(sA + i) = make_int4(0, 0, 0, 0);
  }
  __syncthreads();

  auto slot_of = [&](int step) { return start + step / STEPS_PER_BLOCK; };

  auto issue = [&](int step, int buf, int j, int b) {
    const int kk0 = (step % STEPS_PER_BLOCK) * TILE_K;  // reduction offset inside the block
    // A: rows m < M, columns j*BS + kk0 .. + TILE_K
    const T* a_src = A + static_cast<int64_t>(j) * BS + kk0;
    unsigned char* a_dst = sA + buf * A_TILE_BYTES;
    for (int c = tid; c < M * A_CHUNKS_PER_ROW; c += DECODE_THREADS) {
      const int m = c / A_CHUNKS_PER_ROW;
      const int cc = c - m * A_CHUNKS_PER_ROW;
      cp_async_16(smem_u32(a_dst + tile_offset<A_ROW_BYTES>(m, cc * 8)),
                  a_src + static_cast<int64_t>(m) * lda + cc * 8);
    }
    // S: the block's TILE_K reduction rows (as stored) or TILE_K reduction columns (transposed)
#pragma unroll
    for (int q = 0; q < NB; ++q) {
      const T* blk = (q == 0 ? S : S2) + static_cast<int64_t>(b) * BS * BS;
      unsigned char* b_dst = sB + (buf * NB + q) * B_TILE_BYTES;
      for (int c = tid; c < B_CHUNKS; c += DECODE_THREADS) {
        const int row = c / B_CHUNKS_PER_ROW;
        const int cc = c - row * B_CHUNKS_PER_ROW;
        const T* src;
        if constexpr (S_TRANS) {
          src = blk + static_cast<int64_t>(kk0 + row) * BS + cc * 8;  // row = jj, chunk along i
        } else {
          src = blk + static_cast<int64_t>(row) * BS + kk0 + cc * 8;  // row = i, chunk along jj
        }
        cp_async_16(smem_u32(b_dst + tile_offset<B_ROW_BYTES>(row, cc * 8)), src);
      }
    }
  };

  // Prologue: STAGES-1 stages in flight, the index of the next one in registers.
  int pf_j = 0, pf_b = 0;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < n_steps) {
      const int slot = slot_of(step0 + s);
      issue(step0 + s, s, idx[slot], bid[slot]);
    }
    cp_async_commit();
  }
  if (STAGES - 1 < n_steps) {
    const int slot = slot_of(step0 + STAGES - 1);
    pf_j = idx[slot];
    pf_b = bid[slot];
  }

  float acc[NB][NT][4];
#pragma unroll
  for (int q = 0; q < NB; ++q) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[q][nt][e] = 0.f;
    }
  }

  for (int t = 0; t < n_steps; ++t) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int s = t + STAGES - 1;
      if (s < n_steps) issue(step0 + s, s % STAGES, pf_j, pf_b);
      cp_async_commit();
      if (s + 1 < n_steps) {
        const int slot = slot_of(step0 + s + 1);
        pf_j = idx[slot];
        pf_b = bid[slot];
      }
    }
    const unsigned char* a_tile = sA + (t % STAGES) * A_TILE_BYTES;
#pragma unroll
    for (int k0 = 0; k0 < TILE_K; k0 += 16) {
      uint32_t a[4];
      {
        const int row = lane & 15;
        const int kc = (lane >> 4) * 8;
        ldmatrix_x4(a, smem_u32(a_tile + tile_offset<A_ROW_BYTES>(row, k0 + kc)));
      }
#pragma unroll
      for (int q = 0; q < NB; ++q) {
        const unsigned char* b_tile = sB + ((t % STAGES) * NB + q) * B_TILE_BYTES;
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
          uint32_t b[4];
          const int n0 = warp * WARP_COLS + nt * 8;
          const int mat = lane >> 3;
          const int rr = lane & 7;
          if constexpr (S_TRANS) {
            // tile [jj][i]: matrices (k 0-7, n 0-7), (k 8-15, n 0-7), (k 0-7, n 8-15), (k 8-15, n 8-15)
            const int krow = k0 + rr + (mat & 1) * 8;
            const int ncol = n0 + (mat >> 1) * 8;
            ldmatrix_x4_trans(b, smem_u32(b_tile + tile_offset<B_ROW_BYTES>(krow, ncol)));
          } else {
            // tile [i][jj]: matrices (n 0-7, k 0-7), (n 0-7, k 8-15), (n 8-15, k 0-7), (n 8-15, k 8-15)
            const int nrow = n0 + rr + (mat >> 1) * 8;
            const int kcol = k0 + (mat & 1) * 8;
            ldmatrix_x4(b, smem_u32(b_tile + tile_offset<B_ROW_BYTES>(nrow, kcol)));
          }
          Mma<T>::run(acc[q][nt], a, b[0], b[1]);
          Mma<T>::run(acc[q][nt + 1], a, b[2], b[3]);
        }
      }
    }
  }

  // Output value from the (one or two) accumulated sums.
  auto finish = [](float g, float u) { return SILU_MUL ? silu_f(g) * u : g; };

  // Epilogue. C fragment: (row g, cols c2, c2+1) in acc[.][0..1], (row g+8, same cols) in acc[.][2..3].
  const int g = lane >> 2;
  const int c2 = (lane & 3) * 2;
  if (split_k == 1) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = warp * WARP_COLS + nt * 8 + c2;
      T* o = out + static_cast<int64_t>(r) * BS + n;
      const float* g0 = acc[0][nt];
      const float* u0 = acc[NB - 1][nt];
      if (g < M) {
        *reinterpret_cast<uint32_t*>(o + static_cast<int64_t>(g) * ldo) =
            Mma<T>::pack(finish(g0[0], u0[0]), finish(g0[1], u0[1]));
      }
      if (g + 8 < M) {
        *reinterpret_cast<uint32_t*>(o + static_cast<int64_t>(g + 8) * ldo) =
            Mma<T>::pack(finish(g0[2], u0[2]), finish(g0[3], u0[3]));
      }
    }
    return;
  }

  // Partial tiles of this split: scratch[(r*split_k + split)][q][m][BS], rows m < M.
#pragma unroll
  for (int q = 0; q < NB; ++q) {
    float* part = scratch + ((static_cast<int64_t>(r) * split_k + split) * NB + q) * M * BS;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = warp * WARP_COLS + nt * 8 + c2;
      if (g < M) *reinterpret_cast<float2*>(part + g * BS + n) = make_float2(acc[q][nt][0], acc[q][nt][1]);
      if (g + 8 < M) {
        *reinterpret_cast<float2*>(part + (g + 8) * BS + n) = make_float2(acc[q][nt][2], acc[q][nt][3]);
      }
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = atomicAdd(&counters[r], 1u);
    s_last = (prev == static_cast<unsigned>(split_k - 1)) ? 1 : 0;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  // The last CTA of this block-row sums all partials (read past L1) and writes the output.
  const float* base = scratch + static_cast<int64_t>(r) * split_k * NB * M * BS;
  for (int e = tid * 4; e < M * BS; e += DECODE_THREADS * 4) {
    const int m = e / BS;
    const int n = e - m * BS;
    float4 sum[NB];
#pragma unroll
    for (int q = 0; q < NB; ++q) sum[q] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < split_k; ++s) {
#pragma unroll
      for (int q = 0; q < NB; ++q) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(
            base + ((static_cast<int64_t>(s) * NB + q) * M + m) * BS + n));
        sum[q].x += v.x;
        sum[q].y += v.y;
        sum[q].z += v.z;
        sum[q].w += v.w;
      }
    }
    const float4 gs = sum[0];
    const float4 us = sum[NB - 1];
    T* o = out + static_cast<int64_t>(m) * ldo + static_cast<int64_t>(r) * BS + n;
    uint2 packed;
    packed.x = Mma<T>::pack(finish(gs.x, us.x), finish(gs.y, us.y));
    packed.y = Mma<T>::pack(finish(gs.z, us.z), finish(gs.w, us.w));
    *reinterpret_cast<uint2*>(o) = packed;
  }
  if (tid == 0) counters[r] = 0u;  // ready for the next launch, no memset needed
}


// ------------------------------------------------------------------------------------
// Training kernel (M > 16). One CTA per (block-row r of the index, tile of TILE_M rows
// of A): the CTA walks every kept block of r, each pipeline stage holding TILE_K
// reduction rows of the block store and the gathered TILE_M x TILE_K slab of A, and
// accumulates the TILE_M x BS output tile in registers (WARPS_M x WARPS_N warps, each
// owning TILE_M/WARPS_M rows and BS/WARPS_N columns). Rows past M are zero-filled on
// the way in (cp.async with a zero source size) and never stored. No split-K: at
// M >= 2048 the grid is already thousands of CTAs. Same tile layout, swizzle and
// fragment addressing as the decode kernel above.
// ------------------------------------------------------------------------------------

__device__ __forceinline__ void cp_async_16_zfill(uint32_t smem_addr, const void* gmem, bool valid) {
  const int src_size = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem), "r"(src_size));
}

template <int BS, int TILE_M, int TILE_K, int STAGES>
struct TrainSmem {
  static constexpr int A_ROW_BYTES = TILE_K * 2;
  static constexpr int A_TILE_BYTES = TILE_M * A_ROW_BYTES;
  static constexpr int B_TILE_BYTES = TILE_K * BS * 2;
  static constexpr int BYTES = STAGES * (A_TILE_BYTES + B_TILE_BYTES);
};

template <typename T, int BS, int TILE_M, int TILE_K, int STAGES, int WARPS_M, int WARPS_N, bool S_TRANS>
__global__ void __launch_bounds__(32 * WARPS_M * WARPS_N) bsr_train_kernel(
    const T* __restrict__ A, int64_t lda,
    const T* __restrict__ S,
    const int* __restrict__ ptr, const int* __restrict__ idx, const int* __restrict__ bid,
    T* __restrict__ out, int64_t ldo, int M, int debug) {
  // debug (only compiled with -DSPARTAN_TRAIN_DEBUG, for diagnosis builds): 1 skips the
  // ldmatrix/mma work, 2 skips every global load, 3 reads A rows 0..TILE_M-1 for every
  // m-tile, 4 reads block 0 of S for every step. Production builds ignore it.
#ifndef SPARTAN_TRAIN_DEBUG
  (void)debug;
#endif
  constexpr int THREADS = 32 * WARPS_M * WARPS_N;
  using Sm = TrainSmem<BS, TILE_M, TILE_K, STAGES>;
  constexpr int A_ROW_BYTES = Sm::A_ROW_BYTES;
  constexpr int A_TILE_BYTES = Sm::A_TILE_BYTES;
  constexpr int B_TILE_BYTES = Sm::B_TILE_BYTES;
  constexpr int B_ROW_BYTES = S_TRANS ? BS * 2 : TILE_K * 2;
  constexpr int B_CHUNKS_PER_ROW = B_ROW_BYTES / 16;
  constexpr int B_CHUNKS = B_TILE_BYTES / 16;
  constexpr int A_CHUNKS_PER_ROW = A_ROW_BYTES / 16;
  constexpr int A_CHUNKS = TILE_M * A_CHUNKS_PER_ROW;
  constexpr int WM = TILE_M / WARPS_M;
  constexpr int WN = BS / WARPS_N;
  constexpr int MT = WM / 16;
  constexpr int NT = WN / 8;
  static_assert(WM % 16 == 0 && NT % 2 == 0, "warp tile: multiples of 16 rows and 16 columns");
  static_assert(TILE_K % 16 == 0 && BS % TILE_K == 0, "TILE_K must divide BS in multiples of 16");
  static_assert(A_CHUNKS % THREADS == 0 && B_CHUNKS % THREADS == 0, "whole chunks per thread");

  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* sA = smem;
  unsigned char* sB = smem + STAGES * A_TILE_BYTES;

  const int r = blockIdx.x;
  const int m0 = blockIdx.y * TILE_M;
#ifdef SPARTAN_TRAIN_DEBUG
  const int m0_load = debug == 3 ? 0 : m0;
#else
  const int m0_load = m0;
#endif
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp / WARPS_N;
  const int wn = warp - wm * WARPS_N;

  const int start = ptr[r];
  const int end = ptr[r + 1];
  constexpr int STEPS_PER_BLOCK = BS / TILE_K;
  const int n_steps = (end - start) * STEPS_PER_BLOCK;

  auto slot_of = [&](int step) { return start + step / STEPS_PER_BLOCK; };
  // Staging the block-row's index in shared memory was tried (2026-11-06, H100) and
  // changed nothing: the per-iteration index load is not what binds this kernel.
  auto index_at = [&](int slot, int& j, int& b) {
    j = idx[slot];
    b = bid[slot];
  };

  auto issue = [&](int step, int buf, int j, int b) {
#ifdef SPARTAN_TRAIN_DEBUG
    if (debug == 2) return;
    if (debug == 4) b = 0;
#endif
    const int kk0 = (step % STEPS_PER_BLOCK) * TILE_K;
    const T* a_src = A + static_cast<int64_t>(j) * BS + kk0;
    unsigned char* a_dst = sA + buf * A_TILE_BYTES;
#pragma unroll
    for (int i = 0; i < A_CHUNKS / THREADS; ++i) {
      const int c = tid + i * THREADS;
      const int row = c / A_CHUNKS_PER_ROW;
      const int cc = c - row * A_CHUNKS_PER_ROW;
      const int m = m0_load + row;
      const bool valid = m < M;
      const int64_t mrow = valid ? m : M - 1;  // a valid address even when nothing is read
      cp_async_16_zfill(smem_u32(a_dst + tile_offset<A_ROW_BYTES>(row, cc * 8)),
                        a_src + mrow * lda + cc * 8, valid);
    }
    const T* blk = S + static_cast<int64_t>(b) * BS * BS;
    unsigned char* b_dst = sB + buf * B_TILE_BYTES;
#pragma unroll
    for (int i = 0; i < B_CHUNKS / THREADS; ++i) {
      const int c = tid + i * THREADS;
      const int row = c / B_CHUNKS_PER_ROW;
      const int cc = c - row * B_CHUNKS_PER_ROW;
      const T* src;
      if constexpr (S_TRANS) {
        src = blk + static_cast<int64_t>(kk0 + row) * BS + cc * 8;
      } else {
        src = blk + static_cast<int64_t>(row) * BS + kk0 + cc * 8;
      }
      cp_async_16(smem_u32(b_dst + tile_offset<B_ROW_BYTES>(row, cc * 8)), src);
    }
  };

  int pf_j = 0, pf_b = 0;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < n_steps) {
      int j, b;
      index_at(slot_of(s), j, b);
      issue(s, s, j, b);
    }
    cp_async_commit();
  }
  if (STAGES - 1 < n_steps) index_at(slot_of(STAGES - 1), pf_j, pf_b);

  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;
    }
  }

  for (int t = 0; t < n_steps; ++t) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int s = t + STAGES - 1;
      if (s < n_steps) issue(s, s % STAGES, pf_j, pf_b);
      cp_async_commit();
      if (s + 1 < n_steps) index_at(slot_of(s + 1), pf_j, pf_b);
    }
#ifdef SPARTAN_TRAIN_DEBUG
    if (debug == 1) continue;
#endif
    const unsigned char* a_tile = sA + (t % STAGES) * A_TILE_BYTES;
    const unsigned char* b_tile = sB + (t % STAGES) * B_TILE_BYTES;
#pragma unroll
    for (int k0 = 0; k0 < TILE_K; k0 += 16) {
      uint32_t a[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int row = wm * WM + mt * 16 + (lane & 15);
        const int kc = (lane >> 4) * 8;
        ldmatrix_x4(a[mt], smem_u32(a_tile + tile_offset<A_ROW_BYTES>(row, k0 + kc)));
      }
#pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        uint32_t b[4];
        const int n0 = wn * WN + nt * 8;
        const int mat = lane >> 3;
        const int rr = lane & 7;
        if constexpr (S_TRANS) {
          const int krow = k0 + rr + (mat & 1) * 8;
          const int ncol = n0 + (mat >> 1) * 8;
          ldmatrix_x4_trans(b, smem_u32(b_tile + tile_offset<B_ROW_BYTES>(krow, ncol)));
        } else {
          const int nrow = n0 + rr + (mat >> 1) * 8;
          const int kcol = k0 + (mat & 1) * 8;
          ldmatrix_x4(b, smem_u32(b_tile + tile_offset<B_ROW_BYTES>(nrow, kcol)));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          Mma<T>::run(acc[mt][nt], a[mt], b[0], b[1]);
          Mma<T>::run(acc[mt][nt + 1], a[mt], b[2], b[3]);
        }
      }
    }
  }

  const int g = lane >> 2;
  const int c2 = (lane & 3) * 2;
  T* o_r = out + static_cast<int64_t>(r) * BS;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int m = m0 + wm * WM + mt * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = wn * WN + nt * 8 + c2;
      if (m < M) {
        *reinterpret_cast<uint32_t*>(o_r + static_cast<int64_t>(m) * ldo + n) =
            Mma<T>::pack(acc[mt][nt][0], acc[mt][nt][1]);
      }
      if (m + 8 < M) {
        *reinterpret_cast<uint32_t*>(o_r + static_cast<int64_t>(m + 8) * ldo + n) =
            Mma<T>::pack(acc[mt][nt][2], acc[mt][nt][3]);
      }
    }
  }
}

// ------------------------------------------------------------------------------------
// Host side
// ------------------------------------------------------------------------------------

struct DecodeArgs {
  const void* A;
  int64_t lda;
  const void* S;
  const void* S2;
  const int* ptr;
  const int* idx;
  const int* bid;
  void* out;
  int64_t ldo;
  float* scratch;
  unsigned* counters;
  int M;
  int RI;
  int split_k;
  cudaStream_t stream;
};

int max_dynamic_smem() {
  static int cached = -1;
  if (cached < 0) {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&cached, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  }
  return cached;
}

template <typename T, int BS, int TILE_K, int STAGES, bool S_TRANS, int NB, bool SILU_MUL>
void launch_decode(const DecodeArgs& a) {
  constexpr int smem = DecodeSmem<BS, TILE_K, STAGES, NB>::BYTES;
  TORCH_CHECK(smem <= max_dynamic_smem(), "decode config TILE_K=", TILE_K, " STAGES=", STAGES, " with ", NB,
              " block store(s) needs ", smem / 1024, " KB of shared memory; this device allows ",
              max_dynamic_smem() / 1024);
  auto kernel = bsr_decode_kernel<T, BS, TILE_K, STAGES, S_TRANS, NB, SILU_MUL>;
  static bool attr_set = false;  // one per instantiation
  if (!attr_set) {
    if (smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    attr_set = true;
  }
  dim3 grid(a.RI, a.split_k);
  kernel<<<grid, DECODE_THREADS, smem, a.stream>>>(
      static_cast<const T*>(a.A), a.lda, static_cast<const T*>(a.S), static_cast<const T*>(a.S2), a.ptr, a.idx,
      a.bid, static_cast<T*>(a.out), a.ldo, a.scratch, a.counters, a.M, a.split_k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, int BS, bool S_TRANS, int NB, bool SILU_MUL>
void dispatch_decode_tile(const DecodeArgs& a, int tile_k, int stages) {
  // -DSPARTAN_FAST_BUILD (diagnosis builds only) keeps the default configs so a one-off
  // build takes a minute instead of five.
  if (tile_k == 64 && stages == 3) return launch_decode<T, BS, 64, 3, S_TRANS, NB, SILU_MUL>(a);
#ifndef SPARTAN_FAST_BUILD
  if (tile_k == 32 && stages == 3) return launch_decode<T, BS, 32, 3, S_TRANS, NB, SILU_MUL>(a);
  if (tile_k == 32 && stages == 4) return launch_decode<T, BS, 32, 4, S_TRANS, NB, SILU_MUL>(a);
  if (tile_k == 64 && stages == 4) return launch_decode<T, BS, 64, 4, S_TRANS, NB, SILU_MUL>(a);
  if constexpr (BS >= 128) {
    if (tile_k == 128 && stages == 3) return launch_decode<T, BS, 128, 3, S_TRANS, NB, SILU_MUL>(a);
    if (tile_k == 128 && stages == 4) return launch_decode<T, BS, 128, 4, S_TRANS, NB, SILU_MUL>(a);
  }
#endif
  TORCH_CHECK(false, "unsupported decode config: TILE_K=", tile_k, " STAGES=", stages, " for block ", BS);
}

template <typename T>
void dispatch_decode(const DecodeArgs& a, int block, bool s_trans, int tile_k, int stages) {
  if (block == 64) {
    return s_trans ? dispatch_decode_tile<T, 64, true, 1, false>(a, tile_k, stages)
                   : dispatch_decode_tile<T, 64, false, 1, false>(a, tile_k, stages);
  }
  if (block == 128) {
    return s_trans ? dispatch_decode_tile<T, 128, true, 1, false>(a, tile_k, stages)
                   : dispatch_decode_tile<T, 128, false, 1, false>(a, tile_k, stages);
  }
  TORCH_CHECK(false, "unsupported block size ", block, " (64 or 128)");
}

// The fused gate/up product reads both stores as stored (the forward's (1, block) strides).
template <typename T>
void dispatch_decode_fused(const DecodeArgs& a, int block, int tile_k, int stages) {
  if (block == 64) return dispatch_decode_tile<T, 64, true, 2, true>(a, tile_k, stages);
  if (block == 128) return dispatch_decode_tile<T, 128, true, 2, true>(a, tile_k, stages);
  TORCH_CHECK(false, "unsupported block size ", block, " (64 or 128)");
}

int64_t decode_scratch_floats(int64_t RI, int64_t split_k, int64_t M, int64_t block, int64_t n_stores) {
  return split_k > 1 ? RI * split_k * n_stores * M * block : 0;
}

// out[m, r*block + i] = sum A[m, idx*block + jj] * S(bid)[i, jj]; A (M, J) and out (M, RI*block)
// 2-D with unit column stride, M <= 16. With S2 given (fused gate/up), out = silu(A x S) * (A x S2).
void bsr_decode_impl(torch::Tensor A, torch::Tensor S, const torch::Tensor* S2, torch::Tensor ptr,
                     torch::Tensor idx, torch::Tensor bid, torch::Tensor out, torch::Tensor scratch,
                     torch::Tensor counters, int64_t block, bool s_trans, int64_t split_k, int64_t tile_k,
                     int64_t stages) {
  const int64_t n_stores = S2 ? 2 : 1;
  TORCH_CHECK(A.is_cuda() && S.is_cuda() && out.is_cuda(), "tensors must be on the GPU");
  if (S2) {
    TORCH_CHECK(S2->is_cuda() && S2->scalar_type() == S.scalar_type() && S2->is_contiguous() &&
                    S2->sizes() == S.sizes() && reinterpret_cast<uintptr_t>(S2->data_ptr()) % 16 == 0,
                "S2 must match S (same shape and dtype, contiguous, 16-byte aligned)");
    TORCH_CHECK(s_trans, "the fused gate/up product reads the stores as stored");
  }
  TORCH_CHECK(A.dim() == 2 && out.dim() == 2, "A and out must be 2-D");
  TORCH_CHECK(A.scalar_type() == S.scalar_type() && A.scalar_type() == out.scalar_type(), "dtype mismatch");
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 || A.scalar_type() == at::kHalf, "bf16 or fp16 only");
  TORCH_CHECK(A.stride(1) == 1 && out.stride(1) == 1, "A and out need unit column stride");
  TORCH_CHECK(S.is_contiguous() && S.dim() == 3 && S.size(1) == block && S.size(2) == block,
              "S must be contiguous (nnz, block, block)");
  TORCH_CHECK(ptr.scalar_type() == at::kInt && idx.scalar_type() == at::kInt && bid.scalar_type() == at::kInt,
              "index arrays must be int32");
  const int64_t M = A.size(0);
  const int64_t RI = ptr.numel() - 1;
  TORCH_CHECK(M >= 1 && M <= DECODE_ROWS, "decode kernel takes 1 to 16 rows, got ", M);
  TORCH_CHECK(out.size(0) == M && out.size(1) == RI * block, "out must be (M, RI*block)");
  TORCH_CHECK(A.size(1) % block == 0, "A columns must be a multiple of the block");
  TORCH_CHECK(A.stride(0) % 8 == 0 && out.stride(0) % 8 == 0, "row strides must be multiples of 8 elements");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(A.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(S.data_ptr()) % 16 == 0,
              "A, S and out must be 16-byte aligned");
  TORCH_CHECK(split_k >= 1 && split_k <= 64, "split_k out of range");
  if (split_k > 1) {
    TORCH_CHECK(scratch.scalar_type() == at::kFloat &&
                    scratch.numel() >= decode_scratch_floats(RI, split_k, M, block, n_stores),
                "scratch too small");
    TORCH_CHECK(counters.scalar_type() == at::kInt && counters.numel() >= RI, "counters too small");
  }
  const c10::cuda::OptionalCUDAGuard guard(A.device());
  DecodeArgs a;
  a.A = A.data_ptr();
  a.lda = A.stride(0);
  a.S = S.data_ptr();
  a.S2 = S2 ? S2->data_ptr() : nullptr;
  a.ptr = ptr.data_ptr<int>();
  a.idx = idx.data_ptr<int>();
  a.bid = bid.data_ptr<int>();
  a.out = out.data_ptr();
  a.ldo = out.stride(0);
  a.scratch = split_k > 1 ? scratch.data_ptr<float>() : nullptr;
  a.counters = split_k > 1 ? reinterpret_cast<unsigned*>(counters.data_ptr<int>()) : nullptr;
  a.M = static_cast<int>(M);
  a.RI = static_cast<int>(RI);
  a.split_k = static_cast<int>(split_k);
  a.stream = at::cuda::getCurrentCUDAStream();
  const int blk = static_cast<int>(block), tk = static_cast<int>(tile_k), st = static_cast<int>(stages);
  if (A.scalar_type() == at::kBFloat16) {
    if (S2) dispatch_decode_fused<__nv_bfloat16>(a, blk, tk, st);
    else dispatch_decode<__nv_bfloat16>(a, blk, s_trans, tk, st);
  } else {
    if (S2) dispatch_decode_fused<__half>(a, blk, tk, st);
    else dispatch_decode<__half>(a, blk, s_trans, tk, st);
  }
}

void bsr_decode(torch::Tensor A, torch::Tensor S, torch::Tensor ptr, torch::Tensor idx, torch::Tensor bid,
                torch::Tensor out, torch::Tensor scratch, torch::Tensor counters, int64_t block, bool s_trans,
                int64_t split_k, int64_t tile_k, int64_t stages) {
  bsr_decode_impl(A, S, nullptr, ptr, idx, bid, out, scratch, counters, block, s_trans, split_k, tile_k, stages);
}

// out = silu(A x S_gate) * (A x S_up) for two stores on one block index (the forward layout).
void bsr_decode_gate_up(torch::Tensor A, torch::Tensor S_gate, torch::Tensor S_up, torch::Tensor ptr,
                        torch::Tensor idx, torch::Tensor bid, torch::Tensor out, torch::Tensor scratch,
                        torch::Tensor counters, int64_t block, int64_t split_k, int64_t tile_k, int64_t stages) {
  bsr_decode_impl(A, S_gate, &S_up, ptr, idx, bid, out, scratch, counters, block, true, split_k, tile_k, stages);
}


struct TrainArgs {
  const void* A;
  int64_t lda;
  const void* S;
  const int* ptr;
  const int* idx;
  const int* bid;
  void* out;
  int64_t ldo;
  int M;
  int RI;
  int m_tiles;
  int debug;
  cudaStream_t stream;
};


template <typename T, int BS, int TILE_M, int TILE_K, int STAGES, int WARPS_M, int WARPS_N, bool S_TRANS>
void launch_train(const TrainArgs& a) {
  constexpr int smem = TrainSmem<BS, TILE_M, TILE_K, STAGES>::BYTES;
  constexpr int threads = 32 * WARPS_M * WARPS_N;
  TORCH_CHECK(smem <= max_dynamic_smem(), "train config TILE_M=", TILE_M, " TILE_K=", TILE_K, " STAGES=", STAGES,
              " needs ", smem / 1024, " KB of shared memory; this device allows ", max_dynamic_smem() / 1024);
  auto kernel = bsr_train_kernel<T, BS, TILE_M, TILE_K, STAGES, WARPS_M, WARPS_N, S_TRANS>;
  static bool attr_set = false;
  if (!attr_set) {
    if (smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    attr_set = true;
  }
  dim3 grid(a.RI, a.m_tiles);
  kernel<<<grid, threads, smem, a.stream>>>(
      static_cast<const T*>(a.A), a.lda, static_cast<const T*>(a.S), a.ptr, a.idx, a.bid,
      static_cast<T*>(a.out), a.ldo, a.M, a.debug);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Instantiate a warp layout only when its accumulator tile fits in registers
// (16 to 128 fp32 per thread), so the template grid stays within what nvcc can build.
template <typename T, int BS, int TILE_M, int TILE_K, int STAGES, int WARPS, bool S_TRANS>
void launch_train_if_sane(const TrainArgs& a) {
  constexpr int WARPS_M = WARPS / 2;
  constexpr int WARPS_N = 2;
  constexpr int acc = (TILE_M / WARPS_M / 16) * (BS / WARPS_N / 8) * 4;
  if constexpr (acc >= 16 && acc <= 128 && TILE_M % (WARPS_M * 16) == 0) {
    launch_train<T, BS, TILE_M, TILE_K, STAGES, WARPS_M, WARPS_N, S_TRANS>(a);
  } else {
    TORCH_CHECK(false, "train config TILE_M=", TILE_M, " WARPS=", WARPS, " at block ", BS,
                " would hold ", acc, " accumulators per thread (16 to 128 allowed)");
  }
}

template <typename T, int BS, bool S_TRANS>
void dispatch_train_tile(const TrainArgs& a, int tile_m, int tile_k, int stages, int warps) {
#define SPARTAN_TRAIN_CASE(TM, TK, ST, W)                                          \
  if (tile_m == TM && tile_k == TK && stages == ST && warps == W)                 \
    return launch_train_if_sane<T, BS, TM, TK, ST, W, S_TRANS>(a);
  SPARTAN_TRAIN_CASE(128, 32, 4, 4)
  SPARTAN_TRAIN_CASE(128, 64, 3, 4)
#ifndef SPARTAN_FAST_BUILD
  SPARTAN_TRAIN_CASE(128, 32, 3, 4)
  SPARTAN_TRAIN_CASE(128, 64, 4, 4)
  SPARTAN_TRAIN_CASE(128, 32, 3, 8)
  SPARTAN_TRAIN_CASE(128, 32, 4, 8)
  SPARTAN_TRAIN_CASE(128, 64, 3, 8)
  SPARTAN_TRAIN_CASE(128, 64, 4, 8)
  SPARTAN_TRAIN_CASE(256, 32, 3, 8)
  SPARTAN_TRAIN_CASE(256, 32, 4, 8)
  SPARTAN_TRAIN_CASE(256, 64, 3, 8)
  SPARTAN_TRAIN_CASE(256, 64, 4, 8)
#endif
#undef SPARTAN_TRAIN_CASE
  TORCH_CHECK(false, "unsupported train config: TILE_M=", tile_m, " TILE_K=", tile_k, " STAGES=", stages,
              " WARPS=", warps, " (TILE_M 128 with 4 or 8 warps or 256 with 8; TILE_K 32 or 64; STAGES 3 or 4)");
}

template <typename T>
void dispatch_train(const TrainArgs& a, int block, bool s_trans, int tile_m, int tile_k, int stages, int warps) {
  if (block == 64) {
    return s_trans ? dispatch_train_tile<T, 64, true>(a, tile_m, tile_k, stages, warps)
                   : dispatch_train_tile<T, 64, false>(a, tile_m, tile_k, stages, warps);
  }
  if (block == 128) {
    return s_trans ? dispatch_train_tile<T, 128, true>(a, tile_m, tile_k, stages, warps)
                   : dispatch_train_tile<T, 128, false>(a, tile_m, tile_k, stages, warps);
  }
  TORCH_CHECK(false, "unsupported block size ", block, " (64 or 128)");
}

// Same product as bsr_decode for any M >= 1: out (M, RI*block) = A (M, J) times the
// block-sparse matrix, tiles of tile_m rows per CTA.
void bsr_train(torch::Tensor A, torch::Tensor S, torch::Tensor ptr, torch::Tensor idx, torch::Tensor bid,
               torch::Tensor out, int64_t block, bool s_trans, int64_t tile_m, int64_t tile_k, int64_t stages,
               int64_t warps, int64_t debug) {
  TORCH_CHECK(A.is_cuda() && S.is_cuda() && out.is_cuda(), "tensors must be on the GPU");
  TORCH_CHECK(A.dim() == 2 && out.dim() == 2, "A and out must be 2-D");
  TORCH_CHECK(A.scalar_type() == S.scalar_type() && A.scalar_type() == out.scalar_type(), "dtype mismatch");
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 || A.scalar_type() == at::kHalf, "bf16 or fp16 only");
  TORCH_CHECK(A.stride(1) == 1 && out.stride(1) == 1, "A and out need unit column stride");
  TORCH_CHECK(S.is_contiguous() && S.dim() == 3 && S.size(1) == block && S.size(2) == block,
              "S must be contiguous (nnz, block, block)");
  TORCH_CHECK(ptr.scalar_type() == at::kInt && idx.scalar_type() == at::kInt && bid.scalar_type() == at::kInt,
              "index arrays must be int32");
  const int64_t M = A.size(0);
  const int64_t RI = ptr.numel() - 1;
  TORCH_CHECK(M >= 1, "A has no rows");
  TORCH_CHECK(out.size(0) == M && out.size(1) == RI * block, "out must be (M, RI*block)");
  TORCH_CHECK(A.size(1) % block == 0, "A columns must be a multiple of the block");
  TORCH_CHECK(A.stride(0) % 8 == 0 && out.stride(0) % 8 == 0, "row strides must be multiples of 8 elements");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(A.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(S.data_ptr()) % 16 == 0,
              "A, S and out must be 16-byte aligned");
  const c10::cuda::OptionalCUDAGuard guard(A.device());
  TrainArgs a;
  a.A = A.data_ptr();
  a.lda = A.stride(0);
  a.S = S.data_ptr();
  a.ptr = ptr.data_ptr<int>();
  a.idx = idx.data_ptr<int>();
  a.bid = bid.data_ptr<int>();
  a.out = out.data_ptr();
  a.ldo = out.stride(0);
  a.M = static_cast<int>(M);
  a.RI = static_cast<int>(RI);
  a.m_tiles = static_cast<int>((M + tile_m - 1) / tile_m);
  a.debug = static_cast<int>(debug);
  a.stream = at::cuda::getCurrentCUDAStream();
  if (A.scalar_type() == at::kBFloat16) {
    dispatch_train<__nv_bfloat16>(a, static_cast<int>(block), s_trans, static_cast<int>(tile_m),
                                  static_cast<int>(tile_k), static_cast<int>(stages), static_cast<int>(warps));
  } else {
    dispatch_train<__half>(a, static_cast<int>(block), s_trans, static_cast<int>(tile_m),
                           static_cast<int>(tile_k), static_cast<int>(stages), static_cast<int>(warps));
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bsr_decode", &bsr_decode,
        "Block-sparse decode product (M <= 16) on the compacted block store with a CSR block index");
  m.def("decode_scratch_floats", &decode_scratch_floats, "fp32 scratch elements the decode kernel needs");
  m.def("bsr_decode_gate_up", &bsr_decode_gate_up,
        "Fused decode gate/up product: silu(A x S_gate) * (A x S_up) on one block index, one launch");
  m.def("bsr_train", &bsr_train, "Block-sparse product for any M on the compacted block store, tiles of tile_m rows",
        py::arg("A"), py::arg("S"), py::arg("ptr"), py::arg("idx"), py::arg("bid"), py::arg("out"), py::arg("block"),
        py::arg("s_trans"), py::arg("tile_m"), py::arg("tile_k"), py::arg("stages"), py::arg("warps"),
        py::arg("debug") = 0);
  m.def("max_dynamic_smem", &max_dynamic_smem, "largest dynamic shared memory a CTA may opt into on the current device");
}
