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
// Decode kernel (M <= 16). One CTA of 4 warps per (block-row, split of its compacted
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

template <int BS, int TILE_K, int STAGES>
struct DecodeSmem {
  static constexpr int A_ROW_BYTES = TILE_K * 2;
  static constexpr int A_TILE_BYTES = DECODE_ROWS * A_ROW_BYTES;
  static constexpr int B_TILE_BYTES = TILE_K * BS * 2;
  static constexpr int BYTES = STAGES * (A_TILE_BYTES + B_TILE_BYTES);
};

template <typename T, int BS, int TILE_K, int STAGES, bool S_TRANS>
__global__ void __launch_bounds__(DECODE_THREADS) bsr_decode_kernel(
    const T* __restrict__ A, int64_t lda,
    const T* __restrict__ S,
    const int* __restrict__ ptr, const int* __restrict__ idx, const int* __restrict__ bid,
    T* __restrict__ out, int64_t ldo,
    float* __restrict__ scratch, unsigned* __restrict__ counters,
    int M, int split_k) {
  using Sm = DecodeSmem<BS, TILE_K, STAGES>;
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
    const T* blk = S + static_cast<int64_t>(b) * BS * BS;
    unsigned char* b_dst = sB + buf * B_TILE_BYTES;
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

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[nt][e] = 0.f;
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
    const unsigned char* b_tile = sB + (t % STAGES) * B_TILE_BYTES;
#pragma unroll
    for (int k0 = 0; k0 < TILE_K; k0 += 16) {
      uint32_t a[4];
      {
        const int row = lane & 15;
        const int kc = (lane >> 4) * 8;
        ldmatrix_x4(a, smem_u32(a_tile + tile_offset<A_ROW_BYTES>(row, k0 + kc)));
      }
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
        Mma<T>::run(acc[nt], a, b[0], b[1]);
        Mma<T>::run(acc[nt + 1], a, b[2], b[3]);
      }
    }
  }

  // Epilogue. C fragment: (row g, cols c2, c2+1) in acc[.][0..1], (row g+8, same cols) in acc[.][2..3].
  const int g = lane >> 2;
  const int c2 = (lane & 3) * 2;
  if (split_k == 1) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = warp * WARP_COLS + nt * 8 + c2;
      T* o = out + static_cast<int64_t>(r) * BS + n;
      if (g < M) {
        *reinterpret_cast<uint32_t*>(o + static_cast<int64_t>(g) * ldo) = Mma<T>::pack(acc[nt][0], acc[nt][1]);
      }
      if (g + 8 < M) {
        *reinterpret_cast<uint32_t*>(o + static_cast<int64_t>(g + 8) * ldo) =
            Mma<T>::pack(acc[nt][2], acc[nt][3]);
      }
    }
    return;
  }

  // Partial tile of this split: scratch[(r*split_k + split)][m][BS], rows m < M.
  float* part = scratch + (static_cast<int64_t>(r) * split_k + split) * M * BS;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int n = warp * WARP_COLS + nt * 8 + c2;
    if (g < M) *reinterpret_cast<float2*>(part + g * BS + n) = make_float2(acc[nt][0], acc[nt][1]);
    if (g + 8 < M) *reinterpret_cast<float2*>(part + (g + 8) * BS + n) = make_float2(acc[nt][2], acc[nt][3]);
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
  const float* base = scratch + static_cast<int64_t>(r) * split_k * M * BS;
  for (int e = tid * 4; e < M * BS; e += DECODE_THREADS * 4) {
    const int m = e / BS;
    const int n = e - m * BS;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < split_k; ++s) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(base + (static_cast<int64_t>(s) * M + m) * BS + n));
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    T* o = out + static_cast<int64_t>(m) * ldo + static_cast<int64_t>(r) * BS + n;
    uint2 packed;
    packed.x = Mma<T>::pack(sum.x, sum.y);
    packed.y = Mma<T>::pack(sum.z, sum.w);
    *reinterpret_cast<uint2*>(o) = packed;
  }
  if (tid == 0) counters[r] = 0u;  // ready for the next launch, no memset needed
}

// ------------------------------------------------------------------------------------
// Host side
// ------------------------------------------------------------------------------------

struct DecodeArgs {
  const void* A;
  int64_t lda;
  const void* S;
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

template <typename T, int BS, int TILE_K, int STAGES, bool S_TRANS>
void launch_decode(const DecodeArgs& a) {
  constexpr int smem = DecodeSmem<BS, TILE_K, STAGES>::BYTES;
  auto kernel = bsr_decode_kernel<T, BS, TILE_K, STAGES, S_TRANS>;
  static bool attr_set = false;  // one per instantiation
  if (!attr_set) {
    if (smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    attr_set = true;
  }
  dim3 grid(a.RI, a.split_k);
  kernel<<<grid, DECODE_THREADS, smem, a.stream>>>(
      static_cast<const T*>(a.A), a.lda, static_cast<const T*>(a.S), a.ptr, a.idx, a.bid,
      static_cast<T*>(a.out), a.ldo, a.scratch, a.counters, a.M, a.split_k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, int BS, bool S_TRANS>
void dispatch_decode_tile(const DecodeArgs& a, int tile_k, int stages) {
  if (tile_k == 32 && stages == 3) return launch_decode<T, BS, 32, 3, S_TRANS>(a);
  if (tile_k == 32 && stages == 4) return launch_decode<T, BS, 32, 4, S_TRANS>(a);
  if (tile_k == 64 && stages == 3) return launch_decode<T, BS, 64, 3, S_TRANS>(a);
  if (tile_k == 64 && stages == 4) return launch_decode<T, BS, 64, 4, S_TRANS>(a);
  if constexpr (BS >= 128) {
    if (tile_k == 128 && stages == 3) return launch_decode<T, BS, 128, 3, S_TRANS>(a);
    if (tile_k == 128 && stages == 4) return launch_decode<T, BS, 128, 4, S_TRANS>(a);
  }
  TORCH_CHECK(false, "unsupported decode config: TILE_K=", tile_k, " STAGES=", stages, " for block ", BS);
}

template <typename T>
void dispatch_decode(const DecodeArgs& a, int block, bool s_trans, int tile_k, int stages) {
  if (block == 64) {
    return s_trans ? dispatch_decode_tile<T, 64, true>(a, tile_k, stages)
                   : dispatch_decode_tile<T, 64, false>(a, tile_k, stages);
  }
  if (block == 128) {
    return s_trans ? dispatch_decode_tile<T, 128, true>(a, tile_k, stages)
                   : dispatch_decode_tile<T, 128, false>(a, tile_k, stages);
  }
  TORCH_CHECK(false, "unsupported block size ", block, " (64 or 128)");
}

int64_t decode_scratch_floats(int64_t RI, int64_t split_k, int64_t M, int64_t block) {
  return split_k > 1 ? RI * split_k * M * block : 0;
}

// out[m, r*block + i] = sum A[m, idx*block + jj] * S(bid)[i, jj]; A (M, J) and out (M, RI*block)
// 2-D with unit column stride, M <= 16.
void bsr_decode(torch::Tensor A, torch::Tensor S, torch::Tensor ptr, torch::Tensor idx, torch::Tensor bid,
                torch::Tensor out, torch::Tensor scratch, torch::Tensor counters, int64_t block, bool s_trans,
                int64_t split_k, int64_t tile_k, int64_t stages) {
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
    TORCH_CHECK(scratch.scalar_type() == at::kFloat && scratch.numel() >= decode_scratch_floats(RI, split_k, M, block),
                "scratch too small");
    TORCH_CHECK(counters.scalar_type() == at::kInt && counters.numel() >= RI, "counters too small");
  }
  const c10::cuda::OptionalCUDAGuard guard(A.device());
  DecodeArgs a;
  a.A = A.data_ptr();
  a.lda = A.stride(0);
  a.S = S.data_ptr();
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
  if (A.scalar_type() == at::kBFloat16) {
    dispatch_decode<__nv_bfloat16>(a, static_cast<int>(block), s_trans, static_cast<int>(tile_k),
                                   static_cast<int>(stages));
  } else {
    dispatch_decode<__half>(a, static_cast<int>(block), s_trans, static_cast<int>(tile_k),
                            static_cast<int>(stages));
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bsr_decode", &bsr_decode,
        "Block-sparse decode product (M <= 16) on the compacted block store with a CSR block index");
  m.def("decode_scratch_floats", &decode_scratch_floats, "fp32 scratch elements the decode kernel needs");
}
