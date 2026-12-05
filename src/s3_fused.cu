// S3: fused recomputation. K is never stored. Each thread block owns a row
// tile of S, sweeps over column tiles of K, builds every tile of X X^T in
// registers, applies the kernel function and folds the tile straight into S.
// Footprint is O(nd + nk), independent of n^2.
//
// Variants (StrategyOptions::s3_variant), kept side by side for the ablation:
//   0  "atomic": the proposal's design. Columns in natural order, each K entry
//      added into a shared-memory BM x k accumulator with an atomic at bin
//      label(col). 64x64 tiles, 4x4 per thread.
//   1  "sorted": once per iteration the columns are stably counting-sorted by
//      cluster (O(n + nd)), so S = f(X Xp^T) Z. Column tiles never straddle a
//      cluster boundary, so every tile has one label and its contribution is
//      a plain row sum: register adds, a 16-lane shuffle, one store per
//      (row, cluster). No atomics, deterministic, any k up to kMaxK.
//      Same 64x64 core as variant 0.
//   2  "sorted, 128x128" (default): variant 1's epilogue on a faster core:
//      128x128 tiles, 8x8 per thread, float4 shared-memory reads, double-
//      buffered d-slabs. Optionally splits the tile list into P pieces
//      (grid.y) when there are too few row blocks to fill the GPU; pieces
//      write partial S buffers that a second kernel sums in fixed order, so
//      the result stays deterministic.
//   3  "sorted, 128x128, L2 order": variant 2's block, but a 1-D grid with
//      the P pieces of a row block adjacent in launch order, so they run
//      together and share the row tile in L2; P is chosen so that the
//      co-resident working set fits the L2 (see choose_split_l2). If d % 4
//      != 0, X is zero-padded once to a multiple of 4 (exact) so the float4
//      load path is always used.
#include <algorithm>
#include <sstream>

#include "common.h"
#include "strategy.h"

namespace kkm {

namespace {

// ===================================================== 64x64 core (v0, v1) ===

constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
constexpr int kThreads = (BM / TM) * (BN / TN);  // 256
constexpr int kTx = BN / TN;                     // 16 threads across a row
static_assert(kTx == 16, "flush shuffle assumes 16 lanes per row group");

// acc[p][q] = Xr[row0 + ty*TM + p] . Xc[col0 + tx*TN + q]
// Rows >= R and columns >= C read as zero.
__device__ __forceinline__ void tile_dot(const float* __restrict__ Xr,
                                         int64_t row0, int R,
                                         const float* __restrict__ Xc,
                                         int64_t col0, int C, int d,
                                         float (*As)[BM + 1],
                                         float (*Bs)[BN + 1],
                                         float (&acc)[TM][TN]) {
  const int tx = threadIdx.x % kTx;
  const int ty = threadIdx.x / kTx;
#pragma unroll
  for (int a = 0; a < TM; ++a)
#pragma unroll
    for (int b = 0; b < TN; ++b) acc[a][b] = 0.f;

  for (int k0 = 0; k0 < d; k0 += BK) {
    for (int e = threadIdx.x; e < BM * BK; e += kThreads) {
      const int m = e / BK, t = e % BK, gk = k0 + t;
      As[t][m] = (m < R && gk < d) ? Xr[(row0 + m) * d + gk] : 0.f;
      Bs[t][m] = (m < C && gk < d) ? Xc[(col0 + m) * d + gk] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < BK; ++t) {
      float a[TM], b[TN];
#pragma unroll
      for (int q = 0; q < TM; ++q) a[q] = As[t][ty * TM + q];
#pragma unroll
      for (int q = 0; q < TN; ++q) b[q] = Bs[t][tx * TN + q];
#pragma unroll
      for (int p = 0; p < TM; ++p)
#pragma unroll
        for (int q = 0; q < TN; ++q) acc[p][q] = fmaf(a[p], b[q], acc[p][q]);
    }
    __syncthreads();
  }
}

// ------------------------------------------------------- variant 0 ---

// kSmem: accumulate in a BM x k shared array, then store the block's rows.
// Otherwise (k too large for shared memory) add straight into a zeroed S.
template <bool kSmem>
__global__ void __launch_bounds__(kThreads)
s3_atomic_kernel(const float* __restrict__ X, int64_t n, int d,
                 const int* __restrict__ labels, float* __restrict__ S, int k) {
  __shared__ float As[BK][BM + 1];
  __shared__ float Bs[BK][BN + 1];
  extern __shared__ float accS[];  // [BM][k] when kSmem

  const int tx = threadIdx.x % kTx, ty = threadIdx.x / kTx;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int R = static_cast<int>(min(static_cast<int64_t>(BM), n - row0));
  if (kSmem) {
    for (int e = threadIdx.x; e < BM * k; e += kThreads) accS[e] = 0.f;
    __syncthreads();
  }

  float acc[TM][TN];
  for (int64_t c0 = 0; c0 < n; c0 += BN) {
    const int C = static_cast<int>(min(static_cast<int64_t>(BN), n - c0));
    tile_dot(X, row0, R, X, c0, C, d, As, Bs, acc);
#pragma unroll
    for (int q = 0; q < TN; ++q) {
      const int c = tx * TN + q;
      if (c >= C) continue;
      const int lab = labels[c0 + c];
#pragma unroll
      for (int p = 0; p < TM; ++p) {
        const int r = ty * TM + p;
        if (r >= R) continue;
        const float v = kernel_from_dot(acc[p][q]);
        if (kSmem)
          atomicAdd(&accS[r * k + lab], v);
        else
          atomicAdd(&S[(row0 + r) * k + lab], v);
      }
    }
  }

  if (kSmem) {
    __syncthreads();
    for (int e = threadIdx.x; e < R * k; e += kThreads) S[row0 * k + e] = accS[e];
  }
}

// ============================================== per-iteration plan (v1, v2) ===
//
// All O(n) or O(nd), all on the caller's stream:
//   chunk_count  per-chunk cluster histogram          bcnt[b][j]
//   plan         per-cluster prefix over chunks, cluster sizes and offsets,
//                and the list of column tiles of width <= bn (one label each)
//   scatter      stable counting-sort scatter          perm[pos] = i
//   gather       Xp[pos] = X[perm[pos]]

constexpr int kSortChunk = 2048;  // points per scatter block (one warp)

__global__ void chunk_count_kernel(const int* __restrict__ labels, int64_t n,
                                   int k, int* __restrict__ bcnt) {
  extern __shared__ int hist[];
  for (int j = threadIdx.x; j < k; j += blockDim.x) hist[j] = 0;
  __syncthreads();
  const int64_t i0 = static_cast<int64_t>(blockIdx.x) * kSortChunk;
  const int64_t i1 = min(n, i0 + kSortChunk);
  for (int64_t i = i0 + threadIdx.x; i < i1; i += blockDim.x)
    atomicAdd(&hist[labels[i]], 1);
  __syncthreads();
  for (int j = threadIdx.x; j < k; j += blockDim.x)
    bcnt[static_cast<int64_t>(blockIdx.x) * k + j] = hist[j];
}

// One block. Turns bcnt into per-chunk exclusive prefixes within each
// cluster, and writes counts, offsets and the tile list.
__global__ void plan_kernel(int* __restrict__ bcnt, int nb, int k, int bn,
                            int* __restrict__ counts, int* __restrict__ offsets,
                            int* __restrict__ tile_c0, int* __restrict__ tile_len,
                            int* __restrict__ tile_label,
                            int* __restrict__ ntiles) {
  extern __shared__ int tstart[];  // [k]
  for (int j = threadIdx.x; j < k; j += blockDim.x) {
    int run = 0;
    for (int b = 0; b < nb; ++b) {
      const int c = bcnt[static_cast<int64_t>(b) * k + j];
      bcnt[static_cast<int64_t>(b) * k + j] = run;
      run += c;
    }
    counts[j] = run;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int off = 0, t = 0;
    for (int j = 0; j < k; ++j) {
      offsets[j] = off;
      tstart[j] = t;
      off += counts[j];
      t += (counts[j] + bn - 1) / bn;
    }
    *ntiles = t;
  }
  __syncthreads();
  for (int j = threadIdx.x; j < k; j += blockDim.x) {
    const int cnt = counts[j], nt = (cnt + bn - 1) / bn;
    for (int s = 0; s < nt; ++s) {
      const int t = tstart[j] + s;
      tile_c0[t] = offsets[j] + s * bn;
      tile_len[t] = min(bn, cnt - s * bn);
      tile_label[t] = j;
    }
  }
}

// One warp per chunk, walking it 32 points at a time in index order, so the
// sort is stable and the permutation deterministic.
__global__ void scatter_kernel(const int* __restrict__ labels, int64_t n, int k,
                               const int* __restrict__ bcnt,
                               const int* __restrict__ offsets,
                               int* __restrict__ perm) {
  extern __shared__ int running[];  // [k]
  const int lane = threadIdx.x;
  for (int j = lane; j < k; j += 32) running[j] = 0;
  __syncwarp();
  const int64_t i0 = static_cast<int64_t>(blockIdx.x) * kSortChunk;
  const int* base = bcnt + static_cast<int64_t>(blockIdx.x) * k;
  for (int s = 0; s < kSortChunk; s += 32) {
    const int64_t i = i0 + s + lane;
    const bool valid = i < n;
    const int lab = valid ? labels[i] : -1;
    const unsigned mask = __match_any_sync(0xffffffffu, lab);
    const int rank = __popc(mask & ((1u << lane) - 1u));
    if (valid) perm[offsets[lab] + base[lab] + running[lab] + rank] = static_cast<int>(i);
    __syncwarp();
    if (valid && lane == 31 - __clz(mask)) running[lab] += __popc(mask);
    __syncwarp();
  }
}

__global__ void gather_kernel(const float* __restrict__ X,
                              const int* __restrict__ perm, int64_t n, int d,
                              float* __restrict__ Xp) {
  const int64_t total = n * d;
  for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       e < total; e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t p = e / d;
    Xp[e] = X[static_cast<int64_t>(perm[p]) * d + (e - p * d)];
  }
}

// ------------------------------------------------------- variant 1 ---

__global__ void __launch_bounds__(kThreads)
s3_sorted_kernel(const float* __restrict__ X, const float* __restrict__ Xp,
                 int64_t n, int d, const int* __restrict__ tile_c0,
                 const int* __restrict__ tile_len,
                 const int* __restrict__ tile_label,
                 const int* __restrict__ ntiles_ptr,
                 const int* __restrict__ counts, float* __restrict__ S, int k) {
  __shared__ float As[BK][BM + 1];
  __shared__ float Bs[BK][BN + 1];

  const int tx = threadIdx.x % kTx, ty = threadIdx.x / kTx;
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int R = static_cast<int>(min(static_cast<int64_t>(BM), n - row0));
  const int nt = *ntiles_ptr;

  float rs[TM];
  float acc[TM][TN];
  int cur = -1;

  // Sum rs over the 16 tx lanes of each row and store S[row][cur]. The
  // condition that triggers a flush is block-uniform, so no divergence.
  auto flush = [&]() {
#pragma unroll
    for (int p = 0; p < TM; ++p) {
      float v = rs[p];
#pragma unroll
      for (int off = kTx / 2; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off, kTx);
      const int r = ty * TM + p;
      if (tx == 0 && r < R) S[(row0 + r) * k + cur] = v;
    }
  };

  for (int t = 0; t < nt; ++t) {
    const int lab = tile_label[t];
    if (lab != cur) {
      if (cur >= 0) flush();
      cur = lab;
#pragma unroll
      for (int p = 0; p < TM; ++p) rs[p] = 0.f;
    }
    const int len = tile_len[t];
    tile_dot(X, row0, R, Xp, tile_c0[t], len, d, As, Bs, acc);
    // Padded columns would give kernel(0) = 1, not 0: mask them out.
#pragma unroll
    for (int q = 0; q < TN; ++q) {
      if (tx * TN + q >= len) continue;
#pragma unroll
      for (int p = 0; p < TM; ++p) rs[p] += kernel_from_dot(acc[p][q]);
    }
  }
  if (cur >= 0) flush();

  // Empty clusters have no tiles; their S entries are exactly 0.
  for (int e = threadIdx.x; e < R * k; e += kThreads) {
    const int j = e % k;
    if (counts[j] == 0) S[row0 * k + e] = 0.f;
  }
}

// =========================================================== variant 2 ===
//
// 128x128 output tile, 256 threads as 16 x 16, 8x8 outputs per thread.
// A thread owns rows {ty*4 + 0..3, 64 + ty*4 + 0..3} and the same pattern
// of columns, so its shared-memory reads are float4 and conflict-free.
// d is staged 8 at a time, double-buffered: the next slab is loaded into
// registers while the current one is multiplied.

namespace big {
constexpr int BM = 128, BN = 128, BK = 8, PAD = 4;
constexpr int kThreads = 256;
constexpr int kTx = 16;
}  // namespace big

using SlabA = float[big::BK][big::BM + big::PAD];
using SlabB = float[big::BK][big::BN + big::PAD];

// Thread t loads row t/2, dims k0 + (t%2)*4 .. +3 of a 128 x 8 slab. With
// kVec (d % 4 == 0) that is a single aligned float4 load.
template <bool kVec>
__device__ __forceinline__ void load_slab(const float* __restrict__ X,
                                          int64_t base, int lim, int d, int k0,
                                          float (&r)[4]) {
  const int m = threadIdx.x >> 1;
  const int kk = k0 + (threadIdx.x & 1) * 4;
  r[0] = r[1] = r[2] = r[3] = 0.f;
  if (m >= lim) return;
  const float* p = X + (base + m) * d + kk;
  if (kVec) {
    if (kk < d) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(p));
      r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (kk + i < d) r[i] = __ldg(p + i);
  }
}

// Transposed store: slab[k][m]. PAD = 4 puts the two threads that share m
// (k offsets 0 and 4) 16 banks apart, so the warp's stores do not conflict.
__device__ __forceinline__ void store_slab(float (*s)[big::BM + big::PAD],
                                           const float (&r)[4]) {
  const int m = threadIdx.x >> 1;
  const int kk = (threadIdx.x & 1) * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) s[kk + i][m] = r[i];
}

template <bool kVec>
__device__ __forceinline__ void tile_dot_big(const float* __restrict__ Xr,
                                             int64_t row0, int R,
                                             const float* __restrict__ Xc,
                                             int64_t col0, int C, int d,
                                             SlabA* As, SlabB* Bs,
                                             float (&acc)[8][8]) {
  const int tx = threadIdx.x % big::kTx, ty = threadIdx.x / big::kTx;
#pragma unroll
  for (int p = 0; p < 8; ++p)
#pragma unroll
    for (int q = 0; q < 8; ++q) acc[p][q] = 0.f;

  float ra[4], rb[4];
  load_slab<kVec>(Xr, row0, R, d, 0, ra);
  load_slab<kVec>(Xc, col0, C, d, 0, rb);
  store_slab(As[0], ra);
  store_slab(Bs[0], rb);
  __syncthreads();

  int buf = 0;
  for (int k0 = 0; k0 < d; k0 += big::BK) {
    const bool more = k0 + big::BK < d;
    if (more) {
      load_slab<kVec>(Xr, row0, R, d, k0 + big::BK, ra);
      load_slab<kVec>(Xc, col0, C, d, k0 + big::BK, rb);
    }
#pragma unroll
    for (int t = 0; t < big::BK; ++t) {
      const float4 a0 = *reinterpret_cast<const float4*>(&As[buf][t][ty * 4]);
      const float4 a1 = *reinterpret_cast<const float4*>(&As[buf][t][64 + ty * 4]);
      const float4 b0 = *reinterpret_cast<const float4*>(&Bs[buf][t][tx * 4]);
      const float4 b1 = *reinterpret_cast<const float4*>(&Bs[buf][t][64 + tx * 4]);
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int p = 0; p < 8; ++p)
#pragma unroll
        for (int q = 0; q < 8; ++q) acc[p][q] = fmaf(a[p], b[q], acc[p][q]);
    }
    if (more) {
      // Buffer buf^1 was last read before the previous barrier: safe.
      store_slab(As[buf ^ 1], ra);
      store_slab(Bs[buf ^ 1], rb);
    }
    __syncthreads();
    buf ^= 1;
  }
}

__device__ __forceinline__ int big_local(int i, int t) {  // i in 0..7
  return i < 4 ? t * 4 + i : 64 + t * 4 + (i - 4);
}

// One block's work: row block `rb`, piece `piece` of P. The piece handles
// tiles [nt*piece/P, nt*(piece+1)/P) and writes out + piece*n*k. With P == 1,
// out is S itself and the block zeroes the empty clusters; with P > 1 the
// caller zeroed the partial buffers. Shared by v2 and v3, which differ only
// in how blocks map to (rb, piece).
template <bool kVec>
__device__ __forceinline__ void big_block(const float* __restrict__ X,
                                          const float* __restrict__ Xp, int64_t n, int d,
                                          const int* __restrict__ tile_c0,
                                          const int* __restrict__ tile_len,
                                          const int* __restrict__ tile_label,
                                          const int* __restrict__ ntiles_ptr,
                                          const int* __restrict__ counts,
                                          float* __restrict__ out, int k, int64_t rb,
                                          int piece, int P, SlabA* As, SlabB* Bs) {
  const int tx = threadIdx.x % big::kTx, ty = threadIdx.x / big::kTx;
  const int64_t row0 = rb * big::BM;
  const int R = static_cast<int>(min(static_cast<int64_t>(big::BM), n - row0));
  const int nt = *ntiles_ptr;
  const int t0 = static_cast<int>(static_cast<int64_t>(nt) * piece / P);
  const int t1 = static_cast<int>(static_cast<int64_t>(nt) * (piece + 1) / P);
  out += static_cast<int64_t>(piece) * n * k;

  float rs[8];
  float acc[8][8];
  int cur = -1;

  auto flush = [&]() {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      float v = rs[p];
#pragma unroll
      for (int off = big::kTx / 2; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off, big::kTx);
      const int r = big_local(p, ty);
      if (tx == 0 && r < R) out[(row0 + r) * k + cur] = v;
    }
  };

  for (int t = t0; t < t1; ++t) {
    const int lab = tile_label[t];
    if (lab != cur) {
      if (cur >= 0) flush();
      cur = lab;
#pragma unroll
      for (int p = 0; p < 8; ++p) rs[p] = 0.f;
    }
    const int len = tile_len[t];
    tile_dot_big<kVec>(X, row0, R, Xp, tile_c0[t], len, d, As, Bs, acc);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      if (big_local(q, tx) >= len) continue;  // padded column: kernel(0) = 1
#pragma unroll
      for (int p = 0; p < 8; ++p) rs[p] += kernel_from_dot(acc[p][q]);
    }
  }
  if (cur >= 0) flush();

  if (P == 1) {
    for (int e = threadIdx.x; e < R * k; e += big::kThreads) {
      const int j = e % k;
      if (counts[j] == 0) out[row0 * k + e] = 0.f;
    }
  }
}

// v2: grid = (row blocks, P). Blocks launch with blockIdx.x fastest, so the
// co-resident blocks are all different row blocks.
template <bool kVec>
__global__ void __launch_bounds__(big::kThreads, 2)
s3_big_kernel(const float* __restrict__ X, const float* __restrict__ Xp,
              int64_t n, int d, const int* __restrict__ tile_c0,
              const int* __restrict__ tile_len, const int* __restrict__ tile_label,
              const int* __restrict__ ntiles_ptr, const int* __restrict__ counts,
              float* __restrict__ out, int k) {
  __shared__ __align__(16) SlabA As[2];
  __shared__ __align__(16) SlabB Bs[2];
  big_block<kVec>(X, Xp, n, d, tile_c0, tile_len, tile_label, ntiles_ptr, counts, out, k,
                  blockIdx.x, blockIdx.y, gridDim.y, As, Bs);
}

// v3: 1-D grid of rows * P blocks, piece fastest. The P pieces of one row
// block are adjacent in launch order, so they run together and share that
// row tile in L2: co-resident blocks touch ~slots/P row tiles (+ ~P column
// tiles) instead of `slots` row tiles.
template <bool kVec>
__global__ void __launch_bounds__(big::kThreads, 2)
s3_big_l2_kernel(const float* __restrict__ X, const float* __restrict__ Xp,
                 int64_t n, int d, const int* __restrict__ tile_c0,
                 const int* __restrict__ tile_len, const int* __restrict__ tile_label,
                 const int* __restrict__ ntiles_ptr, const int* __restrict__ counts,
                 float* __restrict__ out, int k, int P) {
  __shared__ __align__(16) SlabA As[2];
  __shared__ __align__(16) SlabB Bs[2];
  big_block<kVec>(X, Xp, n, d, tile_c0, tile_len, tile_label, ntiles_ptr, counts, out, k,
                  blockIdx.x / P, blockIdx.x % P, P, As, Bs);
}

// S[e] = sum_p part[p][e], in fixed order p = 0..P-1.
__global__ void reduce_parts_kernel(const float* __restrict__ part, int P,
                                    int64_t nk, float* __restrict__ S) {
  for (int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       e < nk; e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float s = 0.f;
    for (int p = 0; p < P; ++p) s += part[p * nk + e];
    S[e] = s;
  }
}

// ---------------------------------------------------------- strategy ---

constexpr int kMaxSplit = 16;       // v2's wave-filling search
constexpr int kMaxSplitL2 = 64;     // v3's L2 search (= the CLI's limit)
constexpr double kL2Fraction = 0.7; // v3: share of L2 the working set may use
constexpr size_t kMaxPartBytes = size_t(512) << 20;

class S3Strategy : public SStrategy {
 public:
  explicit S3Strategy(const StrategyOptions& o)
      : variant_(o.s3_variant), split_opt_(o.s3_split) {}
  ~S3Strategy() override {
    if (!dev_) return;
    for (void* p : {static_cast<void*>(Xp_), static_cast<void*>(perm_),
                    static_cast<void*>(bcnt_), static_cast<void*>(counts_),
                    static_cast<void*>(offsets_), static_cast<void*>(tile_c0_),
                    static_cast<void*>(tile_len_), static_cast<void*>(tile_label_),
                    static_cast<void*>(ntiles_), static_cast<void*>(part_),
                    static_cast<void*>(Xpad_)})
      if (p) dev_->free(p);
  }

  std::string name() const override { return "s3"; }

  void setup(const StrategyContext& ctx) override {
    n_ = ctx.n;
    d_ = d_in_ = ctx.d;
    k_ = ctx.k;
    X_ = ctx.d_X;
    dev_ = ctx.dev;
    if (k_ > kMaxK) throw std::invalid_argument("s3: k exceeds kMaxK");
    if (ceil_div(n_, BM) > 0x7fffffff) throw std::invalid_argument("s3: n too large");
    if (variant_ == 0) return;

    bn_ = variant_ == 1 ? BN : big::BN;
    const size_t n = static_cast<size_t>(n_);
    if (variant_ == 3 && d_ % 4 != 0) {
      // Zero-pad the rows to a multiple of 4 so the float4 load path is used.
      // Exact: zero columns change no dot product. From here on d_ is the
      // padded width the kernels see; d_in_ is the dataset's d.
      d_ = (d_in_ + 3) / 4 * 4;
      Xpad_ = dev_->alloc_n<float>(n * d_, "s3.Xpad");
      CUDA_CHECK(cudaMemset(Xpad_, 0, n * d_ * sizeof(float)));
      CUDA_CHECK(cudaMemcpy2D(Xpad_, d_ * sizeof(float), ctx.d_X, d_in_ * sizeof(float),
                              d_in_ * sizeof(float), n, cudaMemcpyDeviceToDevice));
      X_ = Xpad_;
    }
    vec_ = variant_ >= 2 && d_ % 4 == 0;
    nb_ = static_cast<int>(ceil_div(n_, kSortChunk));
    max_tiles_ = static_cast<int>(ceil_div(n_, bn_)) + k_;
    if (variant_ == 2) split_ = choose_split();
    if (variant_ == 3) split_ = choose_split_l2();

    Xp_ = dev_->alloc_n<float>(n * d_, "s3.Xp");
    perm_ = dev_->alloc_n<int>(n, "s3.perm");
    bcnt_ = dev_->alloc_n<int>(static_cast<size_t>(nb_) * k_, "s3.bcnt");
    counts_ = dev_->alloc_n<int>(k_, "s3.counts");
    offsets_ = dev_->alloc_n<int>(k_, "s3.offsets");
    tile_c0_ = dev_->alloc_n<int>(max_tiles_, "s3.tile_c0");
    tile_len_ = dev_->alloc_n<int>(max_tiles_, "s3.tile_len");
    tile_label_ = dev_->alloc_n<int>(max_tiles_, "s3.tile_label");
    ntiles_ = dev_->alloc_n<int>(1, "s3.ntiles");
    if (split_ > 1)
      part_ = dev_->alloc_n<float>(static_cast<size_t>(split_) * n * k_, "s3.part");
  }

  void compute_S(const int* d_labels, float* d_S, cudaStream_t stream) override {
    if (variant_ == 0) {
      const unsigned rblocks = static_cast<unsigned>(ceil_div(n_, BM));
      const size_t smem = static_cast<size_t>(BM) * k_ * sizeof(float);
      if (smem <= 48 * 1024) {
        s3_atomic_kernel<true><<<rblocks, kThreads, smem, stream>>>(X_, n_, d_, d_labels,
                                                                  d_S, k_);
      } else {
        CUDA_CHECK(cudaMemsetAsync(d_S, 0, static_cast<size_t>(n_) * k_ * sizeof(float),
                                   stream));
        s3_atomic_kernel<false><<<rblocks, kThreads, 0, stream>>>(X_, n_, d_, d_labels,
                                                                d_S, k_);
      }
      CUDA_CHECK_LAUNCH();
      return;
    }

    build_plan(d_labels, stream);
    if (variant_ == 1) {
      s3_sorted_kernel<<<static_cast<unsigned>(ceil_div(n_, BM)), kThreads, 0, stream>>>(
          X_, Xp_, n_, d_, tile_c0_, tile_len_, tile_label_, ntiles_, counts_, d_S, k_);
      CUDA_CHECK_LAUNCH();
      return;
    }

    const int64_t nk = n_ * k_;
    float* out = d_S;
    if (split_ > 1) {
      out = part_;
      CUDA_CHECK(cudaMemsetAsync(part_, 0, static_cast<size_t>(split_) * nk * sizeof(float),
                                 stream));
    }
    const int64_t rows = ceil_div(n_, big::BM);
    if (variant_ == 3) {
      const unsigned blocks = static_cast<unsigned>(rows * split_);
      if (vec_)
        s3_big_l2_kernel<true><<<blocks, big::kThreads, 0, stream>>>(
            X_, Xp_, n_, d_, tile_c0_, tile_len_, tile_label_, ntiles_, counts_, out, k_,
            split_);
      else
        s3_big_l2_kernel<false><<<blocks, big::kThreads, 0, stream>>>(
            X_, Xp_, n_, d_, tile_c0_, tile_len_, tile_label_, ntiles_, counts_, out, k_,
            split_);
    } else {
      const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(split_));
      if (vec_)
        s3_big_kernel<true><<<grid, big::kThreads, 0, stream>>>(
            X_, Xp_, n_, d_, tile_c0_, tile_len_, tile_label_, ntiles_, counts_, out, k_);
      else
        s3_big_kernel<false><<<grid, big::kThreads, 0, stream>>>(
            X_, Xp_, n_, d_, tile_c0_, tile_len_, tile_label_, ntiles_, counts_, out, k_);
    }
    CUDA_CHECK_LAUNCH();
    if (split_ > 1) {
      const int64_t blocks = std::min<int64_t>(ceil_div(nk, 256), 65535);
      reduce_parts_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(part_, split_,
                                                                            nk, d_S);
      CUDA_CHECK_LAUNCH();
    }
  }

  std::string report_json() const override {
    std::ostringstream o;
    const bool v2 = variant_ >= 2;
    o << "\"s3_variant\": " << variant_ << ", \"s3_tile\": ["
      << (v2 ? big::BM : BM) << ", " << (v2 ? big::BN : BN) << ", " << (v2 ? 8 : TM)
      << ", " << (v2 ? 8 : TN) << "], \"s3_split\": " << split_
      << ", \"s3_slots\": " << slots_ << ", \"s3_workspace_bytes\": " << workspace_bytes();
    if (variant_ == 3)
      o << ", \"s3_d_kernel\": " << d_ << ", \"s3_l2_bytes\": " << l2_bytes_
        << ", \"s3_ws_bytes\": " << static_cast<int64_t>(working_set(split_))
        << ", \"s3_ws_target_bytes\": " << static_cast<int64_t>(kL2Fraction * l2_bytes_);
    return o.str();
  }

 private:
  // Concurrent blocks the GPU holds for the 128x128 kernel.
  int resident_slots() const {
    int dev = 0, sms = 0, per_sm = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    if (variant_ == 3 && vec_)
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, s3_big_l2_kernel<true>, big::kThreads, 0));
    else if (variant_ == 3)
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, s3_big_l2_kernel<false>, big::kThreads, 0));
    else if (vec_)
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, s3_big_kernel<true>, big::kThreads, 0));
    else
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, s3_big_kernel<false>, big::kThreads, 0));
    return sms * std::max(per_sm, 1);
  }

  // v3 model of the bytes that co-resident blocks keep re-reading from L2:
  // slots/P distinct 128 x d row tiles (each re-read once per column tile)
  // plus ~P distinct column tiles in flight (one per piece position).
  double working_set(int P) const {
    const double tile = static_cast<double>(big::BM) * d_ * sizeof(float);
    return (static_cast<double>(slots_) / P + P) * tile;
  }

  // v3: the smallest P whose working set fits kL2Fraction of the L2, or the
  // P with the smallest working set (~sqrt(slots)) if none fits; never below
  // v2's wave-filling choice. Same guards as v2 (>= 4 tiles per piece,
  // partial buffers <= kMaxPartBytes), plus: the partial buffers must fit the
  // device budget left after the rest of the workspace.
  int choose_split_l2() {
    int dev = 0, l2 = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    l2_bytes_ = l2;
    const int waveP = choose_split();  // sets slots_; honours a forced P
    if (split_opt_ > 0) return split_opt_;
    const int64_t tiles = ceil_div(n_, big::BN);
    const size_t part1 = static_cast<size_t>(n_) * k_ * sizeof(float);
    const size_t rest = static_cast<size_t>(n_) * d_ * sizeof(float) +
                        static_cast<size_t>(n_) * sizeof(int) +
                        static_cast<size_t>(nb_) * k_ * sizeof(int) +
                        (2 * static_cast<size_t>(k_) + 3 * max_tiles_ + 1) * sizeof(int);
    const size_t free_b = dev_->limit() > dev_->used() ? dev_->limit() - dev_->used() : 0;
    const size_t part_cap = std::min(kMaxPartBytes, free_b > rest ? free_b - rest : 0);
    const double target = kL2Fraction * l2_bytes_;
    int fitP = 0, minP = 1;
    for (int P = 1; P <= kMaxSplitL2; ++P) {
      if (P > 1 && (tiles / P < 4 || P * part1 > part_cap)) break;
      if (working_set(P) < working_set(minP)) minP = P;
      if (working_set(P) <= target) {
        fitP = P;
        break;
      }
    }
    const int P = fitP ? fitP : minP;
    return std::max(P, waveP);
  }

  // P pieces per row block. Every block does about 1/P of a row's work, so
  // the time is ~ waves(P) / P with waves(P) = ceil(rows * P / slots); pick
  // the smallest P within 2% of the best, so that P > 1 is used only when it
  // fixes a poorly filled last wave. Bounded so that each piece keeps >= 4
  // tiles and the partial buffers stay small.
  int choose_split() {
    slots_ = resident_slots();
    if (split_opt_ > 0) return split_opt_;
    const int64_t rows = ceil_div(n_, big::BM);
    const int64_t tiles = ceil_div(n_, big::BN);
    double best = 1e30;
    int bestP = 1;
    for (int P = 1; P <= kMaxSplit; ++P) {
      if (P > 1 && (tiles / P < 4 ||
                    static_cast<size_t>(P) * n_ * k_ * sizeof(float) > kMaxPartBytes))
        break;
      const double cost = static_cast<double>(ceil_div(rows * P, slots_)) / P *
                          (1.0 + 0.02 * (P - 1));  // memset + reduce
      if (cost < best * 0.98) {
        best = cost;
        bestP = P;
      }
    }
    return bestP;
  }

  void build_plan(const int* d_labels, cudaStream_t stream) {
    const size_t ksmem = static_cast<size_t>(k_) * sizeof(int);
    chunk_count_kernel<<<nb_, 256, ksmem, stream>>>(d_labels, n_, k_, bcnt_);
    CUDA_CHECK_LAUNCH();
    plan_kernel<<<1, std::min(k_, 1024), ksmem, stream>>>(
        bcnt_, nb_, k_, bn_, counts_, offsets_, tile_c0_, tile_len_, tile_label_, ntiles_);
    CUDA_CHECK_LAUNCH();
    scatter_kernel<<<nb_, 32, ksmem, stream>>>(d_labels, n_, k_, bcnt_, offsets_, perm_);
    CUDA_CHECK_LAUNCH();
    const int64_t gblocks = std::min<int64_t>(ceil_div(n_ * d_, 256), 65535);
    gather_kernel<<<static_cast<unsigned>(gblocks), 256, 0, stream>>>(X_, perm_, n_, d_,
                                                                      Xp_);
    CUDA_CHECK_LAUNCH();
  }

  size_t workspace_bytes() const {
    if (variant_ == 0) return 0;
    const size_t n = static_cast<size_t>(n_);
    return (Xpad_ ? 2 : 1) * n * d_ * sizeof(float) + n * sizeof(int) +
           static_cast<size_t>(nb_) * k_ * sizeof(int) +
           (2 * static_cast<size_t>(k_) + 3 * max_tiles_ + 1) * sizeof(int) +
           (split_ > 1 ? static_cast<size_t>(split_) * n * k_ * sizeof(float) : 0);
  }

  int variant_, split_opt_;
  int64_t n_ = 0;
  int d_ = 0, k_ = 0;
  int d_in_ = 0;            // dataset d; d_ is the kernel width (padded in v3)
  const float* X_ = nullptr;
  DeviceBudget* dev_ = nullptr;
  // variants 1, 2
  int bn_ = 0, nb_ = 0, max_tiles_ = 0;
  bool vec_ = false;
  int split_ = 1, slots_ = 0;
  int64_t l2_bytes_ = 0;  // v3
  float* Xp_ = nullptr;
  int* perm_ = nullptr;
  int* bcnt_ = nullptr;
  int* counts_ = nullptr;
  int* offsets_ = nullptr;
  int* tile_c0_ = nullptr;
  int* tile_len_ = nullptr;
  int* tile_label_ = nullptr;
  int* ntiles_ = nullptr;
  float* part_ = nullptr;  // split_ x n x k partial S, variants 2/3 with split_ > 1
  float* Xpad_ = nullptr;  // v3 with d % 4 != 0: X zero-padded to d_ columns
};

}  // namespace

std::unique_ptr<SStrategy> make_s3(const StrategyOptions& o) {
  return std::make_unique<S3Strategy>(o);
}

}  // namespace kkm
