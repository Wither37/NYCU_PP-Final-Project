// S3: fused recomputation. K is never stored. Each thread block owns BM rows
// of S, sweeps over column tiles of K, builds every BM x BN tile of X X^T in
// registers, applies the kernel function and folds the tile straight into S.
// Footprint is O(nd + nk), independent of n^2.
//
// Variants (StrategyOptions::s3_variant):
//   0  "atomic": columns in their natural order. Each K entry is added into a
//      shared-memory BM x k accumulator with an atomic at bin label(col).
//      Kept as the ablation baseline.
//   1  "sorted": once per iteration the columns are stably counting-sorted by
//      cluster (O(n + nd)), so S = f(X Xp^T) Z with Z block-diagonal-ish.
//      Column tiles never straddle a cluster boundary, so every tile has one
//      label and its contribution is a plain row sum: register adds, a
//      16-lane shuffle, one store per (row, cluster). No atomics anywhere,
//      deterministic, and independent of k up to kMaxK.
#include <sstream>

#include "common.h"
#include "strategy.h"

namespace kkm {

namespace {

// Tile geometry: BM x BN output tile per block, 256 threads, TM x TN per
// thread, d staged through shared memory BK at a time.
constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
constexpr int kThreads = (BM / TM) * (BN / TN);  // 256
constexpr int kTx = BN / TN;                     // 16 threads across a row
static_assert(kTx == 16, "flush shuffle assumes 16 lanes per row group");

// acc[p][q] = Xr[row0 + ty*TM + p] . Xc[col0 + tx*TN + q]
// Rows >= R and columns >= C read as zero (their acc is garbage-free: 0).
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

// ------------------------------------------------------- variant 1 ---
//
// Per-iteration plan, all O(n) or O(nd), all on the caller's stream:
//   chunk_count  per-chunk cluster histogram          bcnt[b][j]
//   plan         per-cluster prefix over chunks, cluster sizes and offsets,
//                and the list of column tiles (one label each)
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
__global__ void plan_kernel(int* __restrict__ bcnt, int nb, int k,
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
      t += (counts[j] + BN - 1) / BN;
    }
    *ntiles = t;
  }
  __syncthreads();
  for (int j = threadIdx.x; j < k; j += blockDim.x) {
    const int cnt = counts[j], nt = (cnt + BN - 1) / BN;
    for (int s = 0; s < nt; ++s) {
      const int t = tstart[j] + s;
      tile_c0[t] = offsets[j] + s * BN;
      tile_len[t] = min(BN, cnt - s * BN);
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

// ---------------------------------------------------------- strategy ---

class S3Strategy : public SStrategy {
 public:
  explicit S3Strategy(const StrategyOptions& o) : variant_(o.s3_variant) {}
  ~S3Strategy() override {
    if (!dev_) return;
    for (void* p : {static_cast<void*>(Xp_), static_cast<void*>(perm_),
                    static_cast<void*>(bcnt_), static_cast<void*>(counts_),
                    static_cast<void*>(offsets_), static_cast<void*>(tile_c0_),
                    static_cast<void*>(tile_len_), static_cast<void*>(tile_label_),
                    static_cast<void*>(ntiles_)})
      if (p) dev_->free(p);
  }

  std::string name() const override { return "s3"; }

  void setup(const StrategyContext& ctx) override {
    n_ = ctx.n;
    d_ = ctx.d;
    k_ = ctx.k;
    X_ = ctx.d_X;
    dev_ = ctx.dev;
    if (k_ > kMaxK) throw std::invalid_argument("s3: k exceeds kMaxK");
    if (ceil_div(n_, BM) > 0x7fffffff) throw std::invalid_argument("s3: n too large");
    if (variant_ == 1) {
      const size_t n = static_cast<size_t>(n_);
      nb_ = static_cast<int>(ceil_div(n_, kSortChunk));
      max_tiles_ = static_cast<int>(ceil_div(n_, BN)) + k_;
      Xp_ = dev_->alloc_n<float>(n * d_, "s3.Xp");
      perm_ = dev_->alloc_n<int>(n, "s3.perm");
      bcnt_ = dev_->alloc_n<int>(static_cast<size_t>(nb_) * k_, "s3.bcnt");
      counts_ = dev_->alloc_n<int>(k_, "s3.counts");
      offsets_ = dev_->alloc_n<int>(k_, "s3.offsets");
      tile_c0_ = dev_->alloc_n<int>(max_tiles_, "s3.tile_c0");
      tile_len_ = dev_->alloc_n<int>(max_tiles_, "s3.tile_len");
      tile_label_ = dev_->alloc_n<int>(max_tiles_, "s3.tile_label");
      ntiles_ = dev_->alloc_n<int>(1, "s3.ntiles");
    }
  }

  void compute_S(const int* d_labels, float* d_S, cudaStream_t stream) override {
    const unsigned rblocks = static_cast<unsigned>(ceil_div(n_, BM));
    if (variant_ == 0) {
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

    const size_t ksmem = static_cast<size_t>(k_) * sizeof(int);
    chunk_count_kernel<<<nb_, 256, ksmem, stream>>>(d_labels, n_, k_, bcnt_);
    CUDA_CHECK_LAUNCH();
    plan_kernel<<<1, std::min(k_, 1024), ksmem, stream>>>(
        bcnt_, nb_, k_, counts_, offsets_, tile_c0_, tile_len_, tile_label_, ntiles_);
    CUDA_CHECK_LAUNCH();
    scatter_kernel<<<nb_, 32, ksmem, stream>>>(d_labels, n_, k_, bcnt_, offsets_, perm_);
    CUDA_CHECK_LAUNCH();
    const int64_t gblocks = std::min<int64_t>(ceil_div(n_ * d_, 256), 65535);
    gather_kernel<<<static_cast<unsigned>(gblocks), 256, 0, stream>>>(X_, perm_, n_, d_,
                                                                      Xp_);
    CUDA_CHECK_LAUNCH();
    s3_sorted_kernel<<<rblocks, kThreads, 0, stream>>>(
        X_, Xp_, n_, d_, tile_c0_, tile_len_, tile_label_, ntiles_, counts_, d_S, k_);
    CUDA_CHECK_LAUNCH();
  }

  std::string report_json() const override {
    std::ostringstream o;
    o << "\"s3_variant\": " << variant_ << ", \"s3_tile\": [" << BM << ", " << BN
      << ", " << TM << ", " << TN << "]"
      << ", \"s3_workspace_bytes\": "
      << (variant_ == 1
              ? static_cast<size_t>(n_) * d_ * sizeof(float) +
                    static_cast<size_t>(n_) * sizeof(int) +
                    static_cast<size_t>(nb_) * k_ * sizeof(int) +
                    (2 * static_cast<size_t>(k_) + 3 * max_tiles_ + 1) * sizeof(int)
              : 0);
    return o.str();
  }

 private:
  int variant_;
  int64_t n_ = 0;
  int d_ = 0, k_ = 0;
  const float* X_ = nullptr;
  DeviceBudget* dev_ = nullptr;
  // variant 1 workspace
  int nb_ = 0, max_tiles_ = 0;
  float* Xp_ = nullptr;
  int* perm_ = nullptr;
  int* bcnt_ = nullptr;
  int* counts_ = nullptr;
  int* offsets_ = nullptr;
  int* tile_c0_ = nullptr;
  int* tile_len_ = nullptr;
  int* tile_label_ = nullptr;
  int* ntiles_ = nullptr;
};

}  // namespace

std::unique_ptr<SStrategy> make_s3(const StrategyOptions& o) {
  return std::make_unique<S3Strategy>(o);
}

}  // namespace kkm
