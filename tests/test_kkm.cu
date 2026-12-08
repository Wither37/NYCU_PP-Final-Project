// Correctness tests. GPU strategies are checked against the CPU reference on
// small inputs that exercise uneven tiles, diagonal tiles, k = 1, k too large
// for the shared accumulator, empty clusters and ties.
//
//   ./bin/test_kkm          all tests (needs a GPU)
//   ./bin/test_kkm --cpu    CPU-only tests
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "assign.h"
#include "budget.h"
#include "common.h"
#include "cpu_ref.h"
#include "data.h"
#include "driver.h"
#include "strategy.h"

using namespace kkm;

namespace {

int g_failed = 0, g_checks = 0;

#define EXPECT(cond, ...)                                       \
  do {                                                          \
    ++g_checks;                                                 \
    if (!(cond)) {                                              \
      ++g_failed;                                               \
      std::printf("  FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
      std::printf(__VA_ARGS__);                                 \
      std::printf("\n");                                        \
    }                                                           \
  } while (0)

constexpr size_t kBigBudget = size_t(8) << 30;
constexpr size_t kHostBudget = size_t(4) << 30;

// Max error of S against the reference, relative to each row's total
// (all K entries are >= 0 for this kernel, so the row total bounds |S[i][j]|).
double s_error(const std::vector<float>& S, const std::vector<double>& ref,
               int64_t n, int k) {
  double worst = 0;
  for (int64_t i = 0; i < n; ++i) {
    double tot = 0;
    for (int j = 0; j < k; ++j) tot += std::fabs(ref[i * k + j]);
    for (int j = 0; j < k; ++j) {
      double e = std::fabs(S[i * k + j] - ref[i * k + j]) / std::max(tot, 1e-30);
      if (!(e <= worst)) worst = e;  // also catches NaN (the poison value)
    }
  }
  return worst;
}

void test_tiles() {
  std::puts("tiles: upper-triangular tiling covers each block pair once");
  for (int64_t n : {1, 63, 64, 1000, 4097}) {
    for (int T : {64, 256, 4096}) {
      auto tiles = upper_tiles(n, T);
      size_t elems = 0, diag = 0;
      for (auto& t : tiles) {
        EXPECT(t.I <= t.J, "tile (%d,%d)", t.I, t.J);
        EXPECT(t.R > 0 && t.C > 0 && t.r0 + t.R <= n && t.c0 + t.C <= n,
               "n=%lld T=%d bad bounds", (long long)n, T);
        elems += t.elems();
        if (t.I == t.J) diag += t.elems();
      }
      // Off-diagonal tiles count twice, diagonal once: total must be n^2.
      EXPECT(2 * (elems - diag) + diag == static_cast<size_t>(n * n),
             "n=%lld T=%d coverage", (long long)n, T);
    }
  }
}

void test_cpu_reference() {
  std::puts("cpu: stored-K S equals on-the-fly S");
  Dataset ds = make_blobs(300, 7, 4, 11);
  const int k = 5;
  auto labels = initial_labels(ds.n, k, 3);
  CpuKKMeans cpu(ds, k, kHostBudget);
  cpu.build_K();
  std::vector<double> a(ds.n * k), b(ds.n * k);
  cpu.compute_S(labels.data(), a.data());
  cpu_compute_S_direct(ds, labels.data(), k, b.data());
  std::vector<float> af(a.begin(), a.end());
  double e = s_error(af, b, ds.n, k);
  EXPECT(e < 1e-6, "rel err %.3g", e);
}

// Hand-made S where clusters 1 and 2 tie exactly and cluster 0 is empty but
// would win if it were not excluded.
struct TieCase {
  int64_t n = 4;
  int k = 4;
  std::vector<int> old_labels{1, 2, 1, 2};
  std::vector<double> S, diag{1, 1, 1, 1};
  TieCase() {
    S.assign(n * k, 0.0);
    for (int64_t i = 0; i < n; ++i) {
      S[i * k + 0] = 100;  // empty cluster, huge similarity
      S[i * k + 1] = 5;
      S[i * k + 2] = 5;
      S[i * k + 3] = 0;    // empty
    }
  }
};

void test_cpu_assign_rules() {
  std::puts("cpu: ties go to the smallest j, empty clusters are excluded");
  TieCase tc;
  std::vector<int> out(tc.n);
  IterStats st = cpu_assign(tc.S.data(), tc.diag.data(), tc.old_labels.data(),
                            out.data(), tc.n, tc.k);
  for (int64_t i = 0; i < tc.n; ++i) EXPECT(out[i] == 1, "point %lld -> %d", (long long)i, out[i]);
  EXPECT(st.nonempty == 2, "nonempty %d", st.nonempty);
  EXPECT(st.changed == 2, "changed %lld", (long long)st.changed);
}

void test_gpu_assign() {
  std::puts("gpu: assignment module matches cpu_assign");
  // Same tie case on the GPU.
  {
    TieCase tc;
    DeviceBudget dev(kBigBudget);
    GpuAssign ga(tc.n, tc.k, dev);
    std::vector<float> Sf(tc.S.begin(), tc.S.end()), df(tc.diag.begin(), tc.diag.end());
    float* S = dev.alloc_n<float>(Sf.size(), "S");
    float* diag = dev.alloc_n<float>(tc.n, "diag");
    int* lo = dev.alloc_n<int>(tc.n, "lo");
    int* ln = dev.alloc_n<int>(tc.n, "ln");
    CUDA_CHECK(cudaMemcpy(S, Sf.data(), Sf.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(diag, df.data(), tc.n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(lo, tc.old_labels.data(), tc.n * 4, cudaMemcpyHostToDevice));
    IterStats st = ga.run(S, diag, lo, ln, 0);
    std::vector<int> out(tc.n);
    CUDA_CHECK(cudaMemcpy(out.data(), ln, tc.n * 4, cudaMemcpyDeviceToHost));
    for (int64_t i = 0; i < tc.n; ++i) EXPECT(out[i] == 1, "point %lld -> %d", (long long)i, out[i]);
    EXPECT(st.nonempty == 2, "nonempty %d", st.nonempty);
    EXPECT(st.changed == 2, "changed %lld", (long long)st.changed);
    for (void* p : {(void*)S, (void*)diag, (void*)lo, (void*)ln}) dev.free(p);
  }
  // Random case: identical fp32 inputs to both sides, labels must agree.
  {
    Dataset ds = make_blobs(5000, 6, 8, 21);
    const int k = 8;
    auto labels = initial_labels(ds.n, k, 5);
    std::vector<double> Sd(ds.n * k);
    cpu_compute_S_direct(ds, labels.data(), k, Sd.data());
    std::vector<float> Sf(Sd.begin(), Sd.end());
    std::vector<double> Sr(Sf.begin(), Sf.end());  // what the GPU sees
    std::vector<double> diag = cpu_diag(ds);
    std::vector<float> df(diag.begin(), diag.end());
    std::vector<double> dr(df.begin(), df.end());
    std::vector<int> cpu_out(ds.n);
    IterStats cs = cpu_assign(Sr.data(), dr.data(), labels.data(), cpu_out.data(), ds.n, k);

    DeviceBudget dev(kBigBudget);
    GpuAssign ga(ds.n, k, dev);
    float* S = dev.alloc_n<float>(Sf.size(), "S");
    float* dg = dev.alloc_n<float>(ds.n, "diag");
    int* lo = dev.alloc_n<int>(ds.n, "lo");
    int* ln = dev.alloc_n<int>(ds.n, "ln");
    CUDA_CHECK(cudaMemcpy(S, Sf.data(), Sf.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg, df.data(), ds.n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(lo, labels.data(), ds.n * 4, cudaMemcpyHostToDevice));
    IterStats gs = ga.run(S, dg, lo, ln, 0);
    std::vector<int> gpu_out(ds.n);
    CUDA_CHECK(cudaMemcpy(gpu_out.data(), ln, ds.n * 4, cudaMemcpyDeviceToHost));
    int64_t diff = 0;
    for (int64_t i = 0; i < ds.n; ++i) diff += (gpu_out[i] != cpu_out[i]);
    EXPECT(diff == 0, "%lld labels differ", (long long)diff);
    EXPECT(gs.changed == cs.changed, "changed %lld vs %lld", (long long)gs.changed,
           (long long)cs.changed);
    double rel = std::fabs(gs.objective - cs.objective) / std::fabs(cs.objective);
    EXPECT(rel < 1e-9, "objective rel diff %.3g", rel);
    for (void* p : {(void*)S, (void*)dg, (void*)lo, (void*)ln}) dev.free(p);
  }
}

// Every GPU strategy under test. S3 variants: s3a atomic (v0), s3s sorted
// on the 64x64 core (v1), s3 sorted on the 128x128 core (v2), and
// s3p3 = v2 forced to 3 column pieces, so the partial-sum path and pieces
// that get no tiles at all are exercised even at small n. s3l2 = v3 (default; L2-aware
// block order, auto P; zero-pads X when d % 4 != 0), s3l2p3 = v3 forced to 3
// pieces (odd P, so the 1-D row/piece decomposition is not a power of two).
struct Strat {
  const char* label;
  const char* name;
  int s3_variant;
  int s3_split;
};
const Strat kStrats[] = {
    {"inmem", "inmem", 2, 0}, {"s1", "s1", 2, 0},  {"s2", "s2", 2, 0},
    {"s3a", "s3", 0, 0},      {"s3s", "s3", 1, 0}, {"s3", "s3", 2, 0},
    {"s3p3", "s3", 2, 3},     {"s3l2", "s3", 3, 0}, {"s3l2p3", "s3", 3, 3},
};

struct SCase {
  int64_t n;
  int d, k, tile, nbuf;
  const char* what;
  std::vector<int> only;  // if nonempty, labels restricted to these clusters
};

void test_gpu_S() {
  std::puts("gpu: S from every strategy matches the CPU reference");
  const std::vector<SCase> cases = {
      {1000, 8, 7, 256, 3, "uneven last tile (232)", {}},
      {513, 3, 1, 128, 3, "k = 1", {}},
      {777, 50, 10, 200, 3, "d = 50, tile not a multiple of 64", {}},
      {300, 16, 20, 512, 3, "single tile larger than n", {}},
      {1100, 5, 400, 256, 3, "k = 400: accum_cols global fallback", {}},
      {640, 4, 12, 128, 3, "empty clusters", {0, 3, 5, 11}},
      {1000, 8, 7, 128, 1, "s2 with one buffer", {}},
      {1000, 8, 7, 128, 2, "s2 with two buffers", {}},
      // S3-specific: tile lists, padding and the sort.
      {65, 7, 3, 128, 3, "n = BM + 1", {}},
      {500, 1, 5, 128, 3, "d = 1", {}},
      {300, 3072, 6, 128, 3, "d = 3072", {}},
      {500, 6, 300, 128, 3, "k > n / BN: every cluster tile is partial", {}},
      {2000, 8, 1024, 512, 3, "k = 1024 = kMaxK", {}},
      {700, 9, 5, 128, 3, "all points in one cluster", {2}},
      {3000, 5, 4, 512, 3, "skewed cluster sizes", {0, 0, 0, 0, 0, 0, 0, 0, 1, 3}},
      {5000, 33, 10, 1024, 3, "spans several sort chunks", {}},
      {1500, 12, 6, 512, 3, "d % 4 == 0: float4 loads", {}},
      {1500, 13, 6, 512, 3, "d % 4 != 0, d > 8: scalar loads, 2 slabs", {}},
      {4100, 64, 3, 1024, 3, "n % 128 = 4, d = 64", {}},
      {4100, 1024, 10, 1024, 3, "d = 1024, s3 v2/v3 split into P > 1 pieces", {}},
  };
  for (const auto& c : cases) {
    Dataset ds = make_blobs(c.n, c.d, 5, 100 + c.n);
    std::vector<int> labels = initial_labels(ds.n, c.k, 7);
    if (!c.only.empty())
      for (auto& v : labels) v = c.only[v % c.only.size()];
    std::vector<double> ref(ds.n * c.k);
    cpu_compute_S_direct(ds, labels.data(), c.k, ref.data());
    for (const Strat& st : kStrats) {
      const char* strat = st.label;
      StrategyOptions so;
      so.tile = c.tile;
      so.nbuf = c.nbuf;
      so.s3_variant = st.s3_variant;
      so.s3_split = st.s3_split;
      auto S = gpu_compute_S_once(ds, labels, c.k, st.name, so, kBigBudget, kHostBudget);
      double e = s_error(S, ref, ds.n, c.k);
      std::printf("  %-6s n=%-5lld d=%-3d k=%-4d T=%-4d nbuf=%d  err %.2e  (%s)\n", strat,
                  (long long)c.n, c.d, c.k, c.tile, c.nbuf, e, c.what);
      EXPECT(e < 5e-6, "%s: %s rel err %.3g", strat, c.what, e);
    }
  }
}

void test_init_skew() {
  std::puts("cpu: initial labels, uniform and Zipf-skewed (--init-skew)");
  const int64_t n = 200000;
  for (int k : {1, 10, 100}) {
    // skew 0 is the original rule, bit for bit.
    auto u = initial_labels(n, k, 77);
    auto u0 = initial_labels(n, k, 77, 0.0);
    bool same = u == u0;
    for (int64_t i = 0; i < n && same; ++i)
      same = u[i] == static_cast<int>(splitmix64(77 + static_cast<uint64_t>(i)) % k);
    EXPECT(same, "k=%d: skew 0 differs from splitmix64 mod k", k);
    for (double s : {1.0, 1.5}) {
      auto a = initial_labels(n, k, 77, s), b = initial_labels(n, k, 77, s);
      EXPECT(a == b, "k=%d s=%g: not deterministic", k, s);
      std::vector<int64_t> cnt(k, 0);
      bool in_range = true;
      for (int l : a) {
        in_range = in_range && l >= 0 && l < k;
        if (l >= 0 && l < k) ++cnt[l];
      }
      EXPECT(in_range, "k=%d s=%g: label out of range", k, s);
      double z = 0;
      for (int j = 0; j < k; ++j) z += std::pow(j + 1.0, -s);
      // Each count within 5 binomial standard deviations (+1) of n p_j.
      int bad = -1;
      for (int j = 0; j < k && bad < 0; ++j) {
        double p = std::pow(j + 1.0, -s) / z, sd = std::sqrt(n * p * (1 - p));
        if (std::fabs(cnt[j] - n * p) > 5 * sd + 1) bad = j;
      }
      EXPECT(bad < 0, "k=%d s=%g: cluster %d has %lld, expected %.0f", k, s, bad,
             bad < 0 ? 0LL : (long long)cnt[bad],
             bad < 0 ? 0.0 : n * std::pow(bad + 1.0, -s) / z);
    }
  }
}

void test_gpu_full_run() {
  std::puts("gpu: 30-iteration runs agree with the CPU reference");
  Dataset ds = make_blobs(3000, 10, 10, 42, 1.0f, 0.4f);
  const int k = 10, iters = 30;
  auto init = initial_labels(ds.n, k, 9);
  CpuRunResult ref = cpu_run(ds, k, iters, init, kHostBudget);
  for (const Strat& st : kStrats) {
    const char* strat = st.label;
    GpuRunOptions o;
    o.strategy = st.name;
    o.sopts.s3_variant = st.s3_variant;
    o.sopts.s3_split = st.s3_split;
    o.k = k;
    o.iters = iters;
    o.device_budget = kBigBudget;
    o.host_budget = kHostBudget;
    o.sopts.tile = 512;
    GpuRunResult r = gpu_run(ds, init, o);
    int64_t agree = 0;
    for (int64_t i = 0; i < ds.n; ++i) agree += (r.labels[i] == ref.labels[i]);
    double a = double(agree) / ds.n;
    double rel = std::fabs(r.iters.back().objective - ref.iters.back().objective) /
                 std::fabs(ref.iters.back().objective);
    int first_changed_diff = static_cast<int>(r.iters[0].changed - ref.iters[0].changed);
    std::printf("  %-6s agreement %.5f  objective rel diff %.2e  iter-1 changed %lld vs %lld\n",
                strat, a, rel, (long long)r.iters[0].changed, (long long)ref.iters[0].changed);
    EXPECT(a >= 0.999, "%s agreement %.5f", strat, a);
    EXPECT(rel < 1e-5, "%s objective rel %.3g", strat, rel);
    EXPECT(std::abs(first_changed_diff) <= 1, "%s first-iteration changes differ", strat);
  }
}

void test_gpu_record_sizes() {
  std::puts("gpu: recorded cluster sizes equal the CPU reference's (skewed start)");
  Dataset ds = make_blobs(3000, 10, 10, 42, 1.0f, 0.4f);
  const int k = 10, iters = 5;
  auto init = initial_labels(ds.n, k, 9, 1.5);
  CpuRunResult ref = cpu_run(ds, k, iters, init, kHostBudget);
  for (const char* name : {"inmem", "s3"}) {
    GpuRunOptions o;
    o.strategy = name;
    o.k = k;
    o.iters = iters;
    o.device_budget = kBigBudget;
    o.host_budget = kHostBudget;
    o.record_sizes = true;
    GpuRunResult r = gpu_run(ds, init, o);
    bool ok = r.iters.size() == ref.iters.size();
    for (size_t t = 0; ok && t < r.iters.size(); ++t) {
      int64_t sum = 0;
      for (int64_t c : r.iters[t].sizes) sum += c;
      ok = r.iters[t].sizes == ref.iters[t].sizes && sum == ds.n;
    }
    EXPECT(ok, "%s: GPU cluster sizes differ from the CPU's", name);
    o.record_sizes = false;
    GpuRunResult r2 = gpu_run(ds, init, o);
    EXPECT(r2.iters[0].sizes.empty(), "%s: sizes recorded although off", name);
    o.record_sizes = true;
    o.freeze_labels = true;
    GpuRunResult r3 = gpu_run(ds, init, o);
    bool frozen = true;
    for (const IterStats& s : r3.iters) frozen = frozen && s.sizes == ref.iters[0].sizes;
    EXPECT(frozen, "%s: frozen labels changed the cluster sizes", name);
  }
}

void test_s3_deterministic() {
  std::puts("gpu: s3 (sorted variants) gives bitwise identical S on repeated runs");
  Dataset ds = make_blobs(6000, 20, 8, 5);
  auto labels = initial_labels(ds.n, 8, 3);
  for (int v : {1, 2, 3}) {
    for (int P : {0, 3, 4}) {
      if (v == 1 && P) continue;
      StrategyOptions so;
      so.s3_variant = v;
      so.s3_split = P;
      auto a = gpu_compute_S_once(ds, labels, 8, "s3", so, kBigBudget, kHostBudget);
      for (int rep = 0; rep < 3; ++rep) {
        auto b = gpu_compute_S_once(ds, labels, 8, "s3", so, kBigBudget, kHostBudget);
        EXPECT(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
               "variant %d split %d: rep %d differs", v, P, rep);
      }
    }
  }
}

// v3 differs from v2 only in block order and, for d % 4 != 0, in zero-padding
// X to a multiple of 4. With the same P both do the same arithmetic in the
// same order (v2's scalar path already loads zeros past d), so S must be
// bitwise identical. Covers padding (d = 5, 21, 50) and no padding (d = 32).
void test_s3_v3_matches_v2() {
  std::puts("gpu: s3 v3 (padded, L2 order) gives the same S bits as v2 at equal P");
  for (int d : {5, 21, 32, 50}) {
    Dataset ds = make_blobs(3000, d, 6, 11 + d);
    auto labels = initial_labels(ds.n, 6, 5);
    for (int P : {1, 3}) {
      StrategyOptions so;
      so.s3_split = P;
      so.s3_variant = 2;
      auto a = gpu_compute_S_once(ds, labels, 6, "s3", so, kBigBudget, kHostBudget);
      so.s3_variant = 3;
      auto b = gpu_compute_S_once(ds, labels, 6, "s3", so, kBigBudget, kHostBudget);
      EXPECT(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
             "d %d split %d: v3 S differs from v2", d, P);
    }
  }
}

void test_budget() {
  std::puts("budget: over-budget configurations are rejected, not crashed");
  Dataset ds = make_blobs(4000, 4, 4, 1);
  auto init = initial_labels(ds.n, 4, 1);
  GpuRunOptions o;
  o.k = 4;
  o.iters = 1;
  o.host_budget = kHostBudget;
  // inmem needs 4 * 4000^2 B = 61 MiB for K; give it 40 MiB nominal.
  o.strategy = "inmem";
  o.device_budget = size_t(40) << 20;
  bool threw = false;
  try { gpu_run(ds, init, o); } catch (const BudgetError&) { threw = true; }
  EXPECT(threw, "inmem should exceed a 40 MiB budget");
  // s2 at the same device budget fits (tile buffers only) ...
  o.strategy = "s2";
  o.sopts.tile = 1024;
  threw = false;
  try { gpu_run(ds, init, o); } catch (const BudgetError&) { threw = true; }
  EXPECT(!threw, "s2 should fit a 40 MiB device budget");
  // ... but not a 16 MiB host budget (needs ~ 2 * 61 MiB / 2 + diagonal).
  o.host_budget = size_t(16) << 20;
  threw = false;
  try { gpu_run(ds, init, o); } catch (const BudgetError&) { threw = true; }
  EXPECT(threw, "s2 should exceed a 16 MiB host budget");
  // s3 holds no K at all: X, S, labels and O(n) workspace fit in 4 MiB.
  o.strategy = "s3";
  o.device_budget = size_t(4) << 20;
  threw = false;
  try { gpu_run(ds, init, o); } catch (const BudgetError&) { threw = true; }
  EXPECT(!threw, "s3 should fit a 4 MiB device budget");

  // s2 must reject an over-budget host configuration before pinning anything
  // (pinning hundreds of GiB on a shared host just to fail is the bug this
  // guards against). Small chunks force the many-chunk path.
  {
    DeviceBudget dev(kBigBudget);
    HostBudget host(size_t(16) << 20);  // the triangle needs ~ 30 MiB
    float* d_X = dev.alloc_n<float>(ds.X.size(), "X");
    CUDA_CHECK(cudaMemcpy(d_X, ds.X.data(), ds.X.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    StrategyOptions so;
    so.tile = 256;
    so.s2_chunk_bytes = size_t(1) << 20;
    auto st = make_strategy("s2", so);
    StrategyContext ctx{ds.n, ds.d, 4, d_X, &dev, &host};
    threw = false;
    try { st->setup(ctx); } catch (const BudgetError&) { threw = true; }
    EXPECT(threw, "s2 should exceed a 16 MiB host budget");
    EXPECT(host.peak() == 0, "s2 pinned %zu bytes before failing", host.peak());
    st.reset();
    dev.free(d_X);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool cpu_only = argc > 1 && std::strcmp(argv[1], "--cpu") == 0;
  test_tiles();
  test_cpu_reference();
  test_cpu_assign_rules();
  test_init_skew();
  if (!cpu_only) {
    test_gpu_assign();
    test_gpu_S();
    test_gpu_full_run();
    test_gpu_record_sizes();
    test_s3_deterministic();
    test_s3_v3_matches_v2();
    test_budget();
  }
  std::printf("\n%d checks, %d failed\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}
