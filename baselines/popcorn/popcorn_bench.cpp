// Popcorn baseline driver: runs the Popcorn library (HicrestLaboratory/Popcorn,
// pinned in build.sh) on exactly the input and initial labels bin/kkm would
// use, and writes a report in kkm's JSON format so scripts/sweep.py,
// collect.py and plot.py treat it as one more strategy. See README.md here.
//
// Popcorn has no memory budget: it allocates whatever the GPU has. To give it
// the same limit as our strategies (0.9 * --budget-gb), the driver first
// allocates a "ballast" block holding everything above that limit, so Popcorn
// sees a smaller GPU. Without ballast (--no-ballast) it uses the whole card.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "data.h"
#include "popcorn_api.hpp"

#ifndef POPCORN_COMMIT
#define POPCORN_COMMIT "unknown"
#endif

namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
// With the ballast in place, free memory below this during the run means
// Popcorn used up its whole budget. On Linux the allocation that would cross
// the limit fails instead; WSL silently oversubscribes into host memory, and
// this is how such a run is still recognized as over budget.
constexpr size_t kExhausted = 32ull << 20;

void usage() {
  std::cerr <<
      R"(usage: popcorn_bench [options]          (options shared with bin/kkm)
  input (one of):
    --synthetic N D       Gaussian blobs, N points in D dims
      --centers C         number of blob centers (default: k)
    --libsvm PATH         libSVM text file (densified)
    --input PATH          KKM1 binary file
  algorithm:
    --strategy NAME       popcorn | popcorn_flash | popcorn_flash_fp16
                          (default popcorn)
    --k K                 clusters                       (default 10)
    --iters I             fixed iteration count          (default 30)
    --seed S              data and initial-label seed    (default 1)
  memory:
    --budget-gb G         nominal GPU budget; 90% usable (default 24)
    --no-ballast          do not limit Popcorn to the budget
  misc:
    --json PATH           write the run report as JSON
)";
}

std::string json_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (static_cast<unsigned char>(c) < 0x20) o += ' ';
    else o += c;
  }
  return o;
}

bool out_of_memory(const std::string& msg) {
  for (const char* key : {"out of memory", "ALLOC_FAILED", "bad_alloc", "out_of_memory"})
    if (msg.find(key) != std::string::npos) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  std::string strategy = "popcorn", libsvm, input, json_path;
  int64_t syn_n = 0;
  int syn_d = 0, centers = 0, k = 10, iters = 30;
  uint64_t seed = 1;
  double budget_gb = 24;
  bool ballast_on = true;
  for (int a = 1; a < argc; ++a) {
    std::string o = argv[a];
    auto need = [&](int cnt) {
      if (a + cnt >= argc) {
        std::cerr << "missing value for " << o << "\n";
        std::exit(1);
      }
    };
    if (o == "--synthetic") { need(2); syn_n = std::stoll(argv[++a]); syn_d = std::stoi(argv[++a]); }
    else if (o == "--centers") { need(1); centers = std::stoi(argv[++a]); }
    else if (o == "--libsvm") { need(1); libsvm = argv[++a]; }
    else if (o == "--input") { need(1); input = argv[++a]; }
    else if (o == "--strategy") { need(1); strategy = argv[++a]; }
    else if (o == "--k") { need(1); k = std::stoi(argv[++a]); }
    else if (o == "--iters") { need(1); iters = std::stoi(argv[++a]); }
    else if (o == "--seed") { need(1); seed = std::stoull(argv[++a]); }
    else if (o == "--budget-gb") { need(1); budget_gb = std::stod(argv[++a]); }
    else if (o == "--no-ballast") { ballast_on = false; }
    else if (o == "--json") { need(1); json_path = argv[++a]; }
    else if (o == "-h" || o == "--help") { usage(); return 0; }
    else { std::cerr << "unknown option " << o << "\n"; usage(); return 1; }
  }

  popcorn::Options opt;
  std::string precision;
  if (strategy == "popcorn") { opt.algorithm = "popcorn"; precision = "fp32"; }
  else if (strategy == "popcorn_flash") { opt.algorithm = "flash"; precision = "tf32"; }
  else if (strategy == "popcorn_flash_fp16") { opt.algorithm = "flash"; opt.fp16 = true; precision = "fp16"; }
  else { std::cerr << "unknown strategy " << strategy << "\n"; usage(); return 1; }
  // Same kernel as kkm: (x.y + 1)^2, the polynomial kernel of the Popcorn paper.
  opt.kernel = "polynomial";
  opt.gamma = 1.0f;
  opt.coef0 = 1.0f;
  opt.degree = 2;
  opt.max_iter = iters;
  opt.check_converged = false;  // fixed iteration count, like kkm

  kkm::Dataset ds;
  try {
    if (syn_n > 0) ds = kkm::make_blobs(syn_n, syn_d, centers > 0 ? centers : k, seed);
    else if (!libsvm.empty()) ds = kkm::load_libsvm(libsvm);
    else if (!input.empty()) ds = kkm::load_binary(input);
    else { usage(); return 1; }
  } catch (const std::exception& e) {
    std::cerr << "input error: " << e.what() << "\n";
    return 1;
  }
  // The same initial labels as kkm (same seed stream), so objectives compare.
  const std::vector<int> init = kkm::initial_labels(ds.n, k, seed ^ 0x5eedull);
  opt.init_labels.assign(init.begin(), init.end());

  std::cout << "dataset " << ds.name << "  n=" << ds.n << " d=" << ds.d << " k=" << k
            << " iters=" << iters << " strategy=" << strategy << " (Popcorn " << POPCORN_COMMIT
            << ")\n";

  const size_t dev_budget = static_cast<size_t>(budget_gb * kGiB);
  const size_t limit = static_cast<size_t>(0.9 * static_cast<double>(dev_budget));
  std::ostringstream js;
  js << std::setprecision(std::numeric_limits<double>::max_digits10);
  js << "{\n  \"dataset\": \"" << json_escape(ds.name) << "\", \"n\": " << ds.n
     << ", \"d\": " << ds.d << ", \"k\": " << k << ", \"iters\": " << iters
     << ", \"seed\": " << seed << ",\n  \"strategy\": \"" << strategy << "\""
     << ", \"budget_bytes\": " << dev_budget << ", \"device_limit\": " << limit
     << ",\n  \"popcorn_commit\": \"" << POPCORN_COMMIT << "\", \"precision\": \"" << precision
     << "\"";

  cudaDeviceProp prop;
  int runtime = 0;
  cudaGetDeviceProperties(&prop, 0);
  cudaRuntimeGetVersion(&runtime);
  cudaFree(nullptr);  // create the context before measuring
  size_t free0 = 0, total = 0;
  cudaMemGetInfo(&free0, &total);

  void* ballast = nullptr;
  size_t ballast_bytes = 0;
  if (ballast_on && free0 > limit) {
    ballast_bytes = free0 - limit;
    if (cudaMalloc(&ballast, ballast_bytes) != cudaSuccess) {
      std::cerr << "error: could not allocate the " << ballast_bytes << " B ballast\n";
      return 2;
    }
  }
  size_t free1 = 0;
  cudaMemGetInfo(&free1, &total);
  // On a shared GPU other processes' memory can leave Popcorn less than the
  // budget; the report keeps device_free_before so such runs can be spotted.
  if (ballast_on && free0 < limit && free0 + (2ull << 30) < total)
    std::fprintf(stderr, "warning: only %.3f GiB free on the GPU, less than the %.3f GiB limit "
                 "(another process holds memory)\n", free0 / kGiB, limit / kGiB);
  const size_t base = total - free1;  // context + ballast
  js << ", \"gpu\": \"" << json_escape(prop.name) << "\", \"cuda_runtime\": " << runtime
     << ",\n  \"ballast_bytes\": " << ballast_bytes << ", \"device_free_before\": " << free1;
  std::printf("gpu %s | CUDA runtime %d.%d | limit %.3f GiB | ballast %.3f GiB | free %.3f GiB\n",
              prop.name, runtime / 1000, runtime % 1000 / 10, limit / kGiB, ballast_bytes / kGiB,
              free1 / kGiB);

  // Peak usage, sampled from a second thread (Popcorn does not report it).
  std::atomic<bool> done{false};
  std::atomic<size_t> peak{base}, min_free{free1};
  std::thread sampler([&] {
    while (!done) {
      size_t f = 0, t = 0;
      if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
        peak = std::max<size_t>(peak, t - f);
        min_free = std::min<size_t>(min_free, f);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  });

  int status = 0;
  std::string error;
  popcorn::Result r;
  const auto t0 = std::chrono::steady_clock::now();
  try {
    r = popcorn::fit(ds.X.data(), static_cast<size_t>(ds.n), static_cast<uint32_t>(ds.d),
                     static_cast<uint32_t>(k), opt);
  } catch (const std::bad_alloc& e) {
    status = 3;
    error = std::string("out of device memory: ") + e.what();
  } catch (const std::exception& e) {
    error = e.what();
    status = out_of_memory(error) ? 3 : 2;
  }
  const double total_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  done = true;
  sampler.join();
  const size_t device_peak = peak - base;
  if (status == 0 && ballast_bytes > 0 && min_free < kExhausted) {
    status = 3;
    error = "device memory exhausted under the budget ballast (the run oversubscribed; "
            "on WSL the driver spills to host memory instead of failing)";
  }

  if (status == 0) {
    const double setup_ms = 1e3 * r.init_seconds, run_ms = 1e3 * r.run_seconds;
    const double iter_mean = r.n_iter ? run_ms / static_cast<double>(r.n_iter) : 0.0;
    std::printf("setup %.2f ms | run %.2f ms = %llu iters, mean %.3f ms | total %.2f ms\n",
                setup_ms, run_ms, static_cast<unsigned long long>(r.n_iter), iter_mean, total_ms);
    std::printf("device peak %.3f GiB of %.3f GiB\n", device_peak / kGiB, limit / kGiB);
    std::printf("objective last %.9g\n", r.score);
    // Popcorn times only the whole run, so there is no per-iteration array:
    // iter_ms_mean is run_ms / iterations, the first iteration included.
    js << ", \"status\": \"ok\""
       << ",\n  \"device_peak\": " << device_peak
       << ",\n  \"setup_ms\": " << setup_ms << ", \"run_ms\": " << run_ms
       << ", \"iter_ms_mean\": " << iter_mean << ", \"total_ms\": " << total_ms
       << ", \"n_iter\": " << r.n_iter
       << ",\n  \"objective\": [" << r.score << "]";
  } else {
    (status == 3 ? std::cout : std::cerr)
        << (status == 3 ? "OVER BUDGET: " : "error: ") << error << "\n";
    js << ", \"status\": \"" << (status == 3 ? "over_budget" : "error") << "\", \"error\": \""
       << json_escape(error) << "\", \"device_peak_seen\": " << device_peak;
  }
  js << "\n}\n";
  if (!json_path.empty()) {
    std::ofstream f(json_path);
    f << js.str();
  }
  if (ballast) cudaFree(ballast);
  return status;
}
