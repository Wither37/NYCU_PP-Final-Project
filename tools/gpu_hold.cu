// gpu_hold: keep a small allocation on the current GPU so nvidia-smi shows
// the card in use while a sweep runs many short kkm processes (between runs
// the card would otherwise look idle). No kernels, no compute: it only sleeps.
//
//   gpu_hold [MiB=256] [max_hours=6]
//
// Exits, freeing everything, when its parent process exits (so it can never
// outlive the batch that started it), on SIGTERM/SIGINT, or after max_hours.
#include <cuda_runtime.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

static volatile std::sig_atomic_t g_stop = 0;
static void on_signal(int) { g_stop = 1; }

int main(int argc, char** argv) {
  const size_t mib = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 256;
  const double max_h = argc > 2 ? std::atof(argv[2]) : 6.0;
  std::signal(SIGTERM, on_signal);
  std::signal(SIGINT, on_signal);
  const pid_t parent = getppid();

  void* p = nullptr;
  if (cudaMalloc(&p, mib << 20) != cudaSuccess || cudaMemset(p, 0, mib << 20) != cudaSuccess) {
    std::fprintf(stderr, "gpu_hold: could not allocate %zu MiB\n", mib);
    return 1;
  }
  std::fprintf(stderr, "gpu_hold: holding %zu MiB (pid %d, parent %d, max %.1f h)\n", mib,
               (int)getpid(), (int)parent, max_h);
  const std::time_t t0 = std::time(nullptr);
  while (!g_stop && getppid() == parent && std::difftime(std::time(nullptr), t0) < max_h * 3600)
    sleep(2);
  cudaFree(p);
  cudaDeviceReset();
  std::fprintf(stderr, "gpu_hold: released\n");
  return 0;
}
