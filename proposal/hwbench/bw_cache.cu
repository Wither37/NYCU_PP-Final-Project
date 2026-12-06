// bw_cache.cu -- read bandwidth vs working-set size (the roofline's L2 and
// DRAM roofs). For each size, a float4 grid-stride read kernel sweeps the same
// buffer `reps` times; sizes well below the L2 capacity measure L2 bandwidth,
// sizes far above it measure DRAM read bandwidth. Read bytes only (no writes),
// so the DRAM figure is a read roof, unlike bw_gpu's read+write copy.
// 5 timed trials per size, median printed. Peak allocation 1 GiB.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); \
  exit(1);} } while(0)

__global__ void readKernel(const float4* __restrict__ src, size_t n4, int reps,
                           float* __restrict__ out) {
    float s = 0.f;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (int r = 0; r < reps; ++r)
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
            const float4 v = __ldcg(src + i);  // cache in L2 only, not L1
            s += v.x + v.y + v.z + v.w;
        }
    if (s == 1234.5678f) out[0] = s;  // keep the loads
}

int main(int argc, char** argv) {
    const int trials = (argc > 1) ? atoi(argv[1]) : 5;
    int dev = 0;
    cudaDeviceProp p;
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&p, dev));
    const size_t maxBytes = 1ull << 30;
    float4* src = nullptr;
    float* out = nullptr;
    CK(cudaMalloc(&src, maxBytes));
    CK(cudaMalloc(&out, sizeof(float)));
    CK(cudaMemset(src, 0, maxBytes));
    const int threads = 256;
    const int blocks = p.multiProcessorCount * (p.maxThreadsPerMultiProcessor / threads);
    printf("device %s, L2 %d bytes, %d SMs\n", p.name, p.l2CacheSize, p.multiProcessorCount);
    printf("size_MiB  reps  median_GB/s  min  max\n");

    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    for (size_t bytes = 1ull << 20; bytes <= maxBytes; bytes *= 2) {
        const size_t n4 = bytes / sizeof(float4);
        // About 4 GiB read per trial, so small sizes are not launch-bound.
        const int reps = (int)std::max<size_t>(1, (4ull << 30) / bytes);
        readKernel<<<blocks, threads>>>(src, n4, reps, out);  // warm-up, fills L2
        CK(cudaDeviceSynchronize());
        std::vector<double> gbs;
        for (int t = 0; t < trials; ++t) {
            CK(cudaEventRecord(t0));
            readKernel<<<blocks, threads>>>(src, n4, reps, out);
            CK(cudaEventRecord(t1));
            CK(cudaEventSynchronize(t1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, t0, t1));
            gbs.push_back((double)bytes * reps / (ms * 1e-3) / 1e9);
        }
        std::sort(gbs.begin(), gbs.end());
        printf("%8.0f  %4d  %11.1f  %6.1f  %6.1f\n", bytes / 1048576.0, reps,
               gbs[gbs.size() / 2], gbs.front(), gbs.back());
    }
    CK(cudaFree(src));
    CK(cudaFree(out));
    CK(cudaDeviceReset());
    return 0;
}
