// fma.cu -- attainable FP32 FMA throughput (the roofline's compute roof).
// Every thread runs 8 independent fmaf chains (enough ILP with a full SM to
// cover the FMA latency), no memory traffic inside the loop. Counts 2 flops
// per fmaf. 5 timed trials after a warm-up, one line each, then the median.
// The clock is whatever the GPU boosts to under this load; nvidia-smi's SM
// clock during the run is printed by run.sh for the record.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s at %s:%d\n",cudaGetErrorString(e),__FILE__,__LINE__); \
  exit(1);} } while(0)

constexpr int kChains = 8;
constexpr int kUnroll = 16;

__global__ void fmaKernel(float* __restrict__ out, int iters, float a, float b) {
    float x[kChains];
#pragma unroll
    for (int c = 0; c < kChains; ++c) x[c] = 1e-3f * (threadIdx.x + c);
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u)
#pragma unroll
            for (int c = 0; c < kChains; ++c) x[c] = fmaf(x[c], a, b);
    }
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < kChains; ++c) s += x[c];
    // Practically never true; keeps the compiler from removing the loop.
    if (s == 1234.5678f) out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

int main(int argc, char** argv) {
    const int trials = (argc > 1) ? atoi(argv[1]) : 5;
    int dev = 0;
    cudaDeviceProp p;
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&p, dev));
    const int threads = 256;
    const int blocks = p.multiProcessorCount * (p.maxThreadsPerMultiProcessor / threads);
    const int iters = 1 << 16;  // x kUnroll x kChains fmaf per thread
    float* out = nullptr;
    CK(cudaMalloc(&out, sizeof(float) * blocks * threads));

    // a, b keep x bounded and normal: x -> a x + b converges to b / (1 - a).
    const float a = 0.999f, b = 1e-3f;
    const double flops = 2.0 * kChains * kUnroll * (double)iters * blocks * threads;
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    fmaKernel<<<blocks, threads>>>(out, iters, a, b);  // warm-up (clocks up)
    CK(cudaDeviceSynchronize());

    printf("device %s, %d SMs, %d blocks x %d threads, %.3g flops per trial\n", p.name,
           p.multiProcessorCount, blocks, threads, flops);
    std::vector<double> tf;
    for (int t = 0; t < trials; ++t) {
        CK(cudaEventRecord(t0));
        fmaKernel<<<blocks, threads>>>(out, iters, a, b);
        CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        tf.push_back(flops / (ms * 1e-3) / 1e12);
        printf("trial %d: %.3f ms  %.3f TFLOP/s\n", t, ms, tf.back());
    }
    std::sort(tf.begin(), tf.end());
    printf("F_fma median %.3f TFLOP/s (min %.3f, max %.3f)\n", tf[tf.size() / 2], tf.front(),
           tf.back());
    CK(cudaFree(out));
    CK(cudaDeviceReset());
    return 0;
}
