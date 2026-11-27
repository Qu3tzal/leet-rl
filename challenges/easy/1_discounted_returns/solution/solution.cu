#include <cuda_runtime.h>

// Steps loaded ahead into registers: 16 steps x (4 + 1) bytes x 8,192 threads keeps ~650 KB of
// loads in flight, enough to cover DRAM latency at full bandwidth (Little's law).
constexpr int PREFETCH = 16;

// One thread per environment. Thread n walks its rollout from t = T - 1 down to 0 and keeps the
// running return G in a register. The data is time-major ([t * N + n]), so at every step the 32
// threads of a warp touch 32 consecutive floats: one coalesced 128-byte access.
__global__ void discounted_returns_kernel(const float* __restrict__ rewards,
                                          const unsigned char* __restrict__ dones,
                                          const float* __restrict__ bootstrap_values,
                                          float* __restrict__ returns, float gamma, int T, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float G = bootstrap_values[n];  // G_T
    int t = T - 1;

    // The multiply-adds form one dependent chain, but the loads do not depend on G. Issue the
    // loads of PREFETCH steps first, then run their arithmetic: the loads overlap instead of
    // each one waiting ~0.5 us for DRAM. `#pragma unroll` alone is not enough here: nvcc
    // keeps interleaving loads with the previous steps' stores.
    for (; t >= PREFETCH - 1; t -= PREFETCH) {
        float r[PREFETCH];
        unsigned char done[PREFETCH];
#pragma unroll
        for (int k = 0; k < PREFETCH; ++k) {
            size_t i = (size_t)(t - k) * N + n;
            r[k] = rewards[i];
            done[k] = dones[i];
        }
#pragma unroll
        for (int k = 0; k < PREFETCH; ++k) {
            G = r[k] + (done[k] ? 0.0f : gamma) * G;  // an episode end cuts the carry
            returns[(size_t)(t - k) * N + n] = G;
        }
    }
    for (; t >= 0; --t) {  // the first T % PREFETCH steps
        size_t i = (size_t)t * N + n;
        G = rewards[i] + (dones[i] ? 0.0f : gamma) * G;
        returns[i] = G;
    }
}

// rewards, dones, bootstrap_values, returns are device pointers
extern "C" void solve(const float* rewards, const unsigned char* dones,
                      const float* bootstrap_values, float* returns, float gamma, int T, int N) {
    int threads = 64;
    int blocks = (N + threads - 1) / threads;
    discounted_returns_kernel<<<blocks, threads>>>(rewards, dones, bootstrap_values, returns,
                                                   gamma, T, N);
}
