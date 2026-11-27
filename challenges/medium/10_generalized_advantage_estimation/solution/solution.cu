#include <cuda_runtime.h>

// One thread per environment walks the rollout backwards with the advantage in a register.
// Consecutive threads read consecutive environments, so every access is coalesced.
__global__ void gae_kernel(const float* __restrict__ rewards, const float* __restrict__ values,
                           const unsigned char* __restrict__ dones,
                           const float* __restrict__ last_values, float* __restrict__ advantages,
                           float* __restrict__ returns, float gamma, float lam, int T, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float gl = gamma * lam;
    float next_value = last_values[n];
    float gae = 0.0f;
    // Unrolling lets the compiler issue the loads of several steps before their arithmetic:
    // they do not depend on the carried advantage, and __restrict__ promises no aliasing.
#pragma unroll 8
    for (int t = T - 1; t >= 0; --t) {
        size_t i = (size_t)t * N + n;
        float r = rewards[i], v = values[i];
        float m = 1.0f - (float)dones[i];
        gae = r + gamma * m * next_value - v + gl * m * gae;
        advantages[i] = gae;
        returns[i] = gae + v;
        next_value = v;
    }
}

// rewards, values, dones, last_values, advantages, returns are device pointers
extern "C" void solve(const float* rewards, const float* values, const unsigned char* dones,
                      const float* last_values, float* advantages, float* returns, float gamma,
                      float lam, int T, int N) {
    int threads = 64;
    gae_kernel<<<(N + threads - 1) / threads, threads>>>(rewards, values, dones, last_values,
                                                         advantages, returns, gamma, lam, T, N);
}
