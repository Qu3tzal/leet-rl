#include <cuda_runtime.h>

// One thread per trajectory walks it backwards, carrying just two numbers in registers: V(x_{t+1})
// and the correction A_{t+1} = vs_{t+1} - V(x_{t+1}). Consecutive threads own consecutive
// trajectories, so with time-major storage every load and store is coalesced.
__global__ void vtrace_kernel(const float* __restrict__ behaviour_log_probs,
                              const float* __restrict__ target_log_probs,
                              const float* __restrict__ rewards, const float* __restrict__ values,
                              const float* __restrict__ bootstrap_value,
                              const unsigned char* __restrict__ dones, float* __restrict__ vs,
                              float* __restrict__ pg_advantages, float gamma, float rho_bar,
                              float c_bar, float lam, int T, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float next_value = bootstrap_value[n];  // V(x_{t+1}); V(x_T) is the bootstrap value
    float acc = 0.0f;                       // A_{t+1} = vs_{t+1} - V(x_{t+1}); A_T = 0
    // The loads of step t do not depend on the carry, so unrolling lets the compiler issue
    // several steps' loads before their arithmetic; __restrict__ promises stores cannot alias them.
#pragma unroll 8
    for (int t = T - 1; t >= 0; --t) {
        size_t i = (size_t)t * N + n;
        // Fused importance weights: one exp, two clips, never written to memory.
        float ratio = expf(target_log_probs[i] - behaviour_log_probs[i]);
        float rho = fminf(ratio, rho_bar);
        float c = lam * fminf(ratio, c_bar);
        float discount = dones[i] ? 0.0f : gamma;
        float v = values[i];
        float td = rewards[i] + discount * next_value - v;  // r_t + discount_t V(x_{t+1}) - V(x_t)
        float carry = discount * acc;
        // vs_t - V(x_t) = rho_t td_t + discount_t c_t A_{t+1}
        // pg_t = rho_t (r_t + discount_t vs_{t+1} - V(x_t)) = rho_t (td_t + discount_t A_{t+1})
        acc = rho * td + c * carry;
        vs[i] = v + acc;
        pg_advantages[i] = rho * (td + carry);
        next_value = v;
    }
}

// behaviour_log_probs, target_log_probs, rewards, values, bootstrap_value, dones, vs, pg_advantages are device pointers
extern "C" void solve(const float* behaviour_log_probs, const float* target_log_probs,
                      const float* rewards, const float* values, const float* bootstrap_value,
                      const unsigned char* dones, float* vs, float* pg_advantages, float gamma,
                      float rho_bar, float c_bar, float lam, int T, int N) {
    int threads = 128;
    vtrace_kernel<<<(N + threads - 1) / threads, threads>>>(
        behaviour_log_probs, target_log_probs, rewards, values, bootstrap_value, dones, vs,
        pg_advantages, gamma, rho_bar, c_bar, lam, T, N);
}
