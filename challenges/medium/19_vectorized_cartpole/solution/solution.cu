#include <cuda_runtime.h>

// Gymnasium CartPole-v1 constants, in float32.
constexpr float kGravity = 9.8f;
constexpr float kMassPole = 0.1f;
constexpr float kTotalMass = 1.1f;      // masscart + masspole
constexpr float kLength = 0.5f;         // half the pole's length
constexpr float kPoleMassLength = 0.05f;  // masspole * length
constexpr float kForceMag = 10.0f;
constexpr float kTau = 0.02f;
constexpr float kXThreshold = 2.4f;
constexpr float kThetaThreshold = 0.20943951023931953f;  // 12 * 2 * pi / 360

// One thread simulates one environment. Its whole state is four floats, so it lives in registers:
// the kernel reads each input once, writes each output once, and never touches memory in between.
__global__ void cartpole_step_kernel(float4* __restrict__ state, int* __restrict__ steps,
                                     const int* __restrict__ actions,
                                     const float4* __restrict__ reset_states,
                                     float4* __restrict__ final_state,
                                     float* __restrict__ rewards,
                                     unsigned char* __restrict__ terminated,
                                     unsigned char* __restrict__ truncated, int max_steps, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    // A row of the [N, 4] state is 16 contiguous bytes: one 128-bit load instead of four 32-bit
    // ones (PyTorch allocations are 256-byte aligned, so every row is 16-byte aligned).
    float4 s = state[n];  // (x, x_dot, theta, theta_dot)
    int k = steps[n] + 1;
    float force = actions[n] == 1 ? kForceMag : -kForceMag;

    // The dynamics, exactly as Gymnasium writes them.
    float sintheta, costheta;
    sincosf(s.z, &sintheta, &costheta);
    float temp = (force + kPoleMassLength * s.w * s.w * sintheta) / kTotalMass;
    float thetaacc = (kGravity * sintheta - costheta * temp) /
                     (kLength * (4.0f / 3.0f - kMassPole * costheta * costheta / kTotalMass));
    float xacc = temp - kPoleMassLength * thetaacc * costheta / kTotalMass;

    // Explicit Euler: both positions advance with the OLD velocities.
    float4 next = make_float4(s.x + kTau * s.y, s.y + kTau * xacc, s.z + kTau * s.w,
                              s.w + kTau * thetaacc);

    bool term = fabsf(next.x) > kXThreshold || fabsf(next.z) > kThetaThreshold;
    bool trunc = !term && k >= max_steps;  // terminated wins
    bool done = term || trunc;

    final_state[n] = next;  // what the episode ended on, before any reset
    rewards[n] = 1.0f;
    terminated[n] = term;
    truncated[n] = trunc;

    // Autoreset with selects instead of a per-environment `if (done) reset()` code path. The reset
    // row is only read where the episode ended: the load is predicated on `done`, so the other
    // rows' bytes are never fetched (a 32-byte sector holds two rows, so a few percent of done
    // environments read only a few percent of reset_states).
    float4 out = next;
    if (done) out = reset_states[n];
    state[n] = out;
    steps[n] = done ? 0 : k;
}

// state, steps, actions, reset_states, final_state, rewards, terminated, truncated are device pointers
extern "C" void solve(float* state, int* steps, const int* actions, const float* reset_states,
                      float* final_state, float* rewards, unsigned char* terminated,
                      unsigned char* truncated, int max_steps, int N) {
    int threads = 256;
    cartpole_step_kernel<<<(N + threads - 1) / threads, threads>>>(
        reinterpret_cast<float4*>(state), steps, actions,
        reinterpret_cast<const float4*>(reset_states), reinterpret_cast<float4*>(final_state),
        rewards, terminated, truncated, max_steps, N);
}
