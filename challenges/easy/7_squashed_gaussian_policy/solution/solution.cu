#include <cuda_runtime.h>

#define WARPS_PER_BLOCK 8
#define MAX_D 256
#define LOG_2 0.6931471805599453f
#define HALF_LOG_2PI 0.9189385332046727f

// One warp per row (one state): lane l handles action dimensions l, l + 32, ..., so a warp's
// loads cover 32 consecutive floats of the row (coalesced), and the row sum is a warp shuffle
// reduction, with no shared memory or atomics. Warps then stride over the remaining rows.
__global__ void squashed_gaussian_kernel(const float* __restrict__ mean,
                                         const float* __restrict__ log_std,
                                         const float* __restrict__ noise,
                                         const float* __restrict__ action_scale,
                                         const float* __restrict__ action_bias,
                                         float* __restrict__ actions, float* __restrict__ log_probs,
                                         float log_std_min, float log_std_max, int B, int D) {
    // The per-dimension scale and bias are reused by every row the block visits: stage them in
    // shared memory once.
    __shared__ float s_scale[MAX_D], s_bias[MAX_D];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        s_scale[d] = action_scale[d];
        s_bias[d] = action_bias[d];
    }
    __syncthreads();

    const int lane = threadIdx.x % 32;
    // sum_d (log scale_d + log(2 pi) / 2) is the same for every row. Each lane precomputes its
    // share once and starts every row's accumulator from it, so the warp reduction below adds
    // the constants for free.
    float lane_constant = 0.0f;
    for (int d = lane; d < D; d += 32) lane_constant += logf(s_scale[d]) + HALF_LOG_2PI;

    const int total_warps = gridDim.x * WARPS_PER_BLOCK;
    for (int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / 32; row < B; row += total_warps) {
        const size_t base = (size_t)row * D;
        float acc = -lane_constant;
        for (int d = lane; d < D; d += 32) {
            const float ls = fminf(fmaxf(log_std[base + d], log_std_min), log_std_max);
            const float eps = noise[base + d];
            const float u = fmaf(expf(ls), eps, mean[base + d]);
            // One exponential for both outputs: with e = exp(-2|u|) in (0, 1],
            // tanh(|u|) = (1 - e) / (1 + e) and log(1 - tanh(u)^2) = 2 (log 2 - |u| - log1p(e)).
            // No overflow, and no 1 - tanh^2, which is exactly 0 in float32 once |u| > ~9.
            const float a = fabsf(u);
            const float e = expf(-2.0f * a);
            const float t = (1.0f - e) / (1.0f + e);
            actions[base + d] = fmaf(copysignf(t, u), s_scale[d], s_bias[d]);
            // The Gaussian term uses the noise directly: (u - mean) / std == noise, exactly.
            acc += 2.0f * (a + log1pf(e) - LOG_2) - 0.5f * eps * eps - ls;
        }
        // The row loop is warp-uniform, so all 32 lanes are here for the full-mask shuffles.
        for (int offset = 16; offset > 0; offset /= 2)
            acc += __shfl_xor_sync(0xffffffffu, acc, offset);
        if (lane == 0) log_probs[row] = acc;
    }
}

// mean, log_std, noise, action_scale, action_bias, actions, log_probs are device pointers
extern "C" void solve(const float* mean, const float* log_std, const float* noise,
                      const float* action_scale, const float* action_bias, float* actions,
                      float* log_probs, float log_std_min, float log_std_max, int B, int D) {
    // Enough blocks to fill every SM several times over; each warp then loops over rows, which
    // amortizes the shared-memory setup above. (The attribute query is a cheap host call.)
    static int num_sms = 0;
    if (!num_sms) {
        int device;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
    }
    int blocks = (B + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if (blocks > num_sms * 8) blocks = num_sms * 8;
    squashed_gaussian_kernel<<<blocks, WARPS_PER_BLOCK * 32>>>(mean, log_std, noise, action_scale,
                                                              action_bias, actions, log_probs,
                                                              log_std_min, log_std_max, B, D);
}
