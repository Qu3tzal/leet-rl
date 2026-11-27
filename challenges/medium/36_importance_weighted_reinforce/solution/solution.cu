#include <cuda_runtime.h>

// Softmax statistics of a set of episodes, relative to their largest log-weight m:
// z = sum e, z2 = sum e^2 and a = sum e * G * S, where e = exp(log_w - m) <= 1.
struct Stats {
    float m, z, z2, a;
};

__device__ __forceinline__ Stats empty_stats() { return {-INFINITY, 0.0f, 0.0f, 0.0f}; }

// The online-softmax merge: rescale both sides to the larger max, then add. It is associative,
// so any grouping (per warp, per block, across blocks) gives the same result up to rounding.
__device__ __forceinline__ Stats merge(Stats x, Stats y) {
    float m = fmaxf(x.m, y.m);
    if (m == -INFINITY) return x;  // both empty: exp(-inf - (-inf)) would be NaN
    float sx = expf(x.m - m), sy = expf(y.m - m);
    return {m, x.z * sx + y.z * sy, x.z2 * sx * sx + y.z2 * sy * sy, x.a * sx + y.a * sy};
}

__device__ __forceinline__ Stats shfl_xor(Stats s, int offset) {
    return {__shfl_xor_sync(0xffffffffu, s.m, offset), __shfl_xor_sync(0xffffffffu, s.z, offset),
            __shfl_xor_sync(0xffffffffu, s.z2, offset), __shfl_xor_sync(0xffffffffu, s.a, offset)};
}

constexpr int WARPS = 8;           // warps per block in the row kernel
constexpr int MAX_BLOCKS = 1024;   // row-kernel blocks, one partial Stats each
// Static scratch: no cudaMalloc inside solve (it would cost more than the kernels). The price is
// that two concurrent calls on different streams would share it.
__device__ Stats g_partials[MAX_BLOCKS];

// Phase 1. One warp per episode: the 32 lanes stride along the row, so every load of the warp
// is 128 contiguous bytes, and they stop at the episode's length, so padding is never read.
// The grid is persistent (a fixed number of blocks loops over all rows), and each warp folds
// its episodes into one running Stats with the online-softmax merge.
__global__ void rows_kernel(const float* __restrict__ log_probs,
                            const float* __restrict__ behavior_log_probs,
                            const float* __restrict__ episode_returns,
                            const int* __restrict__ lengths, float* __restrict__ log_w_out, int N,
                            int T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Stats st = empty_stats();
    for (int n = blockIdx.x * WARPS + warp; n < N; n += gridDim.x * WARPS) {
        const float* lp = log_probs + (size_t)n * T;
        const float* mu = behavior_log_probs + (size_t)n * T;
        const int len = lengths[n];
        float log_w = 0.0f, log_lik = 0.0f;
        // Unrolled so that several iterations' loads are in flight before their adds.
#pragma unroll 4
        for (int t = lane; t < len; t += 32) {
            float a = lp[t], b = mu[t];
            log_w += a - b;  // per-step log-ratios: never the product of the ratios
            log_lik += a;
        }
        for (int o = 16; o > 0; o >>= 1) {  // butterfly: every lane ends with the row's sums
            log_w += __shfl_xor_sync(0xffffffffu, log_w, o);
            log_lik += __shfl_xor_sync(0xffffffffu, log_lik, o);
        }
        if (lane == 0) log_w_out[n] = log_w;
        // A single episode is {m = log_w, e = 1}: merge it into the warp's running stats.
        st = merge(st, {log_w, 1.0f, 1.0f, episode_returns[n] * log_lik});
    }
    __shared__ Stats warp_stats[WARPS];
    if (lane == 0) warp_stats[warp] = st;
    __syncthreads();
    if (threadIdx.x == 0) {
        Stats b = warp_stats[0];
        for (int w = 1; w < WARPS; ++w) b = merge(b, warp_stats[w]);
        g_partials[blockIdx.x] = b;
    }
}

// Phase 2. Every block merges all the partials (at most MAX_BLOCKS x 16 bytes, served from L2),
// then normalizes its slice of the weights in place. Block 0 also writes ess and loss.
__global__ void normalize_kernel(int P, float* __restrict__ weights, float* __restrict__ ess,
                                 float* __restrict__ loss, int N) {
    Stats st = empty_stats();
    for (int p = threadIdx.x; p < P; p += blockDim.x) st = merge(st, g_partials[p]);
    for (int o = 16; o > 0; o >>= 1) st = merge(st, shfl_xor(st, o));
    __shared__ Stats warp_stats[32];
    __shared__ Stats total;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_stats[warp] = st;
    __syncthreads();
    if (threadIdx.x == 0) {
        Stats b = warp_stats[0];
        for (int w = 1; w < (int)(blockDim.x >> 5); ++w) b = merge(b, warp_stats[w]);
        total = b;
    }
    __syncthreads();
    const Stats g = total;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) weights[n] = expf(weights[n] - g.m) / g.z;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ess[0] = g.z * g.z / g.z2;  // 1 / sum w^2 with w = e / z
        loss[0] = -g.a / g.z;       // -sum w G S
    }
}

// log_probs, behavior_log_probs, episode_returns, lengths, weights, ess, loss are device pointers
extern "C" void solve(const float* log_probs, const float* behavior_log_probs,
                      const float* episode_returns, const int* lengths, float* weights,
                      float* ess, float* loss, int N, int T) {
    int blocks = (N + WARPS - 1) / WARPS;
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    // `weights` holds the log-weights between the two kernels.
    rows_kernel<<<blocks, WARPS * 32>>>(log_probs, behavior_log_probs, episode_returns, lengths,
                                        weights, N, T);
    const int threads = 256;
    normalize_kernel<<<(N + threads - 1) / threads, threads>>>(blocks, weights, ess, loss, N);
}
