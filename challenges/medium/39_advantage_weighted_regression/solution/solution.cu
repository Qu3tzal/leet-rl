#include <cuda_runtime.h>
#include <math.h>

#define THREADS 256
// 1,024 blocks of 256 threads fill the GPU several times over. Larger batches loop (a 1M batch
// gives each thread 4 rows), which also keeps the per-block partials few.
#define MAX_BLOCKS 1024
#define HALF_LOG_2PI 0.91893853320467274f

// A partial batch softmax over some rows: their max m, s = sum exp(x - m) and
// t = sum exp(x - m) * log_prob. In mode 0 (AWR) m stays 0, so s is unused and t is a plain
// sum of w * log_prob: the same merge code then just adds.
struct Partial {
    float m, s, t;
};

// Scratch in global memory, allocated once with the module: no cudaMalloc per call.
__device__ Partial g_partials[MAX_BLOCKS];
__device__ float g_shift, g_scale;

// Merging two partials rescales both to the larger max (the online-softmax trick). The merge is
// associative, so threads, warps and blocks can combine in any tree order.
__device__ __forceinline__ Partial merge(Partial a, Partial b) {
    float m = fmaxf(a.m, b.m);
    if (m == -INFINITY) return a;  // both empty: avoid exp(-inf - (-inf)) = NaN
    float ca = expf(a.m - m), cb = expf(b.m - m);
    return {m, a.s * ca + b.s * cb, a.t * ca + b.t * cb};
}

__device__ Partial warp_merge(Partial p) {
    for (int off = 16; off > 0; off >>= 1) {
        Partial o = {__shfl_down_sync(0xffffffffu, p.m, off),
                     __shfl_down_sync(0xffffffffu, p.s, off),
                     __shfl_down_sync(0xffffffffu, p.t, off)};
        p = merge(p, o);
    }
    return p;
}

// The block's merged partial, valid in thread 0.
__device__ Partial block_merge(Partial p) {
    __shared__ Partial warp_parts[32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    p = warp_merge(p);
    if (lane == 0) warp_parts[warp] = p;
    __syncthreads();
    if (warp == 0) {
        p = lane < blockDim.x / 32 ? warp_parts[lane] : Partial{-INFINITY, 0.0f, 0.0f};
        p = warp_merge(p);
    }
    return p;
}

// Pass 1: one thread per row (grid-stride loop), reading every input exactly once.
__global__ void rows_kernel(const float* __restrict__ mean, const float* __restrict__ log_std,
                            const float* __restrict__ actions, const float* __restrict__ returns,
                            const float* __restrict__ values, const float* __restrict__ q_data,
                            const float* __restrict__ q_pi, float* __restrict__ weights,
                            float beta, float log_max_weight, int mode, int B, int D, int M) {
    Partial p = {mode == 0 ? 0.0f : -INFINITY, 0.0f, 0.0f};
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < B; b += gridDim.x * blockDim.x) {
        // Gaussian log-likelihood of the row. The thread reads its D floats one by one; the
        // 32 rows of a warp are contiguous, so the first d fetches their cache lines and the
        // next ones hit L1 (vectorized float4 loads measured no faster).
        const size_t r = (size_t)b * D;
        float lp = -D * HALF_LOG_2PI;
        for (int d = 0; d < D; ++d) {
            float ls = log_std[r + d];
            float z = (actions[r + d] - mean[r + d]) * expf(-ls);
            lp -= 0.5f * z * z + ls;
        }
        if (mode == 0) {
            // AWR: clip the exponent at log(max_weight), so exp cannot overflow.
            float w = expf(fminf((returns[b] - values[b]) / beta, log_max_weight));
            weights[b] = w;
            p.t += w * lp;
        } else {
            const float* q = q_pi + (size_t)b * M;
            float v = 0.0f;
            for (int j = 0; j < M; ++j) v += q[j];
            float x = (q_data[b] - v / M) / beta;
            weights[b] = x;  // the logit; rescale_kernel turns it into a weight in place
            // Online softmax update with one exp per row: either the new value becomes the
            // running max (rescale the sums down to it) or it is added below the max.
            if (x > p.m) {
                float c = expf(p.m - x);
                p.s = p.s * c + 1.0f;
                p.t = p.t * c + lp;
                p.m = x;
            } else {
                float e = expf(x - p.m);
                p.s += e;
                p.t += e * lp;
            }
        }
    }
    p = block_merge(p);
    if (threadIdx.x == 0) g_partials[blockIdx.x] = p;
}

// One block merges the per-block partials into the loss and the softmax normalization.
__global__ void combine_kernel(float* __restrict__ loss, int n_parts, int mode, int B) {
    Partial p = {mode == 0 ? 0.0f : -INFINITY, 0.0f, 0.0f};
    for (int i = threadIdx.x; i < n_parts; i += blockDim.x) p = merge(p, g_partials[i]);
    p = block_merge(p);
    if (threadIdx.x == 0) {
        if (mode == 0) {
            loss[0] = -p.t / B;
        } else {
            // With w_b = B exp(x_b - m) / s: -(1/B) sum_b w_b lp_b = -t / s.
            loss[0] = -p.t / p.s;
            g_shift = p.m;
            g_scale = B / p.s;
        }
    }
}

// Pass 2 (AWAC only): logits -> weights, 4 bytes read and written per row.
__global__ void rescale_kernel(float* __restrict__ weights, int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) weights[b] = expf(weights[b] - g_shift) * g_scale;
}

// mean, log_std, actions, returns, values, q_data, q_pi, weights, loss are device pointers
extern "C" void solve(const float* mean, const float* log_std, const float* actions,
                      const float* returns, const float* values, const float* q_data,
                      const float* q_pi, float* weights, float* loss, float beta, float max_weight,
                      int mode, int B, int D, int M) {
    int blocks = (B + THREADS - 1) / THREADS;
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    rows_kernel<<<blocks, THREADS>>>(mean, log_std, actions, returns, values, q_data, q_pi,
                                     weights, beta, logf(max_weight), mode, B, D, M);
    combine_kernel<<<1, 1024>>>(loss, blocks, mode, B);
    if (mode == 1) rescale_kernel<<<(B + 255) / 256, 256>>>(weights, B);
}
