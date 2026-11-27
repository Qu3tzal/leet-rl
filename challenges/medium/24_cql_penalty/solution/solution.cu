#include <cuda_runtime.h>
#include <math.h>

constexpr int WARPS = 8;              // warps per block; each warp reduces one row at a time
constexpr int MAX_BLOCKS = 4096;      // upper bound on the grid, hence on the partial sums
__device__ float g_partials[MAX_BLOCKS];  // one partial sum per block, reduced by finish_kernel

// Online log-sum-exp: folds one score x into a running pair (m = max so far,
// s = sum of exp(score - m)). One exp per score: either x is the new max and the old sum is
// rescaled, or x is added relative to the current max. The exp argument is always <= 0, so it
// cannot overflow, and the fast hardware __expf is accurate to ~1e-6 there.
__device__ __forceinline__ void push(float x, float& m, float& s) {
    if (x > m) {
        s = s * __expf(m - x) + 1.0f;  // m = -inf at the start: exp(-inf) = 0
        m = x;
    } else {
        s += __expf(x - m);
    }
}

// Merges another partial (m2, s2) into (m, s): both sums are rescaled to the larger max.
__device__ __forceinline__ void merge(float& m, float& s, float m2, float s2) {
    float mn = fmaxf(m, m2);
    if (mn == -INFINITY) return;  // both empty (lanes past the end of a short row)
    s = s * __expf(m - mn) + s2 * __expf(m2 - mn);
    m = mn;
}

// One warp per row. Lane l reads columns l, l + 32, ... of all five inputs, so each load
// instruction of a warp covers 128 consecutive bytes, and folds the three sources into ONE
// running log-sum-exp: the [B, 3M] concatenation never exists. Five shuffle rounds merge the 32
// lanes' partials; each warp then accumulates T * lse - q_data over the rows it visits.
__global__ void cql_rows_kernel(const float* __restrict__ q_rand, const float* __restrict__ q_curr,
                                const float* __restrict__ log_pi_curr,
                                const float* __restrict__ q_next,
                                const float* __restrict__ log_pi_next,
                                const float* __restrict__ q_data, float rand_shift, float inv_t,
                                float temperature, int B, int M) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float acc = 0.0f;
    for (int row = blockIdx.x * WARPS + warp; row < B; row += gridDim.x * WARPS) {
        const size_t base = (size_t)row * M;
        float m = -INFINITY, s = 0.0f;
        // The loads do not depend on (m, s), so unrolling lets several columns' loads be in
        // flight before the first exp needs them.
#pragma unroll 2
        for (int j = lane; j < M; j += 32) {
            const size_t i = base + j;
            const float qr = q_rand[i], qc = q_curr[i], lc = log_pi_curr[i];
            const float qn = q_next[i], ln = log_pi_next[i];
            push((qr + rand_shift) * inv_t, m, s);
            push((qc - lc) * inv_t, m, s);
            push((qn - ln) * inv_t, m, s);
        }
        // Butterfly merge: after it, every lane holds the whole row's (m, s).
        for (int off = 16; off > 0; off >>= 1) {
            const float m2 = __shfl_xor_sync(0xffffffffu, m, off);
            const float s2 = __shfl_xor_sync(0xffffffffu, s, off);
            merge(m, s, m2, s2);
        }
        // q_data is subtracted per row, before summing, so large Q values cancel early.
        acc += temperature * (m + logf(s)) - q_data[row];
    }
    __shared__ float warp_sums[WARPS];
    if (lane == 0) warp_sums[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < WARPS; ++w) total += warp_sums[w];
        g_partials[blockIdx.x] = total;
    }
}

// Second pass: one block sums the per-block partials in a fixed order (deterministic, unlike
// float atomics) and writes the scalar. Kernels on one stream run in order, so every partial
// is complete when this starts.
__global__ void finish_kernel(float* __restrict__ penalty, int n, float scale) {
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += g_partials[i];
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    __shared__ float warp_sums[32];
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) total += warp_sums[w];
        penalty[0] = total * scale;
    }
}

// q_rand, q_curr, log_pi_curr, q_next, log_pi_next, q_data, penalty are device pointers
extern "C" void solve(const float* q_rand, const float* q_curr, const float* log_pi_curr,
                      const float* q_next, const float* log_pi_next, const float* q_data,
                      float* penalty, int action_dim, float temperature, float alpha, int B,
                      int M) {
    // A grid-stride loop over rows with a bounded grid: a few waves of blocks fill the GPU, and
    // the partials fit in the fixed g_partials buffer (no allocation per call).
    int blocks = (B + WARPS - 1) / WARPS;
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    const float rand_shift = (float)(-action_dim * log(0.5));  // -log(0.5^D) = D ln 2
    cql_rows_kernel<<<blocks, WARPS * 32>>>(q_rand, q_curr, log_pi_curr, q_next, log_pi_next,
                                            q_data, rand_shift, 1.0f / temperature, temperature,
                                            B, M);
    finish_kernel<<<1, 1024>>>(penalty, blocks, alpha / B);
}
