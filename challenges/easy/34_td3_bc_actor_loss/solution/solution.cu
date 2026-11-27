#include <cuda_runtime.h>

constexpr int THREADS = 256;
constexpr int MAX_Q_BLOCKS = THREADS;  // pass 2 reads the q partials with one thread each
constexpr int MAX_BLOCKS = 4096;

// Partial sums live in static device memory, so solve() needs no allocation.
__device__ float g_q_abs[MAX_Q_BLOCKS], g_q_sum[MAX_Q_BLOCKS], g_bc[MAX_BLOCKS];
// Counts the pass-2 blocks that have finished; the last one resets it for the next call.
__device__ unsigned int g_blocks_done = 0;

// Sum over the block: shuffles within each warp, then the 8 warp sums in warp 0.
// The result is valid in thread 0 only.
__device__ float block_sum(float v) {
    __shared__ float warp_sums[THREADS / 32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < THREADS / 32 ? warp_sums[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    __syncthreads();  // warp_sums can be reused by the next call
    return v;
}

// Pass 1 (light, B floats): per-block partial sums of |q| and q.
__global__ void q_sums_kernel(const float* __restrict__ q, int B) {
    float abs_sum = 0.0f, sum = 0.0f;
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < B; i += gridDim.x * THREADS) {
        float v = q[i];
        abs_sum += fabsf(v);
        sum += v;
    }
    abs_sum = block_sum(abs_sum);
    sum = block_sum(sum);
    if (threadIdx.x == 0) {
        g_q_abs[blockIdx.x] = abs_sum;
        g_q_sum[blockIdx.x] = sum;
    }
}

// Pass 2 (heavy, B * D elements): the gradient, the BC partial sums and, in the last block to
// finish, the loss.
__global__ void grad_kernel(const float* __restrict__ dq, const float* __restrict__ pi,
                            const float* __restrict__ act, float* __restrict__ grad,
                            float* __restrict__ loss, float alpha, int q_blocks, int N) {
    __shared__ float c_shared;
    __shared__ bool is_last;
    // lambda / B = alpha / sum|q|, from pass 1's partials (written by the previous launch).
    float abs_sum = block_sum(threadIdx.x < q_blocks ? g_q_abs[threadIdx.x] : 0.0f);
    if (threadIdx.x == 0) c_shared = alpha / abs_sum;
    __syncthreads();
    const float c = c_shared, k = 2.0f / (float)N;

    // [B, D] is a flat array of N elements: the gradient never needs the row index. float4
    // accesses (fresh PyTorch allocations are 256-byte aligned) mean one 128-bit load per array per
    // iteration, and the grid-stride loop keeps a fixed, small number of resident blocks.
    float bc = 0.0f;
    const int N4 = N / 4, stride = gridDim.x * THREADS;
    const float4* dq4 = reinterpret_cast<const float4*>(dq);
    const float4* pi4 = reinterpret_cast<const float4*>(pi);
    const float4* act4 = reinterpret_cast<const float4*>(act);
    float4* grad4 = reinterpret_cast<float4*>(grad);
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < N4; i += stride) {
        float4 p = pi4[i], a = act4[i], g = dq4[i];
        float4 d = make_float4(p.x - a.x, p.y - a.y, p.z - a.z, p.w - a.w);
        grad4[i] = make_float4(k * d.x - c * g.x, k * d.y - c * g.y, k * d.z - c * g.z,
                               k * d.w - c * g.w);
        bc += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
    }
    // The last N % 4 elements.
    for (int i = 4 * N4 + blockIdx.x * THREADS + threadIdx.x; i < N; i += stride) {
        float d = pi[i] - act[i];
        grad[i] = k * d - c * dq[i];
        bc += d * d;
    }

    // Publish this block's BC partial, then take a ticket. __threadfence() makes the partial
    // visible to every other block before the counter says this block is done.
    bc = block_sum(bc);
    if (threadIdx.x == 0) {
        g_bc[blockIdx.x] = bc;
        __threadfence();
        is_last = atomicAdd(&g_blocks_done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!is_last) return;

    // The last block sees every partial: it assembles the loss, adding the partials in a fixed
    // order (so the result is reproducible), and saves a third launch. __ldcg bypasses L1, which
    // could hold stale lines.
    float bc_sum = 0.0f;
    for (int i = threadIdx.x; i < gridDim.x; i += THREADS) bc_sum += __ldcg(&g_bc[i]);
    bc_sum = block_sum(bc_sum);
    float q_sum = block_sum(threadIdx.x < q_blocks ? g_q_sum[threadIdx.x] : 0.0f);
    if (threadIdx.x == 0) {
        loss[0] = -alpha * q_sum / abs_sum + bc_sum / (float)N;  // abs_sum is valid in thread 0
        g_blocks_done = 0;
    }
}

static int clamp(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }

// q_pi, dq_da, pi_actions, data_actions, loss, grad_actions are device pointers
extern "C" void solve(const float* q_pi, const float* dq_da, const float* pi_actions,
                      const float* data_actions, float* loss, float* grad_actions, float alpha,
                      int B, int D) {
    static int num_sms = 0;
    if (!num_sms) {
        int device;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
    }
    int N = B * D;
    // Pass 1: at least 16 values per thread, at most one partial per thread of pass 2's blocks.
    int q_blocks = clamp((B + THREADS * 16 - 1) / (THREADS * 16), 1, MAX_Q_BLOCKS);
    // Pass 2: four blocks per SM are enough to saturate memory bandwidth; small inputs use fewer.
    int blocks = clamp((N / 4 + THREADS - 1) / THREADS, 1, clamp(4 * num_sms, 1, MAX_BLOCKS));
    q_sums_kernel<<<q_blocks, THREADS>>>(q_pi, B);
    grad_kernel<<<blocks, THREADS>>>(dq_da, pi_actions, data_actions, grad_actions, loss, alpha,
                                     q_blocks, N);
}
