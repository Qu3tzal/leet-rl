#include <cuda_runtime.h>

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 1024;

// One partial loss sum per block, in static device memory, so solve() allocates nothing.
__device__ float g_partials[MAX_BLOCKS];
// Counts the blocks that have finished; the last one resets it for the next call.
__device__ unsigned int g_blocks_done = 0;

struct Params {
    float tau, one_minus_tau, beta, max_weight;
};

// One transition: stores its AWR weight in w and returns its expectile loss term.
__device__ __forceinline__ float transition(float q1, float q2, float v, const Params& p,
                                            float& w) {
    float u = fminf(q1, q2) - v;
    // expf overflows to +inf once beta * u > 88.7; fminf(inf, max_weight) is max_weight. Only
    // arithmetic on the inf (inf * 0, inf - inf) could make a NaN, and there is none.
    w = fminf(expf(p.beta * u), p.max_weight);
    return (u < 0.0f ? p.one_minus_tau : p.tau) * u * u;
}

// Sum over the block: shuffles within each warp, then the 8 warp sums in warp 0. Both are trees,
// so the rounding error grows with log2(THREADS). The result is valid in thread 0 only.
__device__ float block_sum(float x) {
    __shared__ float warp_sums[THREADS / 32];
    for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = x;
    __syncthreads();
    x = threadIdx.x < THREADS / 32 ? warp_sums[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32)
        for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o);
    __syncthreads();  // warp_sums can be reused by the next call
    return x;
}

__global__ void iql_kernel(const float* __restrict__ q1, const float* __restrict__ q2,
                           const float* __restrict__ v, float* __restrict__ value_loss,
                           float* __restrict__ weights, Params p, int B) {
    // Grid-stride loop over float4s (fresh PyTorch allocations are 256-byte aligned): one 128-bit
    // load per input and one 128-bit store per iteration. A fixed grid of a few blocks per SM
    // covers any B, and each thread's running sum stays short (32 iterations at B = 2^24).
    float acc = 0.0f;
    const int n4 = B / 4, stride = gridDim.x * THREADS;
    const float4* a4 = reinterpret_cast<const float4*>(q1);
    const float4* b4 = reinterpret_cast<const float4*>(q2);
    const float4* c4 = reinterpret_cast<const float4*>(v);
    float4* w4 = reinterpret_cast<float4*>(weights);
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < n4; i += stride) {
        float4 a = a4[i], b = b4[i], c = c4[i], w;
        float t0 = transition(a.x, b.x, c.x, p, w.x);
        float t1 = transition(a.y, b.y, c.y, p, w.y);
        float t2 = transition(a.z, b.z, c.z, p, w.z);
        float t3 = transition(a.w, b.w, c.w, p, w.w);
        w4[i] = w;
        acc += (t0 + t1) + (t2 + t3);  // pairwise first: one add to the running sum, not four
    }
    // The last B % 4 transitions.
    for (int i = 4 * n4 + blockIdx.x * THREADS + threadIdx.x; i < B; i += stride) {
        float w;
        acc += transition(q1[i], q2[i], v[i], p, w);
        weights[i] = w;
    }

    // Publish this block's partial, then take a ticket. __threadfence() makes the partial visible
    // to every other block before the counter says this block is done.
    __shared__ bool is_last;
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        g_partials[blockIdx.x] = acc;
        __threadfence();
        is_last = atomicAdd(&g_blocks_done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!is_last) return;

    // The last block sees every partial. It adds them in a fixed order (so the loss is
    // reproducible, unlike one atomicAdd per block) and saves a second launch. __ldcg reads
    // through L2, bypassing an L1 that could hold stale lines.
    float total = 0.0f;
    for (int i = threadIdx.x; i < gridDim.x; i += THREADS) total += __ldcg(&g_partials[i]);
    total = block_sum(total);
    if (threadIdx.x == 0) {
        value_loss[0] = total / (float)B;  // B <= 2^24 is exact in float32
        g_blocks_done = 0;
    }
}

static int clamp(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }

// q1, q2, v, value_loss, weights are device pointers
extern "C" void solve(const float* q1, const float* q2, const float* v, float* value_loss,
                      float* weights, float tau, float beta, float max_weight, int B) {
    static int num_sms = 0;
    if (!num_sms) {
        int device;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
    }
    // Four blocks of 256 threads per SM keep enough loads in flight to saturate DRAM; small
    // batches use fewer blocks (at least one, which also handles B < 4).
    int blocks = clamp((B / 4 + THREADS - 1) / THREADS, 1, clamp(4 * num_sms, 1, MAX_BLOCKS));
    Params p = {tau, 1.0f - tau, beta, max_weight};
    iql_kernel<<<blocks, THREADS>>>(q1, q2, v, value_loss, weights, p, B);
}
