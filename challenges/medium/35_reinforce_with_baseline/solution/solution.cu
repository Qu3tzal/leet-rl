#include <cuda_runtime.h>

// One block per episode. Batch-major storage puts episode n in one contiguous row, so the block
// reads it with coalesced loads; the backward scan of the returns runs in parallel across the
// block's threads instead of serially along the row.
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr unsigned FULL = 0xffffffffu;

// Shared-memory index with one padding word every 32: the striped accesses (step j * THREADS + tid)
// and the blocked ones (step tid * ITEMS + i) are then both free of bank conflicts.
__device__ __forceinline__ int skew(int t) { return t + (t >> 5); }

// Sums three values over the block; every thread gets the totals. `buf` holds 3 * WARPS floats.
__device__ __forceinline__ void block_sum3(float& a, float& b, float& c, float* buf) {
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(FULL, a, o);
        b += __shfl_xor_sync(FULL, b, o);
        c += __shfl_xor_sync(FULL, c, o);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();  // buf may still be read by an earlier call
    if (lane == 0) {
        buf[warp] = a;
        buf[WARPS + warp] = b;
        buf[2 * WARPS + warp] = c;
    }
    __syncthreads();
    a = b = c = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        a += buf[w];
        b += buf[WARPS + w];
        c += buf[2 * WARPS + w];
    }
}

// ITEMS = steps per thread: the block covers THREADS * ITEMS >= T steps in a single pass.
template <int ITEMS>
__global__ void __launch_bounds__(THREADS)
    episode_kernel(const float* __restrict__ rewards, const float* __restrict__ values,
                   const float* __restrict__ log_probs, const int* __restrict__ lengths,
                   float* __restrict__ returns, float4* __restrict__ stats, float gamma, int T) {
    constexpr int STEPS = THREADS * ITEMS;
    __shared__ float row[STEPS + STEPS / 32];
    __shared__ float carry_buf[WARPS];
    __shared__ float sum_buf[3 * WARPS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int L = lengths[blockIdx.x];
    const size_t base = (size_t)blockIdx.x * T;

    // 1. Striped, coalesced loads of the whole episode, all issued up front. Only steps t < L are
    //    read: the padding is never touched, and the zero rewards that stand in for it make every
    //    return in the padding come out as exactly 0.
    float v[ITEMS], lp[ITEMS];
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int t = j * THREADS + tid;
        const bool ok = t < L;
        row[skew(t)] = ok ? rewards[base + t] : 0.0f;
        v[j] = ok ? values[base + t] : 0.0f;
        lp[j] = ok ? log_probs[base + t] : 0.0f;
    }
    __syncthreads();

    // 2. Blocked: thread tid owns steps [tid * ITEMS, (tid + 1) * ITEMS). Its discounted reward sum,
    //    seen from its first step, is `seg`; across a whole segment the discount is g = gamma^ITEMS.
    float x[ITEMS], seg = 0.0f, g = 1.0f;
#pragma unroll
    for (int i = ITEMS - 1; i >= 0; --i) {
        x[i] = row[skew(tid * ITEMS + i)];
        seg = x[i] + gamma * seg;
        g *= gamma;
    }

    // 3. Exclusive reverse scan over the threads: carry = return at the step right after this
    //    thread's segment = sum over later threads j of g^(j - tid - 1) * seg_j.
    //    Within a warp, a Kogge-Stone scan with shuffles: after the step with offset o, `inc` holds
    //    the sum over the next 2o segments. `decay` collects g^(31 - lane) from the same powers.
    float inc = seg, gp = g, decay = 1.0f;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float later = __shfl_down_sync(FULL, inc, o);
        if (lane + o < 32) inc += gp * later;
        if ((31 - lane) & o) decay *= gp;
        gp *= gp;  // g^(2o); after the loop gp = g^32, the discount across a whole warp
    }
    float carry = __shfl_down_sync(FULL, inc, 1);
    if (lane == 31) carry = 0.0f;
    if (lane == 0) carry_buf[warp] = inc;  // the warp's total, seen from its first step
    __syncthreads();
    // Returns flowing in from the later warps, seen from the first step after this warp.
    float later_warps = 0.0f;
    for (int w = WARPS - 1; w > warp; --w) later_warps = carry_buf[w] + gp * later_warps;
    carry += decay * later_warps;

    // 4. Replay this thread's recurrence from the carry and put the returns back in shared memory.
    float G = carry;
#pragma unroll
    for (int i = ITEMS - 1; i >= 0; --i) {
        G = x[i] + gamma * G;
        row[skew(tid * ITEMS + i)] = G;
    }
    __syncthreads();

    // 5. Striped again: coalesced stores of the returns (0 in the padding), advantages kept in
    //    registers (reusing v).
    float sum_a = 0.0f, unused1 = 0.0f, unused2 = 0.0f;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        const int t = j * THREADS + tid;
        const float ret = row[skew(t)];
        if (t < T) returns[base + t] = ret;
        v[j] = t < L ? ret - v[j] : 0.0f;
        sum_a += v[j];
    }

    // 6. This episode's statistics, centered at its own mean: a second pass over registers, not
    //    over memory. Centering here keeps the batch variance free of cancellation.
    block_sum3(sum_a, unused1, unused2, sum_buf);
    const float mean = sum_a / (float)L;
    float m2 = 0.0f, sum_lp = 0.0f, sum_lp_d = 0.0f;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
        if (j * THREADS + tid < L) {
            const float d = v[j] - mean;
            m2 += d * d;
            sum_lp += lp[j];
            sum_lp_d += lp[j] * d;
        }
    }
    block_sum3(m2, sum_lp, sum_lp_d, sum_buf);
    if (tid == 0) stats[blockIdx.x] = make_float4(mean, m2, sum_lp, sum_lp_d);
}

// Sums a float over the block (up to 1024 threads) in two levels: float32 within each warp, 32
// terms, then double over the warp totals, by warp 0 only. Every thread gets the total.
__device__ double block_sum(float a, double* buf) {
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(FULL, a, o);
    __syncthreads();  // buf may still be read by an earlier call
    if ((threadIdx.x & 31) == 0) buf[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x < 32) {
        double w = threadIdx.x < (blockDim.x >> 5) ? buf[threadIdx.x] : 0.0;
        for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(FULL, w, o);
        if (threadIdx.x == 0) buf[32] = w;
    }
    __syncthreads();
    return buf[32];
}

// One block merges the per-episode statistics (Chan et al.): the batch mean first, then every
// episode's spread around it. Each thread accumulates its share of episodes in float32; only the
// sums over threads run in double, because a single SM has very little double throughput.
__global__ void finalize_kernel(const int* __restrict__ lengths, const float4* __restrict__ stats,
                                float* policy_loss, float* value_loss, float eps, int N) {
    __shared__ double buf[33];
    float count = 0.0f;  // a warp counts at most N * T / 32 <= 2^20 steps: exact in float32
    float total = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        count += lengths[n];
        total += lengths[n] * stats[n].x;
    }
    const double K = block_sum(count, buf);
    const double mean = block_sum(total, buf) / K;

    float m2 = 0.0f, lp_d = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        const float4 s = stats[n];  // (mean_n, M2_n, sum lp, sum lp (A - mean_n))
        const float shift = s.x - (float)mean;
        // sum (A - mean)^2 = M2_n + L_n shift^2;  sum lp (A - mean) = sum lp (A - mean_n) + shift sum lp
        m2 += s.y + lengths[n] * shift * shift;
        lp_d += s.w + shift * s.z;
    }
    const double var = block_sum(m2, buf) / K;
    const double sum_lp_d = block_sum(lp_d, buf);
    if (threadIdx.x == 0) {
        // sum lp * A_hat = sum lp (A - mean) / (std + eps), and sum A^2 = K (var + mean^2)
        policy_loss[0] = (float)(-sum_lp_d / (K * (sqrt(var) + eps)));
        value_loss[0] = (float)(var + mean * mean);
    }
}

// rewards, values, log_probs, lengths, returns, policy_loss, value_loss are device pointers
extern "C" void solve(const float* rewards, const float* values, const float* log_probs,
                      const int* lengths, float* returns, float* policy_loss, float* value_loss,
                      float gamma, float eps, int N, int T) {
    // 16 bytes of statistics per episode, kept between calls (allocating is slow and syncs).
    static float4* stats = nullptr;
    static int capacity = 0;
    if (N > capacity) {
        cudaFree(stats);
        cudaMalloc(&stats, (size_t)N * sizeof(float4));
        capacity = N;
    }
    // Smallest power-of-two number of steps per thread that covers the row (T <= 4,096).
    if (T <= THREADS)
        episode_kernel<1><<<N, THREADS>>>(rewards, values, log_probs, lengths, returns, stats, gamma, T);
    else if (T <= 2 * THREADS)
        episode_kernel<2><<<N, THREADS>>>(rewards, values, log_probs, lengths, returns, stats, gamma, T);
    else if (T <= 4 * THREADS)
        episode_kernel<4><<<N, THREADS>>>(rewards, values, log_probs, lengths, returns, stats, gamma, T);
    else if (T <= 8 * THREADS)
        episode_kernel<8><<<N, THREADS>>>(rewards, values, log_probs, lengths, returns, stats, gamma, T);
    else
        episode_kernel<16><<<N, THREADS>>>(rewards, values, log_probs, lengths, returns, stats, gamma, T);
    finalize_kernel<<<1, 1024>>>(lengths, stats, policy_loss, value_loss, eps, N);
}
