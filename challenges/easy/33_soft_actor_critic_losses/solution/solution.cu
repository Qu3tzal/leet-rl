#include <cuda_runtime.h>

// One kernel launch for everything: each thread walks a grid-stride slice of the batch, writes
// its targets, and accumulates the three sums the losses need. Each block reduces its three sums
// and stores them; the last block to finish adds up every block's partial sums and writes the
// losses. No second kernel, no atomics on floats, and the result does not depend on scheduling.

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 1024;

// Static device memory: no allocation per call. One solve() at a time (a single stream).
__device__ float block_sums[3][MAX_BLOCKS];
__device__ unsigned int blocks_done = 0;

// Sums (a, b, c) over the block; the result is valid in thread 0. Two levels: a shuffle tree
// inside each warp, then the first warp reduces the per-warp sums.
__device__ void block_reduce3(float& a, float& b, float& c) {
    __shared__ float warp_sums[3][THREADS / 32];
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_down_sync(0xffffffffu, a, offset);
        b += __shfl_down_sync(0xffffffffu, b, offset);
        c += __shfl_down_sync(0xffffffffu, c, offset);
    }
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) {
        warp_sums[0][warp] = a;
        warp_sums[1][warp] = b;
        warp_sums[2][warp] = c;
    }
    __syncthreads();
    if (warp == 0) {
        bool has = lane < THREADS / 32;
        a = has ? warp_sums[0][lane] : 0.0f;
        b = has ? warp_sums[1][lane] : 0.0f;
        c = has ? warp_sums[2][lane] : 0.0f;
        for (int offset = THREADS / 64; offset > 0; offset >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, offset);
            b += __shfl_down_sync(0xffffffffu, b, offset);
            c += __shfl_down_sync(0xffffffffu, c, offset);
        }
    }
}

__global__ void __launch_bounds__(THREADS)
    sac_losses_kernel(const float* __restrict__ q1, const float* __restrict__ q2,
                      const float* __restrict__ q1_next_target,
                      const float* __restrict__ q2_next_target,
                      const float* __restrict__ next_log_probs, const float* __restrict__ q1_pi,
                      const float* __restrict__ q2_pi, const float* __restrict__ log_probs_pi,
                      const float* __restrict__ rewards, const unsigned char* __restrict__ dones,
                      const float* __restrict__ log_alpha, float* __restrict__ targets,
                      float* critic_loss, float* actor_loss, float* alpha_loss,
                      float target_entropy, float gamma, int B) {
    const float alpha = expf(*log_alpha);  // read on the GPU: the host never waits for it
    float sum_sq = 0.0f, sum_min_q = 0.0f, sum_log_prob = 0.0f;
    // Grid-stride loop: consecutive threads touch consecutive elements of all ten streams, so
    // every load is coalesced, and each thread has ten independent loads in flight per step.
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < B; i += gridDim.x * THREADS) {
        float not_done = 1.0f - (float)dones[i];
        float soft_value = fminf(q1_next_target[i], q2_next_target[i]) - alpha * next_log_probs[i];
        float y = rewards[i] + gamma * not_done * soft_value;
        targets[i] = y;
        float d1 = q1[i] - y, d2 = q2[i] - y;  // y never leaves the register
        sum_sq += d1 * d1 + d2 * d2;
        sum_min_q += fminf(q1_pi[i], q2_pi[i]);
        sum_log_prob += log_probs_pi[i];
    }

    block_reduce3(sum_sq, sum_min_q, sum_log_prob);
    __shared__ bool is_last;
    if (threadIdx.x == 0) {
        block_sums[0][blockIdx.x] = sum_sq;
        block_sums[1][blockIdx.x] = sum_min_q;
        block_sums[2][blockIdx.x] = sum_log_prob;
        // Publish this block's sums before counting it as done; the block that sees the count
        // reach gridDim.x then fences again before reading everyone's sums.
        __threadfence();
        is_last = atomicAdd(&blocks_done, 1u) == gridDim.x - 1;
        if (is_last) __threadfence();
    }
    __syncthreads();
    if (!is_last) return;

    // The last block: add up the per-block sums (read from L2, __ldcg, never a stale L1 line).
    sum_sq = sum_min_q = sum_log_prob = 0.0f;
    for (int b = threadIdx.x; b < gridDim.x; b += THREADS) {
        sum_sq += __ldcg(&block_sums[0][b]);
        sum_min_q += __ldcg(&block_sums[1][b]);
        sum_log_prob += __ldcg(&block_sums[2][b]);
    }
    block_reduce3(sum_sq, sum_min_q, sum_log_prob);
    if (threadIdx.x == 0) {
        // Four means from three sums: mean(alpha * log_pi - min_q) = alpha * mean(log_pi) - mean(min_q).
        float mean_log_prob = sum_log_prob / B;
        *critic_loss = sum_sq / B;
        *actor_loss = alpha * mean_log_prob - sum_min_q / B;
        *alpha_loss = -alpha * (mean_log_prob + target_entropy);
        blocks_done = 0;  // reset the counter for the next launch
    }
}

// q1, q2, q1_next_target, q2_next_target, next_log_probs, q1_pi, q2_pi, log_probs_pi, rewards, dones, log_alpha, targets, critic_loss, actor_loss, alpha_loss are device pointers
extern "C" void solve(const float* q1, const float* q2, const float* q1_next_target,
                      const float* q2_next_target, const float* next_log_probs, const float* q1_pi,
                      const float* q2_pi, const float* log_probs_pi, const float* rewards,
                      const unsigned char* dones, const float* log_alpha, float* targets,
                      float* critic_loss, float* actor_loss, float* alpha_loss,
                      float target_entropy, float gamma, int B) {
    // Enough blocks to fill the GPU once (a "persistent" grid), never more than the batch needs.
    static int resident_blocks = 0;
    if (resident_blocks == 0) {
        int device, sms, per_sm;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, sac_losses_kernel, THREADS, 0);
        resident_blocks = sms * per_sm < MAX_BLOCKS ? sms * per_sm : MAX_BLOCKS;
    }
    int needed = (B + THREADS - 1) / THREADS;
    int blocks = needed < resident_blocks ? needed : resident_blocks;
    sac_losses_kernel<<<blocks, THREADS>>>(q1, q2, q1_next_target, q2_next_target, next_log_probs,
                                           q1_pi, q2_pi, log_probs_pi, rewards, dones, log_alpha,
                                           targets, critic_loss, actor_loss, alpha_loss,
                                           target_entropy, gamma, B);
}
