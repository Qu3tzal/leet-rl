#include <cuda_runtime.h>

constexpr int THREADS = 256;
// A fixed maximum grid: larger batches loop (grid-stride), so the partial sums fit a static array
// and solve() needs no allocation.
constexpr int MAX_BLOCKS = 1024;
// Shared-memory staging buffer per block: 32 KB, i.e. 256 rows of up to 32 actions.
constexpr int TILE_FLOATS = 8192;

__device__ float g_partials[MAX_BLOCKS];

// Sum over the block: shuffles within each warp, then the 8 warp sums in warp 0. The result is
// valid in thread 0 only. The order of additions is fixed, so the result is reproducible.
__device__ float block_sum(float v) {
    __shared__ float warp_sums[THREADS / 32];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < THREADS / 32 ? warp_sums[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32)
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// One thread per transition; one Huber partial sum per block.
__global__ void td_kernel(const float* __restrict__ q, const int* __restrict__ actions,
                          const float* __restrict__ rewards, const unsigned char* __restrict__ dones,
                          const float* __restrict__ q_next_online,
                          const float* __restrict__ q_next_target, float* __restrict__ td_errors,
                          float gamma, float kappa, int B, int A, int rows_per_tile) {
    extern __shared__ float tile[];  // rows_per_tile * A floats
    float acc = 0.0f;
    for (int base = blockIdx.x * rows_per_tile; base < B; base += gridDim.x * rows_per_tile) {
        const int rows = min(rows_per_tile, B - base);
        // Stage the tile's online rows, one contiguous chunk of rows * A floats, with coalesced
        // loads: thread i reads element i. If each thread read its own row directly instead,
        // every warp-wide load would touch 32 addresses 4 * A bytes apart.
        const float* src = q_next_online + (size_t)base * A;
        for (int i = threadIdx.x; i < rows * A; i += THREADS) tile[i] = src[i];
        __syncthreads();

        if (threadIdx.x < rows) {
            const int b = base + threadIdx.x;
            // Double DQN: the online network selects the next action. A strict > keeps the
            // first maximum, so ties go to the lowest index.
            const float* row = tile + threadIdx.x * A;
            int best = 0;
            float best_q = row[0];
            for (int j = 1; j < A; ++j) {
                if (row[j] > best_q) {
                    best_q = row[j];
                    best = j;
                }
            }
            // The target network evaluates it: a single gathered element, never the whole row,
            // and not even that for terminal transitions, which do not bootstrap.
            float y = rewards[b];
            if (!dones[b]) y += gamma * q_next_target[(size_t)b * A + best];
            const float td = q[(size_t)b * A + actions[b]] - y;
            td_errors[b] = td;
            const float abs_td = fabsf(td);
            acc += abs_td <= kappa ? 0.5f * td * td : kappa * (abs_td - 0.5f * kappa);
        }
        __syncthreads();  // the tile is overwritten by the next iteration
    }
    acc = block_sum(acc);
    // Each block writes its own slot. An atomicAdd into loss would also work, but float addition
    // is not associative and blocks finish in a different order on every run, so the loss would
    // change in its last bits from run to run (and loss would first need zeroing).
    if (threadIdx.x == 0) g_partials[blockIdx.x] = acc;
}

// One block adds the partial sums in a fixed order and divides by B. It runs after td_kernel on
// the same stream, so it sees all of td_kernel's writes.
__global__ void mean_kernel(float* __restrict__ loss, int num_partials, int B) {
    float v = 0.0f;
    for (int i = threadIdx.x; i < num_partials; i += THREADS) v += g_partials[i];
    v = block_sum(v);
    if (threadIdx.x == 0) loss[0] = v / (float)B;
}

// q, actions, rewards, dones, q_next_online, q_next_target, td_errors, loss are device pointers
extern "C" void solve(const float* q, const int* actions, const float* rewards,
                      const unsigned char* dones, const float* q_next_online,
                      const float* q_next_target, float* td_errors, float* loss, float gamma,
                      float kappa, int B, int A) {
    // 256 rows per tile up to A = 32; fewer (down to 32) for wider action spaces.
    int rows_per_tile = TILE_FLOATS / A < THREADS ? TILE_FLOATS / A : THREADS;
    int blocks = (B + rows_per_tile - 1) / rows_per_tile;
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    size_t smem = (size_t)rows_per_tile * A * sizeof(float);
    td_kernel<<<blocks, THREADS, smem>>>(q, actions, rewards, dones, q_next_online, q_next_target,
                                         td_errors, gamma, kappa, B, A, rows_per_tile);
    mean_kernel<<<1, THREADS>>>(loss, blocks, B);
}
