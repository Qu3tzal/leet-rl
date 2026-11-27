#include <cuda_runtime.h>

// Each block runs AGENTS agents. Their tables stay in shared memory for all T steps (read once,
// written back once). Warp 0 runs the updates, one lane per agent, because an agent's updates are
// sequential. The other warps only load: they stage the next CHUNK steps of transitions in a
// shared-memory double buffer while warp 0 works through the current chunk, so the update chain
// never waits on DRAM.
constexpr int CHUNK = 16;
constexpr int LOADER_WARPS = 3;
constexpr int THREADS = 32 * (1 + LOADER_WARPS);

template <int AGENTS>
struct Chunk {  // CHUNK steps of the block's transitions, indexed [step][agent]
    int s[CHUNK][AGENTS], a[CHUNK][AGENTS], s2[CHUNK][AGENTS];
    float r[CHUNK][AGENTS];
    unsigned char done[CHUNK][AGENTS];
};

template <int AGENTS>
__global__ void __launch_bounds__(THREADS)
    q_learning_kernel(float* __restrict__ Q, const int* __restrict__ states,
                      const int* __restrict__ actions, const float* __restrict__ rewards,
                      const int* __restrict__ next_states, const unsigned char* __restrict__ dones,
                      float alpha, float gamma, int T, int N, int S, int A) {
    // Entry e = s * A + a of the block's agent j sits at table[e * AGENTS + j]: interleaving the
    // tables puts every lane of warp 0 in its own bank (AGENTS divides 32 and the lanes differ in
    // j), whatever states and actions the agents are visiting. No bank conflicts, ever.
    extern __shared__ float table[];
    __shared__ Chunk<AGENTS> stage[2];
    const int SA = S * A;
    const int first = blockIdx.x * AGENTS;
    const int agents = min(AGENTS, N - first);  // the last block may be partial

    for (int i = threadIdx.x; i < AGENTS * SA; i += THREADS) {
        int j = i % AGENTS;
        if (j < agents) table[i] = Q[(size_t)(first + j) * SA + i / AGENTS];
    }

    // Copies steps t0 .. t0 + CHUNK - 1 into dst. Time-major storage makes the block's agents
    // contiguous at every step, so these loads are coalesced.
    auto load = [&](Chunk<AGENTS>& dst, int t0, int tid, int nthreads) {
        for (int i = tid; i < CHUNK * AGENTS; i += nthreads) {
            int u = i / AGENTS, j = i % AGENTS;
            if (t0 + u < T && j < agents) {
                size_t k = (size_t)(t0 + u) * N + first + j;
                dst.s[u][j] = states[k];
                dst.a[u][j] = actions[k];
                dst.s2[u][j] = next_states[k];
                dst.r[u][j] = rewards[k];
                dst.done[u][j] = dones[k];
            }
        }
    };
    load(stage[0], 0, threadIdx.x, THREADS);
    __syncthreads();

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int chunks = (T + CHUNK - 1) / CHUNK;
    for (int c = 0; c < chunks; ++c) {
        if (warp == 0) {
            if (lane < agents) {
                const Chunk<AGENTS>& cur = stage[c % 2];
                float* my = table + lane;  // entry e of this lane's table is my[e * AGENTS]
                const int steps = min(CHUNK, T - c * CHUNK);
#pragma unroll 4
                for (int u = 0; u < steps; ++u) {
                    const float* row = my + cur.s2[u][lane] * A * AGENTS;
                    float best = row[0];
                    for (int b = 1; b < A; ++b) best = fmaxf(best, row[b * AGENTS]);
                    float r = cur.r[u][lane];
                    float target = cur.done[u][lane] ? r : r + gamma * best;
                    // Read after the max: when s' == s, the max saw the entry before this update,
                    // and the next step will see it after. One thread, program order: no races.
                    float* q = my + (cur.s[u][lane] * A + cur.a[u][lane]) * AGENTS;
                    *q += alpha * (target - *q);
                }
            }
        } else if (c + 1 < chunks) {
            load(stage[(c + 1) % 2], (c + 1) * CHUNK, threadIdx.x - 32, THREADS - 32);
        }
        __syncthreads();  // chunk c is consumed and chunk c + 1 is staged
    }

    for (int i = threadIdx.x; i < AGENTS * SA; i += THREADS) {
        int j = i % AGENTS;
        if (j < agents) Q[(size_t)(first + j) * SA + i / AGENTS] = table[i];
    }
}

template <int AGENTS>
static void launch(float* Q, const int* states, const int* actions, const float* rewards,
                   const int* next_states, const unsigned char* dones, float alpha, float gamma,
                   int T, int N, int S, int A) {
    size_t table_bytes = (size_t)AGENTS * S * A * sizeof(float);  // at most 32 KB
    q_learning_kernel<AGENTS><<<(N + AGENTS - 1) / AGENTS, THREADS, table_bytes>>>(
        Q, states, actions, rewards, next_states, dones, alpha, gamma, T, N, S, A);
}

// Q, states, actions, rewards, next_states, dones are device pointers
extern "C" void solve(float* Q, const int* states, const int* actions, const float* rewards,
                      const int* next_states, const unsigned char* dones, float alpha, float gamma,
                      int T, int N, int S, int A) {
    // 16 agents per block for tables of up to 512 entries: the performance test's 4,096 agents
    // then make 256 blocks, two per SM, so each SM interleaves two update chains and has six
    // loader warps. Larger tables get fewer agents per block, to keep each block's tables (plus
    // ~9 KB of staging) within 48 KB of shared memory.
    const int SA = S * A;
    if (SA <= 512)
        launch<16>(Q, states, actions, rewards, next_states, dones, alpha, gamma, T, N, S, A);
    else if (SA <= 1024)
        launch<8>(Q, states, actions, rewards, next_states, dones, alpha, gamma, T, N, S, A);
    else
        launch<4>(Q, states, actions, rewards, next_states, dones, alpha, gamma, T, N, S, A);
}
