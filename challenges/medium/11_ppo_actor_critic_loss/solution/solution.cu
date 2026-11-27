#include <cuda_runtime.h>

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 4096;
constexpr unsigned FULL = 0xffffffffu;

// Stage-1 results: five per-block sums, stat-major. A __device__ array lives in the module
// itself, so no allocation per call.
__device__ float g_partials[5 * MAX_BLOCKS];

// Streaming log-sum-exp state of a set of logits x_j, relative to their max m:
// s = sum e^(x_j - m) and t = sum e^(x_j - m) (x_j - m). Then log-sum-exp = m + log s and the
// entropy of softmax(x) is log s - t / s. Keeping t relative to m (rather than sum e^(x - m) x)
// avoids cancelling two numbers of the size of the logits.
struct Lse {
    float m, s, t;
};

// Combines two disjoint sets. Moving the reference point from m to m' scales each e^(x - m) by
// e^(m - m') and shifts each (x - m) by (m - m'). Both states are finite (never "empty"), so
// there is no -inf - -inf to worry about.
__device__ __forceinline__ Lse merge(Lse a, Lse b) {
    float m = fmaxf(a.m, b.m);
    float ea = __expf(a.m - m), eb = __expf(b.m - m);
    return {m, a.s * ea + b.s * eb,
            ea * (a.t + a.s * (a.m - m)) + eb * (b.t + b.s * (b.m - m))};
}

// G consecutive lanes share a row: lane l reads elements l, l + G, l + 2G, ... so each load
// instruction of a warp covers 32 / G rows with G consecutive floats each (coalesced). Every
// lane starts from a real element (G <= A), then the G partial states meet in a butterfly.
template <int G>
__global__ void __launch_bounds__(THREADS)
    ppo_partials_kernel(const float* __restrict__ logits, const int* __restrict__ actions,
                        const float* __restrict__ old_log_probs,
                        const float* __restrict__ advantages, const float* __restrict__ returns,
                        const float* __restrict__ old_values, const float* __restrict__ values,
                        float clip_eps, float vf_clip, int B, int A) {
    const int lane = threadIdx.x % G;
    const int group = (blockIdx.x * THREADS + threadIdx.x) / G;
    const int n_groups = gridDim.x * (THREADS / G);
    float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};

    // Grid-stride loop: group g handles rows g, g + n_groups, ... The loop condition uses the
    // warp's first group, so all 32 lanes run the same iterations and the shuffles below always
    // see a full warp. A group past the end redoes row B - 1 and drops its terms.
    const int sub = (threadIdx.x % 32) / G;  // which of the warp's 32 / G groups this lane is in
    for (int base = group - sub; base < B; base += n_groups) {
        const bool valid = base + sub < B;
        const int b = valid ? base + sub : B - 1;
        const float* row = logits + (size_t)b * A;
        const int a = actions[b];

        // __ldcs: "cache streaming". Each logit is read exactly once, so don't let it push the
        // other inputs out of the caches (~10% faster than a plain load here).
        float x = __ldcs(row + lane);
        Lse st = {x, 1.f, 0.f};
        float x_a = (lane == a) ? x : 0.f;
#pragma unroll 4
        for (int j = lane + G; j < A; j += G) {
            x = __ldcs(row + j);
            st = merge(st, {x, 1.f, 0.f});
            if (j == a) x_a = x;
        }
#pragma unroll
        for (int off = G / 2; off > 0; off /= 2) {
            Lse o = {__shfl_xor_sync(FULL, st.m, off, G), __shfl_xor_sync(FULL, st.s, off, G),
                     __shfl_xor_sync(FULL, st.t, off, G)};
            st = merge(st, o);
            x_a += __shfl_xor_sync(FULL, x_a, off, G);  // only one lane holds the taken logit
        }

        if (lane == 0 && valid) {
            const float log_s = __logf(st.s);
            const float logp = x_a - st.m - log_s;  // log_softmax(logits)[action]
            const float logratio = logp - old_log_probs[b];
            const float ratio = __expf(logratio);
            const float adv = advantages[b];
            const float clipped = fminf(fmaxf(ratio, 1.f - clip_eps), 1.f + clip_eps);
            acc[0] += fmaxf(-adv * ratio, -adv * clipped);

            const float v = values[b], v_old = old_values[b], ret = returns[b];
            const float v_clip = v_old + fminf(fmaxf(v - v_old, -vf_clip), vf_clip);
            acc[1] += fmaxf((v - ret) * (v - ret), (v_clip - ret) * (v_clip - ret));

            acc[2] += log_s - st.t / st.s;                         // entropy
            acc[3] += expm1f(logratio) - logratio;                 // k3 = (ratio - 1) - log ratio
            acc[4] += fabsf(ratio - 1.f) > clip_eps ? 1.f : 0.f;  // clipped?
        }
    }

    // Block reduction of the five sums: shuffles within each warp, then one value per warp.
    __shared__ float smem[5][THREADS / 32];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        float v = acc[k];
        for (int off = 16; off > 0; off /= 2) v += __shfl_down_sync(FULL, v, off);
        if (threadIdx.x % 32 == 0) smem[k][threadIdx.x / 32] = v;
    }
    __syncthreads();
    if (threadIdx.x < 5) {
        float v = 0.f;
        for (int w = 0; w < THREADS / 32; ++w) v += smem[threadIdx.x][w];
        g_partials[threadIdx.x * MAX_BLOCKS + blockIdx.x] = v;
    }
}

// Stage 2: one warp adds the per-block sums in a fixed order (deterministic, unlike atomics) and
// writes the outputs. n is at most a few thousand, so double precision costs nothing.
__global__ void ppo_finish_kernel(int n, int B, float vf_coef, float ent_coef, float* loss,
                                  float* stats) {
    double mean[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        double v = 0.0;
        for (int i = threadIdx.x; i < n; i += 32) v += g_partials[k * MAX_BLOCKS + i];
        for (int off = 16; off > 0; off /= 2) v += __shfl_xor_sync(FULL, v, off);
        mean[k] = v / B;
    }
    mean[1] *= 0.5;  // v_loss = 0.5 * mean(max(...))
    if (threadIdx.x < 5) stats[threadIdx.x] = (float)mean[threadIdx.x];
    if (threadIdx.x == 0) loss[0] = (float)(mean[0] - ent_coef * mean[2] + vf_coef * mean[1]);
}

template <int G>
int launch_partials(const float* logits, const int* actions, const float* old_log_probs,
                    const float* advantages, const float* returns, const float* old_values,
                    const float* values, float clip_eps, float vf_clip, int B, int A) {
    // Enough blocks to fill the GPU once (a grid-stride loop does the rest), no more: fewer
    // partial sums, and every block gets the same amount of work.
    static int max_blocks = 0;
    if (!max_blocks) {
        int device, sms, per_sm;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, ppo_partials_kernel<G>, THREADS, 0);
        max_blocks = sms * per_sm < MAX_BLOCKS ? sms * per_sm : MAX_BLOCKS;
    }
    const long long needed = ((long long)B * G + THREADS - 1) / THREADS;
    const int blocks = needed < max_blocks ? (int)needed : max_blocks;
    ppo_partials_kernel<G><<<blocks, THREADS>>>(logits, actions, old_log_probs, advantages,
                                                returns, old_values, values, clip_eps, vf_clip, B,
                                                A);
    return blocks;
}

// logits, actions, old_log_probs, advantages, returns, old_values, values, loss, stats are device pointers
extern "C" void solve(const float* logits, const int* actions, const float* old_log_probs,
                      const float* advantages, const float* returns, const float* old_values,
                      const float* values, float* loss, float* stats, float clip_eps,
                      float vf_clip, float vf_coef, float ent_coef, int B, int A) {
    // About four elements per lane: G = the largest power of two <= A / 4, at most a warp.
    int G = 1;
    while (G < 32 && 8 * G <= A) G *= 2;
    int blocks;
#define LAUNCH(g)                                                                              \
    blocks = launch_partials<g>(logits, actions, old_log_probs, advantages, returns, old_values, \
                                values, clip_eps, vf_clip, B, A)
    switch (G) {
        case 1: LAUNCH(1); break;
        case 2: LAUNCH(2); break;
        case 4: LAUNCH(4); break;
        case 8: LAUNCH(8); break;
        case 16: LAUNCH(16); break;
        default: LAUNCH(32); break;
    }
#undef LAUNCH
    ppo_finish_kernel<<<1, 32>>>(blocks, B, vf_coef, ent_coef, loss, stats);
}
