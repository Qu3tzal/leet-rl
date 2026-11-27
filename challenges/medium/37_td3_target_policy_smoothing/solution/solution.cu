#include <cuda_runtime.h>

// One fused kernel for the whole TD3 target. Work layout:
//  * Every thread owns ROWS transitions and keeps their next state s' (and later the smoothed
//    action a') in registers, so the network inputs are read from memory exactly once.
//  * The hidden layers are walked HC units at a time. A block stages each chunk of weights in
//    shared memory once; all its threads then read the same weights at the same time (a shared
//    memory broadcast), four hidden units per 128-bit load.
//  * Each weight load feeds 4 x ROWS FMAs. ROWS = 2 halves the shared-memory traffic per FMA,
//    which is what limits a one-row-per-thread kernel. To keep enough warps resident with half
//    as many row owners, the two threads of a lane pair (SPLIT = 2) share their rows and split
//    each chunk's hidden units, then combine their partial sums with a warp shuffle.
//  * Per-row vectors are register arrays, which needs compile-time bounds: MAX_S x MAX_D. Loops
//    run to the bound but exit at the runtime size (the compiler unrolls them, so every index
//    stays static and nothing spills to local memory).
constexpr int THREADS = 128;
constexpr int SPLIT = 2;  // threads per group of rows
constexpr int HC = 64;    // hidden units per shared-memory chunk (a multiple of 4 * SPLIT)

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

// dst[k][j] = src[k][h0 + j] for k < K, j < HC, zero past column H (src is row-major [K, H]).
__device__ void stage_rows(float* dst, const float* __restrict__ src, int K, int H, int h0) {
    for (int i = threadIdx.x; i < K * HC; i += THREADS) {
        int k = i / HC, j = i % HC;
        dst[i] = h0 + j < H ? src[(size_t)k * H + h0 + j] : 0.0f;
    }
}

__device__ void stage_vector(float* dst, const float* __restrict__ src, int H, int h0) {
    for (int j = threadIdx.x; j < HC; j += THREADS) dst[j] = h0 + j < H ? src[h0 + j] : 0.0f;
}

__device__ __forceinline__ float4 load4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

// z += x * w for four hidden units at once.
__device__ __forceinline__ void fma4(float4& z, float x, float4 w) {
    z.x = fmaf(x, w.x, z.x);
    z.y = fmaf(x, w.y, z.y);
    z.z = fmaf(x, w.z, z.z);
    z.w = fmaf(x, w.w, z.w);
}

// q += relu(z) . w for four hidden units.
__device__ __forceinline__ float relu_dot4(float4 z, float4 w, float q) {
    q = fmaf(fmaxf(z.x, 0.0f), w.x, q);
    q = fmaf(fmaxf(z.y, 0.0f), w.y, q);
    q = fmaf(fmaxf(z.z, 0.0f), w.z, q);
    return fmaf(fmaxf(z.w, 0.0f), w.w, q);
}

template <int MAX_S, int MAX_D, int ROWS>
__global__ void __launch_bounds__(THREADS) td3_target_kernel(
    const float* __restrict__ next_states, const float* __restrict__ noise,
    const float* __restrict__ rewards, const unsigned char* __restrict__ dones,
    const float* __restrict__ actor_w1, const float* __restrict__ actor_b1,
    const float* __restrict__ actor_w2, const float* __restrict__ actor_b2,
    const float* __restrict__ q1_w1, const float* __restrict__ q1_b1,
    const float* __restrict__ q1_w2, const float* __restrict__ q1_b2,
    const float* __restrict__ q2_w1, const float* __restrict__ q2_b1,
    const float* __restrict__ q2_w2, const float* __restrict__ q2_b2, float* __restrict__ targets,
    float noise_clip, float max_action, float gamma, int B, int S, int D, int H) {
    extern __shared__ __align__(16) float smem[];
    constexpr int GROUPS = THREADS / SPLIT;  // row groups per block
    // Lanes 2i and 2i + 1 of a warp share rows; part selects their half of the hidden units.
    const int part = threadIdx.x % SPLIT, group = threadIdx.x / SPLIT;
    int row[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        // Threads past the end compute a copy of the last row (they must stay alive for the
        // shuffles) and never store it.
        int b = (blockIdx.x * ROWS + r) * GROUPS + group;
        row[r] = b < B ? b : B - 1;
    }

    float s[ROWS][MAX_S];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int k = 0; k < MAX_S; ++k) {
            if (k == S) break;
            s[r][k] = next_states[(size_t)row[r] * S + k];
        }

    // ---------------- target actor: pre = relu(s' W1 + b1) W2
    const int DP = (D + 3) & ~3;  // W2 chunk rows padded to whole float4s
    float* w1_s = smem;           // [S][HC]
    float* b1_s = w1_s + S * HC;  // [HC]
    float* w2_s = b1_s + HC;      // [HC][DP]
    float pre[ROWS][MAX_D];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int d = 0; d < MAX_D; ++d) pre[r][d] = 0.0f;

    for (int h0 = 0; h0 < H; h0 += HC) {
        __syncthreads();  // the previous chunk is no longer being read
        stage_rows(w1_s, actor_w1, S, H, h0);
        stage_vector(b1_s, actor_b1, H, h0);
        for (int i = threadIdx.x; i < HC * DP; i += THREADS) {
            int j = i / DP, d = i % DP;
            w2_s[i] = h0 + j < H && d < D ? actor_w2[(size_t)(h0 + j) * D + d] : 0.0f;
        }
        __syncthreads();
        for (int j = 4 * part; j < HC; j += 4 * SPLIT) {
            float4 z[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) z[r] = load4(b1_s + j);
#pragma unroll
            for (int k = 0; k < MAX_S; ++k) {
                if (k == S) break;
                float4 w = load4(w1_s + k * HC + j);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) fma4(z[r], s[r][k], w);
            }
            // Second layer: hidden unit j + u adds relu(z) * W2[j + u, :] to every action.
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float h[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    float zu = u == 0 ? z[r].x : u == 1 ? z[r].y : u == 2 ? z[r].z : z[r].w;
                    h[r] = fmaxf(zu, 0.0f);
                }
#pragma unroll
                for (int d = 0; d < MAX_D; d += 4) {
                    if (d >= D) break;
                    float4 w = load4(w2_s + (j + u) * DP + d);
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        pre[r][d] = fmaf(h[r], w.x, pre[r][d]);
                        pre[r][d + 1] = fmaf(h[r], w.y, pre[r][d + 1]);
                        pre[r][d + 2] = fmaf(h[r], w.z, pre[r][d + 2]);
                        pre[r][d + 3] = fmaf(h[r], w.w, pre[r][d + 3]);
                    }
                }
            }
        }
    }

    // ---------------- target policy smoothing
    float a[ROWS][MAX_D];
#pragma unroll
    for (int d = 0; d < MAX_D; ++d) {
        if (d == D) break;
        float bias = actor_b2[d];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            // Both threads of the pair end with the same full sum (addition is commutative).
            float p = pre[r][d] + __shfl_xor_sync(0xffffffffu, pre[r][d], 1);
            // The accurate tanhf: it runs once per action, so the tanh.approx.f32 instruction
            // would save nothing measurable.
            float mu = max_action * tanhf(p + bias);
            float eps = clampf(noise[(size_t)row[r] * D + d], -noise_clip, noise_clip);
            a[r][d] = clampf(mu + eps, -max_action, max_action);
        }
    }

    // ---------------- both target critics, one pass over their hidden units
    // [s', a'] W1 = s' W1[:S] + a' W1[S:]: the input stays split across two register arrays.
    const int K = S + D;
    float* c1_w = smem;           // [K][HC]
    float* c2_w = c1_w + K * HC;  // [K][HC]
    float* c1_b = c2_w + K * HC;  // [HC] each
    float* c2_b = c1_b + HC;
    float* c1_o = c2_b + HC;
    float* c2_o = c1_o + HC;
    float q1[ROWS], q2[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) q1[r] = q2[r] = 0.0f;

    for (int h0 = 0; h0 < H; h0 += HC) {
        __syncthreads();
        stage_rows(c1_w, q1_w1, K, H, h0);
        stage_rows(c2_w, q2_w1, K, H, h0);
        stage_vector(c1_b, q1_b1, H, h0);
        stage_vector(c2_b, q2_b1, H, h0);
        stage_vector(c1_o, q1_w2, H, h0);
        stage_vector(c2_o, q2_w2, H, h0);
        __syncthreads();
        for (int j = 4 * part; j < HC; j += 4 * SPLIT) {
            float4 z1[ROWS], z2[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                z1[r] = load4(c1_b + j);
                z2[r] = load4(c2_b + j);
            }
#pragma unroll
            for (int k = 0; k < MAX_S; ++k) {  // state rows of W1
                if (k == S) break;
                float4 w = load4(c1_w + k * HC + j), v = load4(c2_w + k * HC + j);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    fma4(z1[r], s[r][k], w);
                    fma4(z2[r], s[r][k], v);
                }
            }
#pragma unroll
            for (int d = 0; d < MAX_D; ++d) {  // action rows of W1 start at row S
                if (d == D) break;
                float4 w = load4(c1_w + (S + d) * HC + j), v = load4(c2_w + (S + d) * HC + j);
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    fma4(z1[r], a[r][d], w);
                    fma4(z2[r], a[r][d], v);
                }
            }
            float4 o1 = load4(c1_o + j), o2 = load4(c2_o + j);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                q1[r] = relu_dot4(z1[r], o1, q1[r]);
                q2[r] = relu_dot4(z2[r], o2, q2[r]);
            }
        }
    }

    // ---------------- clipped double-Q target
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v1 = q1[r] + __shfl_xor_sync(0xffffffffu, q1[r], 1) + q1_b2[0];
        float v2 = q2[r] + __shfl_xor_sync(0xffffffffu, q2[r], 1) + q2_b2[0];
        int b = (blockIdx.x * ROWS + r) * GROUPS + group;
        if (part == 0 && b < B)
            targets[b] = rewards[b] + gamma * (1.0f - (float)dones[b]) * fminf(v1, v2);
    }
}

template <int MAX_S, int MAX_D, int ROWS>
static void launch(const float* next_states, const float* noise, const float* rewards,
                   const unsigned char* dones, const float* actor_w1, const float* actor_b1,
                   const float* actor_w2, const float* actor_b2, const float* q1_w1,
                   const float* q1_b1, const float* q1_w2, const float* q1_b2,
                   const float* q2_w1, const float* q2_b1, const float* q2_w2,
                   const float* q2_b2, float* targets, float noise_clip, float max_action,
                   float gamma, int B, int S, int D, int H) {
    // Shared memory holds one chunk of the larger stage: the actor's W1, b1 and padded W2, or
    // both critics' W1, b1 and w2. At most 4 * (2 * 80 * 64 + 4 * 64) = 41,984 bytes, under the
    // 48 KB available without opting in.
    int dp = (D + 3) & ~3;
    int actor = S * HC + HC + HC * dp, critics = 2 * (S + D) * HC + 4 * HC;
    size_t bytes = sizeof(float) * (actor > critics ? actor : critics);
    int rows_per_block = THREADS / SPLIT * ROWS;
    td3_target_kernel<MAX_S, MAX_D, ROWS><<<(B + rows_per_block - 1) / rows_per_block, THREADS,
                                            bytes>>>(
        next_states, noise, rewards, dones, actor_w1, actor_b1, actor_w2, actor_b2, q1_w1, q1_b1,
        q1_w2, q1_b2, q2_w1, q2_b1, q2_w2, q2_b2, targets, noise_clip, max_action, gamma, B, S, D,
        H);
}

// next_states, noise, rewards, dones, actor_w1, actor_b1, actor_w2, actor_b2, q1_w1, q1_b1, q1_w2, q1_b2, q2_w1, q2_b1, q2_w2, q2_b2, targets are device pointers
extern "C" void solve(const float* next_states, const float* noise, const float* rewards,
                      const unsigned char* dones, const float* actor_w1, const float* actor_b1,
                      const float* actor_w2, const float* actor_b2, const float* q1_w1,
                      const float* q1_b1, const float* q1_w2, const float* q1_b2,
                      const float* q2_w1, const float* q2_b1, const float* q2_w2,
                      const float* q2_b2, float* targets, float noise_clip, float max_action,
                      float gamma, int B, int S, int D, int H) {
    // Two rows per thread fit in registers for MuJoCo-sized problems (S <= 32, D <= 8); larger
    // inputs fall back to one row per thread, which needs as many registers.
    if (S <= 32 && D <= 8)
        launch<32, 8, 2>(next_states, noise, rewards, dones, actor_w1, actor_b1, actor_w2,
                         actor_b2, q1_w1, q1_b1, q1_w2, q1_b2, q2_w1, q2_b1, q2_w2, q2_b2, targets,
                         noise_clip, max_action, gamma, B, S, D, H);
    else
        launch<64, 16, 1>(next_states, noise, rewards, dones, actor_w1, actor_b1, actor_w2,
                          actor_b2, q1_w1, q1_b1, q1_w2, q1_b2, q2_w1, q2_b1, q2_w2, q2_b2,
                          targets, noise_clip, max_action, gamma, B, S, D, H);
}
