#include <cuda_runtime.h>

// A fused QMIX mixer: one SGEMM-style kernel computes states @ [W_w1 | W_b1 | W_wf | W_v1] tile
// by tile and folds every tile into the mixing network in registers. No generated weight is
// ever written to memory; global memory sees the states, the agent Q-values and q_tot.
//
// Block tile: BM = 64 samples x BN = 128 columns, 128 threads, 8 x 8 accumulators per thread.
// The 128 columns of a "pass" are laid out as c = e * SLOTS + slot: in an agent pass, slot j
// holds agent pass * SLOTS + j; in the last pass(es), the slots hold b1, w_final and V's hidden
// layer. Thread tx owns embedding units e = tx + 16 m (m < NE) and *all* slots, so its 8
// columns are NE units x SLOTS agents: the per-sample sum over agents, the elu, and the
// products with w_final and V all stay inside the thread, with no exchange between threads.

constexpr int THREADS = 128;              // 8 row-threads x 16 column-threads
constexpr int ROW_THREADS = THREADS / 16;
constexpr int BM = 8 * ROW_THREADS;       // samples per block: thread ty owns rows ty + 8 i
constexpr int BK = 16;                    // state features per pipeline stage
constexpr int LDA = BK + 4;               // padded row stride: conflict-free 16-byte loads
constexpr int BN = 128;                   // tile columns per pass
constexpr int STAGES = 2;                 // double buffering: load tile t + 1 during tile t

__device__ __forceinline__ void cp_async4(float* dst, const float* src, bool valid) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ void cp_async16(float* dst, const float* src, bool valid) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

// Gathers every pass's weights into the tile column order, zero padded: Wp[pass][k][BN] for
// k < KP (S rounded up to BK) and biases cp[pass][BN]. A tiny kernel (~50K floats) that lets
// the main loop copy weight tiles with aligned 16-byte loads and no index arithmetic.
template <int SLOTS>
__global__ void pack_kernel(const float* __restrict__ w1w, const float* __restrict__ w1b,
                            const float* __restrict__ b1w, const float* __restrict__ b1b,
                            const float* __restrict__ wfw, const float* __restrict__ wfb,
                            const float* __restrict__ v1w, const float* __restrict__ v1b,
                            float* __restrict__ Wp, float* __restrict__ cp, int A, int S, int E,
                            int KP, int agent_passes, int passes) {
    const int total = passes * (KP + 1) * BN;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int c = idx % BN, r = idx / BN, k = r % (KP + 1), pass = r / (KP + 1);
        const int e = c / SLOTS, slot = c % SLOTS;
        const float* W = nullptr;
        const float* bias = nullptr;
        int ld = E, col = e;
        if (pass < agent_passes) {
            const int a = pass * SLOTS + slot;
            if (a < A) { W = w1w; bias = w1b; ld = A * E; col = a * E + e; }
        } else {
            const int head = (pass - agent_passes) * SLOTS + slot;
            if (head == 0) { W = b1w; bias = b1b; }
            else if (head == 1) { W = wfw; bias = wfb; }
            else if (head == 2) { W = v1w; bias = v1b; }
        }
        const bool ok = W != nullptr && e < E;
        if (k < KP) Wp[((size_t)pass * KP + k) * BN + c] = ok && k < S ? W[(size_t)k * ld + col] : 0.f;
        else cp[pass * BN + c] = ok ? bias[col] : 0.f;
    }
}

struct Params {
    const float *agent_qs, *states, *Wp, *cp, *v2w, *v2b;
    float* q_tot;
    int B, A, S, E, KP, agent_passes, passes;
};

template <int EP>  // padded embedding width: 32 (E <= 32) or 64 (E <= 64)
__global__ void __launch_bounds__(THREADS) qmix_kernel(Params p) {
    constexpr int NE = EP / 16;    // embedding units per thread
    constexpr int SLOTS = 8 / NE;  // agents (or heads) per pass
    __shared__ __align__(16) float sS[STAGES][BM * LDA];  // states tile [BM][BK]
    __shared__ __align__(16) float sW[STAGES][BK * BN];   // weight tile [BK][BN]

    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int b0 = blockIdx.x * BM;
    const int nK = p.KP / BK;
    const int tiles = p.passes * nK;  // the loop runs over (pass, k-chunk) tiles
    const bool vec = p.S % 4 == 0;    // rows are 16-byte aligned: copy float4s

    auto load_tile = [&](int t) {
        const int pass = t / nK, k0 = (t % nK) * BK, st = t % STAGES;
        // The states chunk is re-read for every pass; it comes from L2 after the first one.
        if (vec) {
            for (int idx = tid; idx < BM * BK / 4; idx += THREADS) {
                const int m = idx / (BK / 4), k = idx % (BK / 4) * 4, b = b0 + m, s = k0 + k;
                const bool ok = b < p.B && s < p.S;
                cp_async16(&sS[st][m * LDA + k], ok ? p.states + (size_t)b * p.S + s : p.states, ok);
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += THREADS) {
                const int m = idx / BK, k = idx % BK, b = b0 + m, s = k0 + k;
                const bool ok = b < p.B && s < p.S;
                cp_async4(&sS[st][m * LDA + k], ok ? p.states + (size_t)b * p.S + s : p.states, ok);
            }
        }
        const float* src = p.Wp + ((size_t)pass * p.KP + k0) * BN;
        for (int idx = tid * 4; idx < BK * BN; idx += THREADS * 4) cp_async16(&sW[st][idx], src + idx, true);
    };

    float acc[8][8];  // [row i][column m * SLOTS + slot]
    float pre[8][NE]; // first-layer pre-activation, then (after b1) the hidden layer
    float part[8];    // this thread's share of q_tot for each of its rows
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        part[i] = 0.f;
#pragma unroll
        for (int m = 0; m < NE; ++m) pre[i][m] = 0.f;
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[i][c] = 0.f;
    }

    load_tile(0);
    cp_async_commit();
    for (int t = 0; t < tiles; ++t) {
        const int pass = t / nK, kb = t % nK, st = t % STAGES;
        cp_async_wait_all();
        __syncthreads();  // tile t is visible to all threads, and nobody still reads tile t - 1
        if (t + 1 < tiles) load_tile(t + 1);  // overwrites tile t - 1's stage, overlaps compute
        cp_async_commit();

        // 8 x 8 outer products per feature: 2 float4 weight loads (NE * SLOTS = 8 columns) and
        // one float4 of states per row every 4 features. That is 64 FMAs per 4 shared loads.
        const float* cS = sS[st] + ty * LDA;
        const float* cW = sW[st] + tx * SLOTS;
#pragma unroll
        for (int k4 = 0; k4 < BK; k4 += 4) {
            float4 s[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = *reinterpret_cast<const float4*>(cS + ROW_THREADS * i * LDA + k4);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                float w[8];
#pragma unroll
                for (int m = 0; m < NE; ++m) {
                    const float* src = cW + (k4 + kk) * BN + 16 * m * SLOTS;
                    if constexpr (SLOTS == 4) {
                        const float4 v = *reinterpret_cast<const float4*>(src);
                        w[4 * m] = v.x; w[4 * m + 1] = v.y; w[4 * m + 2] = v.z; w[4 * m + 3] = v.w;
                    } else {
                        const float2 v = *reinterpret_cast<const float2*>(src);
                        w[2 * m] = v.x; w[2 * m + 1] = v.y;
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float x = kk == 0 ? s[i].x : kk == 1 ? s[i].y : kk == 2 ? s[i].z : s[i].w;
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[i][c] = fmaf(x, w[c], acc[i][c]);
                }
            }
        }
        if (kb != nK - 1) continue;

        // The pass is complete: fold its columns into the network and reset the accumulators.
        const float* bias = p.cp + pass * BN + tx * SLOTS;
#pragma unroll
        for (int m = 0; m < NE; ++m) {
            const int e = tx + 16 * m;
#pragma unroll
            for (int slot = 0; slot < SLOTS; ++slot) {
                const float c = bias[16 * m * SLOTS + slot];
                const int col = m * SLOTS + slot;
                if (pass < p.agent_passes) {  // pre += q[b, a] * |s_b W_w1[:, (a, e)] + c|
                    const int a = pass * SLOTS + slot;
                    if (a >= p.A) continue;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int b = b0 + ty + ROW_THREADS * i;
                        const float q = b < p.B ? p.agent_qs[(size_t)b * p.A + a] : 0.f;
                        pre[i][m] = fmaf(q, fabsf(acc[i][col] + c), pre[i][m]);
                    }
                } else {
                    const int head = (pass - p.agent_passes) * SLOTS + slot;
                    if (head == 0) {  // b1 completes the pre-activation: apply elu in place
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float x = pre[i][m] + acc[i][col] + c;
                            pre[i][m] = x > 0.f ? x : expm1f(x);
                        }
                    } else if (head == 1) {  // hidden * |w_final|
#pragma unroll
                        for (int i = 0; i < 8; ++i) part[i] = fmaf(pre[i][m], fabsf(acc[i][col] + c), part[i]);
                    } else if (head == 2) {  // relu(V's hidden layer) * v2_weight
                        const float wv = e < p.E ? p.v2w[e] : 0.f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) part[i] = fmaf(fmaxf(acc[i][col] + c, 0.f), wv, part[i]);
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[i][c] = 0.f;
    }

    // Sum each row over the 16 column-threads (consecutive lanes of one warp) and add b_v2.
    const float bias2 = p.v2b[0];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = part[i];
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        const int b = b0 + ty + ROW_THREADS * i;
        if (tx == 0 && b < p.B) p.q_tot[b] = v + bias2;
    }
}

template <int EP>
static void run(const float* agent_qs, const float* states, const float* w1w, const float* w1b,
                const float* b1w, const float* b1b, const float* wfw, const float* wfb,
                const float* v1w, const float* v1b, const float* v2w, const float* v2b,
                float* q_tot, int B, int A, int S, int E) {
    constexpr int SLOTS = 8 / (EP / 16);
    const int KP = (S + BK - 1) / BK * BK;
    const int agent_passes = (A + SLOTS - 1) / SLOTS;
    const int passes = agent_passes + (3 + SLOTS - 1) / SLOTS;
    // The packed weights live in a scratch buffer that is kept (and grown) across calls, so the
    // timed call does no allocation. It is freed when the process exits.
    static float* scratch = nullptr;
    static size_t capacity = 0;
    const size_t n = (size_t)passes * (KP + 1) * BN;
    if (n > capacity) {
        cudaFree(scratch);
        cudaMalloc(&scratch, n * sizeof(float));
        capacity = n;
    }
    float* Wp = scratch;
    float* cp = scratch + (size_t)passes * KP * BN;
    pack_kernel<SLOTS><<<(int)((n + 255) / 256), 256>>>(w1w, w1b, b1w, b1b, wfw, wfb, v1w, v1b, Wp, cp,
                                                        A, S, E, KP, agent_passes, passes);
    Params p{agent_qs, states, Wp, cp, v2w, v2b, q_tot, B, A, S, E, KP, agent_passes, passes};
    qmix_kernel<EP><<<(B + BM - 1) / BM, THREADS>>>(p);
}

// agent_qs, states, hyper_w1_weight, hyper_w1_bias, hyper_b1_weight, hyper_b1_bias, hyper_wf_weight, hyper_wf_bias, v1_weight, v1_bias, v2_weight, v2_bias, q_tot are device pointers
extern "C" void solve(const float* agent_qs, const float* states, const float* hyper_w1_weight,
                      const float* hyper_w1_bias, const float* hyper_b1_weight,
                      const float* hyper_b1_bias, const float* hyper_wf_weight,
                      const float* hyper_wf_bias, const float* v1_weight, const float* v1_bias,
                      const float* v2_weight, const float* v2_bias, float* q_tot, int B, int A,
                      int S, int E) {
    if (E <= 32)
        run<32>(agent_qs, states, hyper_w1_weight, hyper_w1_bias, hyper_b1_weight, hyper_b1_bias,
                hyper_wf_weight, hyper_wf_bias, v1_weight, v1_bias, v2_weight, v2_bias, q_tot, B, A, S, E);
    else
        run<64>(agent_qs, states, hyper_w1_weight, hyper_w1_bias, hyper_b1_weight, hyper_b1_bias,
                hyper_wf_weight, hyper_wf_bias, v1_weight, v1_bias, v2_weight, v2_bias, q_tot, B, A, S, E);
}
