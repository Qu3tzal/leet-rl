#include <cuda_runtime.h>
#include <math.h>

// One block per MDP. The block loads its MDP's P from DRAM once, into registers, and runs all K
// backups on-chip: DRAM traffic drops from K x |P| (the reference) to |P|.
//
// Thread t of the block owns state s = t / 2 and two of its actions, 2h and 2h + 1 (h = t % 2):
// it keeps rows P[s, 2h, :] and P[s, 2h + 1, :] in 2 x 64 registers. Each iteration, every thread
// reads V_k from shared memory (all lanes read the same address: a broadcast), computes its two
// Q values with 128 FMAs, and one shuffle combines the two threads of a state for the max.
constexpr int MAX_S = 64;  // the constraints guarantee S <= 64 and A <= 4
constexpr int THREADS = 2 * MAX_S;

// 128 threads x ~170 registers: three blocks (three MDPs) per SM, so while one block waits on a
// barrier or on DRAM, the others keep the FMA units busy.
__global__ void __launch_bounds__(THREADS, 3)
    value_iteration_kernel(const float* __restrict__ P, const float* __restrict__ R,
                           float* __restrict__ V, float gamma, int K, int S, int A) {
    // V_k and V_{k+1}: double buffering needs only one barrier per iteration, because nobody
    // writes the buffer that the current iteration reads.
    __shared__ __align__(16) float v[2][MAX_S];
    const int m = blockIdx.x;
    const int s = threadIdx.x / 2, h = threadIdx.x % 2;
    const bool ok0 = s < S && 2 * h < A, ok1 = s < S && 2 * h + 1 < A;
    // The thread's two rows are adjacent in memory: 2 x S contiguous floats.
    const float* row0 = P + (((size_t)m * S + s) * A + 2 * h) * S;
    const float* row1 = row0 + S;

    // Rows padded with zeros up to 64 columns, so the dot product below is fully unrolled and
    // every register index is a compile-time constant (otherwise p[] would spill to local memory).
    float p0[MAX_S], p1[MAX_S];
    if ((S & 3) == 0) {  // rows are 16-byte aligned: vector loads
#pragma unroll
        for (int j = 0; j < MAX_S; j += 4) {
            float4 x = make_float4(0.f, 0.f, 0.f, 0.f), y = x;
            if (ok0 && j < S) x = __ldg(reinterpret_cast<const float4*>(row0 + j));
            if (ok1 && j < S) y = __ldg(reinterpret_cast<const float4*>(row1 + j));
            p0[j] = x.x, p0[j + 1] = x.y, p0[j + 2] = x.z, p0[j + 3] = x.w;
            p1[j] = y.x, p1[j + 1] = y.y, p1[j + 2] = y.z, p1[j + 3] = y.w;
        }
    } else {
#pragma unroll
        for (int j = 0; j < MAX_S; ++j) {
            p0[j] = ok0 && j < S ? __ldg(row0 + j) : 0.f;
            p1[j] = ok1 && j < S ? __ldg(row1 + j) : 0.f;
        }
    }
    // Missing actions get R = -inf, so they never win the max (a 0 would, when rewards are < 0).
    const float* r = R + ((size_t)m * S + s) * A;
    const float r0 = ok0 ? r[2 * h] : -INFINITY, r1 = ok1 ? r[2 * h + 1] : -INFINITY;
    // V_0 = 0, including the padding entries s >= S: they multiply zero columns of p, and
    // 0 x garbage could be NaN.
    for (int i = threadIdx.x; i < MAX_S; i += blockDim.x) v[0][i] = v[1][i] = 0.f;
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        const float* vin = v[k & 1];
        // Four partial sums per row: independent FMA chains the scheduler can overlap.
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#pragma unroll
        for (int j = 0; j < MAX_S; j += 4) {
            float4 x = *reinterpret_cast<const float4*>(vin + j);  // broadcast to the warp
            a0 = fmaf(p0[j], x.x, a0), a1 = fmaf(p0[j + 1], x.y, a1);
            a2 = fmaf(p0[j + 2], x.z, a2), a3 = fmaf(p0[j + 3], x.w, a3);
            b0 = fmaf(p1[j], x.x, b0), b1 = fmaf(p1[j + 1], x.y, b1);
            b2 = fmaf(p1[j + 2], x.z, b2), b3 = fmaf(p1[j + 3], x.w, b3);
        }
        float q = fmaxf(fmaf(gamma, (a0 + a1) + (a2 + a3), r0),
                        fmaf(gamma, (b0 + b1) + (b2 + b3), r1));
        q = fmaxf(q, __shfl_xor_sync(0xffffffffu, q, 1));  // max with the state's other thread
        if (h == 0 && s < S) v[(k + 1) & 1][s] = q;
        __syncthreads();  // V_{k+1} complete; V_k free to be overwritten next iteration
    }
    if (h == 0 && s < S) V[(size_t)m * S + s] = v[K & 1][s];
}

// P, R, V are device pointers
extern "C" void solve(const float* P, const float* R, float* V, float gamma, int K, int M, int S,
                      int A) {
    // Two threads per state, rounded up to whole warps (the shuffle needs full warps).
    int threads = (2 * S + 31) / 32 * 32;
    value_iteration_kernel<<<M, threads>>>(P, R, V, gamma, K, S, A);
}
