#include <cuda_runtime.h>

// Two kernels, one for each kind of work in the actor update:
//  1) per-sample work (both forward passes, then the backward pass through the critic into the
//     action): each thread takes NR samples and loops over the hidden units. All threads of a
//     warp read the same weights at the same time, so every weight load is a broadcast. The only
//     output is dL/dz2, D floats per sample: the [B, H] activations live and die in registers.
//  2) per-parameter reductions over the batch (dW = X^T delta): one thread per hidden unit,
//     holding that unit's weights and gradient accumulators in registers while the samples
//     stream through shared memory (again, every thread reads the same sample: a broadcast).
// Per-thread vectors (a state, an action, a weight column) live in registers, which requires
// compile-time sizes: the kernels are templated on bounds MS >= S and MD >= D (multiples of 4),
// with every vector zero-padded so that the padding adds nothing to any dot product.

// Copies N floats (N a multiple of 4, 16-byte aligned source) into a register array, four at a
// time through the read-only cache.
template <int N>
__device__ __forceinline__ void load_vec(const float* __restrict__ src, float* dst) {
#pragma unroll
    for (int k = 0; k < N / 4; ++k) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(src) + k);
        dst[4 * k] = v.x;
        dst[4 * k + 1] = v.y;
        dst[4 * k + 2] = v.z;
        dst[4 * k + 3] = v.w;
    }
}

// Dot product of two register vectors with four partial sums: four independent FMA chains
// instead of one long dependent chain.
template <int N>
__device__ __forceinline__ float dot(const float* x, const float* w) {
    float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < N; ++k) p[k % 4] = fmaf(x[k], w[k], p[k % 4]);
    return (p[0] + p[1]) + (p[2] + p[3]);
}

// Kernel 1 reads, for each hidden unit j, every parameter that touches j. They are scattered
// over five tensors (Wa1 and Wq1 columns are strided by H), so first pack them into one
// contiguous, zero-padded record per unit: the per-sample loop then reads it with a few
// constant-offset float4 loads instead of dozens of strided ones.
template <int MS, int MD>
struct Record {
    static constexpr int A1 = 0;               // Wa1[:, j]   actor layer 1 (MS floats)
    static constexpr int A2 = MS;              // Wa2[j, :]   actor layer 2 (MD floats)
    static constexpr int QS = MS + MD;         // Wq1[:S, j]  critic layer 1, state rows
    static constexpr int QA = 2 * MS + MD;     // Wq1[S:, j]  critic layer 1, action rows
    static constexpr int BIAS = 2 * MS + 2 * MD;  // ba1[j], bq1[j], wq2[j], 0
    static constexpr int SIZE = BIAS + 4;
};

template <int MS, int MD>
__global__ void pack_kernel(const float* __restrict__ Wa1, const float* __restrict__ ba1,
                            const float* __restrict__ Wa2, const float* __restrict__ Wq1,
                            const float* __restrict__ bq1, const float* __restrict__ wq2,
                            float* __restrict__ pack, int S, int D, int H) {
    using R = Record<MS, MD>;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * R::SIZE) return;
    const int j = idx / R::SIZE, k = idx % R::SIZE;
    float v = 0.0f;
    if (k < R::A2) {
        if (k < S) v = Wa1[k * H + j];
    } else if (k < R::QS) {
        if (k - R::A2 < D) v = Wa2[j * D + (k - R::A2)];
    } else if (k < R::QA) {
        if (k - R::QS < S) v = Wq1[(k - R::QS) * H + j];
    } else if (k < R::BIAS) {
        if (k - R::QA < D) v = Wq1[(S + k - R::QA) * H + j];
    } else if (k == R::BIAS) {
        v = ba1[j];
    } else if (k == R::BIAS + 1) {
        v = bq1[j];
    } else if (k == R::BIAS + 2) {
        v = wq2[j];
    }
    pack[idx] = v;
}

template <int MS, int MD, int NR>
__global__ void per_sample_kernel(const float* __restrict__ states, const float* __restrict__ pack,
                                  const float* __restrict__ ba2, const float* __restrict__ bq2,
                                  float* __restrict__ dz2, float* __restrict__ actor_loss,
                                  float max_action, int B, int S, int D, int H) {
    using Rec = Record<MS, MD>;
    // Each thread handles NR samples, b0 + r * blockDim.x for r < NR: every weight it loads
    // then feeds NR FMAs. A warp-wide broadcast still delivers a copy of the weight to each of
    // the 32 threads, and that delivery (128 bytes per clock per SM) is the bottleneck with one
    // sample per thread; reusing each delivered weight NR times divides that traffic by NR.
    const int b0 = blockIdx.x * blockDim.x * NR + threadIdx.x;
    float s[NR][MS];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int b = b0 + r * blockDim.x;
#pragma unroll
        for (int i = 0; i < MS; ++i) s[r][i] = (b < B && i < S) ? states[(size_t)b * S + i] : 0.0f;
    }

    // Actor forward: z2 = relu(s Wa1 + ba1) Wa2 + ba2, one hidden unit at a time.
    float z2[NR][MD];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int d = 0; d < MD; ++d) z2[r][d] = d < D ? ba2[d] : 0.0f;
    for (int j = 0; j < H; ++j) {
        const float* rec = pack + (size_t)j * Rec::SIZE;
        float w1[MS], w2[MD];
        load_vec<MS>(rec + Rec::A1, w1);
        load_vec<MD>(rec + Rec::A2, w2);
        const float b1 = __ldg(rec + Rec::BIAS);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float h = fmaxf(dot<MS>(s[r], w1) + b1, 0.0f);
#pragma unroll
            for (int d = 0; d < MD; ++d) z2[r][d] = fmaf(h, w2[d], z2[r][d]);
        }
    }
    float u[NR][MD], a[NR][MD];  // tanh(z2) and the action mu(s); 0 in the padding
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int d = 0; d < MD; ++d) {
            u[r][d] = tanhf(z2[r][d]);
            a[r][d] = max_action * u[r][d];
        }

    // Critic forward and backward to the action, one hidden unit at a time:
    // zq_j = s . Wq1[:S, j] + a . Wq1[S:, j] + bq1[j] (no [s, a] concatenation), and
    // dQ/da = sum_j relu'(zq_j) wq2[j] Wq1[S:, j], the deterministic policy gradient.
    float g[NR][MD], q[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        q[r] = 0.0f;
#pragma unroll
        for (int d = 0; d < MD; ++d) g[r][d] = 0.0f;
    }
    for (int j = 0; j < H; ++j) {
        const float* rec = pack + (size_t)j * Rec::SIZE;
        float wq_s[MS], wq_a[MD];
        load_vec<MS>(rec + Rec::QS, wq_s);
        load_vec<MD>(rec + Rec::QA, wq_a);
        const float4 bias = __ldg(reinterpret_cast<const float4*>(rec + Rec::BIAS));
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float zq = dot<MS>(s[r], wq_s) + dot<MD>(a[r], wq_a) + bias.y;
            q[r] = fmaf(fmaxf(zq, 0.0f), bias.z, q[r]);
            const float gate = zq > 0.0f ? bias.z : 0.0f;  // relu'(zq) * wq2[j], relu'(0) = 0
#pragma unroll
            for (int d = 0; d < MD; ++d) g[r][d] = fmaf(gate, wq_a[d], g[r][d]);
        }
    }

    // Fused epilogue: L = -mean Q, so dL/da = -g / B; then through a = max_action * tanh(z2).
    const float coef = -max_action / B;
    float q_sum = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int b = b0 + r * blockDim.x;
        if (b < B) {
            q_sum += q[r];
#pragma unroll
            for (int d = 0; d < MD; ++d)
                if (d < D) dz2[(size_t)b * D + d] = coef * (1.0f - u[r][d] * u[r][d]) * g[r][d];
        }
    }

    // Loss: reduce q over the block (warp shuffles, then one value per warp), one atomic per
    // block. actor_loss starts at 0, and block 0 also adds the constant -bq2.
    __shared__ float warp_sums[32];
    for (int off = 16; off > 0; off >>= 1) q_sum += __shfl_down_sync(0xffffffffu, q_sum, off);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = q_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) total += warp_sums[w];
        atomicAdd(actor_loss, -total / B - (blockIdx.x == 0 ? bq2[0] : 0.0f));
    }
}

constexpr int ROWS = 32;  // samples staged in shared memory at a time by kernel 2

template <int MS, int MD>
__global__ void weight_grad_kernel(const float* __restrict__ states, const float* __restrict__ Wa1,
                                   const float* __restrict__ ba1, const float* __restrict__ Wa2,
                                   const float* __restrict__ dz2, float* __restrict__ grad_Wa1,
                                   float* __restrict__ grad_ba1, float* __restrict__ grad_Wa2,
                                   float* __restrict__ grad_ba2, int B, int S, int D, int H,
                                   int rows_per_block) {
    // Thread j owns hidden unit j: column j of Wa1, row j of Wa2, and their gradients.
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const bool unit = j < H;
    float w1[MS], w2[MD], acc1[MS], acc2[MD], acc_b1 = 0.0f, acc_b2 = 0.0f;
    const float b1 = unit ? ba1[j] : 0.0f;
#pragma unroll
    for (int i = 0; i < MS; ++i) {
        w1[i] = (unit && i < S) ? Wa1[i * H + j] : 0.0f;  // coalesced: consecutive j
        acc1[i] = 0.0f;
    }
#pragma unroll
    for (int d = 0; d < MD; ++d) {
        w2[d] = (unit && d < D) ? Wa2[j * D + d] : 0.0f;
        acc2[d] = 0.0f;
    }

    // Each staged row is zero-padded to MS (or MD) floats and 16-byte aligned, so every thread
    // reads it with float4 broadcasts.
    __shared__ __align__(16) float s_tile[ROWS][MS];
    __shared__ __align__(16) float g_tile[ROWS][MD];
    const int begin = blockIdx.y * rows_per_block;
    const int end = min(B, begin + rows_per_block);
    for (int r0 = begin; r0 < end; r0 += ROWS) {
        const int n = min(ROWS, end - r0);
        for (int k = threadIdx.x; k < ROWS * MS; k += blockDim.x) {
            const int r = k / MS, i = k % MS;
            s_tile[r][i] = (r < n && i < S) ? states[(size_t)(r0 + r) * S + i] : 0.0f;
        }
        for (int k = threadIdx.x; k < ROWS * MD; k += blockDim.x) {
            const int r = k / MD, d = k % MD;
            g_tile[r][d] = (r < n && d < D) ? dz2[(size_t)(r0 + r) * D + d] : 0.0f;
        }
        __syncthreads();
        for (int r = 0; r < n; ++r) {
            float sr[MS], gr[MD];
#pragma unroll
            for (int k = 0; k < MS / 4; ++k) {
                const float4 v = reinterpret_cast<const float4*>(s_tile[r])[k];
                sr[4 * k] = v.x, sr[4 * k + 1] = v.y, sr[4 * k + 2] = v.z, sr[4 * k + 3] = v.w;
            }
#pragma unroll
            for (int k = 0; k < MD / 4; ++k) {
                const float4 v = reinterpret_cast<const float4*>(g_tile[r])[k];
                gr[4 * k] = v.x, gr[4 * k + 1] = v.y, gr[4 * k + 2] = v.z, gr[4 * k + 3] = v.w;
            }
            // Recompute this sample's pre-activation (S FMAs) instead of storing [B, H] of them.
            const float z = dot<MS>(sr, w1) + b1;
            const float dz1 = z > 0.0f ? dot<MD>(gr, w2) : 0.0f;  // relu'(z1), relu'(0) = 0
            const float h = fmaxf(z, 0.0f);
            acc_b1 += dz1;
#pragma unroll
            for (int i = 0; i < MS; ++i) acc1[i] = fmaf(sr[i], dz1, acc1[i]);
#pragma unroll
            for (int d = 0; d < MD; ++d) acc2[d] = fmaf(h, gr[d], acc2[d]);
            if (threadIdx.x < MD) acc_b2 += g_tile[r][threadIdx.x];
        }
        __syncthreads();
    }

    // Finish the reduction over the row slices: one atomic per gradient element per block.
    if (unit) {
#pragma unroll
        for (int i = 0; i < MS; ++i)
            if (i < S) atomicAdd(&grad_Wa1[i * H + j], acc1[i]);
#pragma unroll
        for (int d = 0; d < MD; ++d)
            if (d < D) atomicAdd(&grad_Wa2[j * D + d], acc2[d]);
        atomicAdd(&grad_ba1[j], acc_b1);
    }
    if (blockIdx.x == 0 && threadIdx.x < D) atomicAdd(&grad_ba2[threadIdx.x], acc_b2);
}

template <int MS, int MD, int NR>
static void launch(const float* states, const float* Wa1, const float* ba1, const float* Wa2,
                   const float* ba2, const float* Wq1, const float* bq1, const float* wq2,
                   const float* bq2, float* actor_loss, float* grad_Wa1, float* grad_ba1,
                   float* grad_Wa2, float* grad_ba2, float max_action, int B, int S, int D, int H) {
    using R = Record<MS, MD>;
    // Scratch: the packed records, then dL/dz2 (D floats per sample). Allocating device memory
    // costs far more than this whole update, so keep one buffer across calls and only grow it.
    // (cudaMallocAsync is no cure by default: its pool hands memory back at every synchronize.)
    static float* scratch = nullptr;
    static size_t capacity = 0;
    const size_t need = (size_t)H * R::SIZE + (size_t)B * D;
    if (need > capacity) {
        cudaFree(scratch);  // synchronizes, so no queued kernel still uses the old buffer
        cudaMalloc(&scratch, sizeof(float) * need);
        capacity = need;
    }
    float* pack = scratch;
    float* dz2 = scratch + (size_t)H * R::SIZE;

    const int n_pack = H * R::SIZE;
    pack_kernel<MS, MD><<<(n_pack + 255) / 256, 256>>>(Wa1, ba1, Wa2, Wq1, bq1, wq2, pack, S, D, H);
    const int threads = 64, per_block = threads * NR;
    per_sample_kernel<MS, MD, NR><<<(B + per_block - 1) / per_block, threads>>>(
        states, pack, ba2, bq2, dz2, actor_loss, max_action, B, S, D, H);

    // Enough row slices for ~1,024 warps in flight; each slice a multiple of ROWS samples.
    const int unit_threads = 128;
    const int unit_blocks = (H + unit_threads - 1) / unit_threads;
    int slices = (1024 * 32) / (unit_blocks * unit_threads);
    slices = max(1, min(slices, (B + ROWS - 1) / ROWS));
    const int rows_per_block = ((B + slices - 1) / slices + ROWS - 1) / ROWS * ROWS;
    const dim3 grid(unit_blocks, (B + rows_per_block - 1) / rows_per_block);
    weight_grad_kernel<MS, MD><<<grid, unit_threads>>>(states, Wa1, ba1, Wa2, dz2, grad_Wa1,
                                                       grad_ba1, grad_Wa2, grad_ba2, B, S, D, H,
                                                       rows_per_block);
}

// states, Wa1, ba1, Wa2, ba2, Wq1, bq1, wq2, bq2, actor_loss, grad_Wa1, grad_ba1, grad_Wa2, grad_ba2 are device pointers
extern "C" void solve(const float* states, const float* Wa1, const float* ba1, const float* Wa2,
                      const float* ba2, const float* Wq1, const float* bq1, const float* wq2,
                      const float* bq2, float* actor_loss, float* grad_Wa1, float* grad_ba1,
                      float* grad_Wa2, float* grad_ba2, float max_action, int B, int S, int D,
                      int H) {
    // The outputs arrive full of garbage, and both kernels accumulate into them with atomics.
    cudaMemsetAsync(actor_loss, 0, sizeof(float));
    cudaMemsetAsync(grad_Wa1, 0, sizeof(float) * S * H);
    cudaMemsetAsync(grad_ba1, 0, sizeof(float) * H);
    cudaMemsetAsync(grad_Wa2, 0, sizeof(float) * H * D);
    cudaMemsetAsync(grad_ba2, 0, sizeof(float) * D);
    // Small networks get small register arrays; MuJoCo-sized ones (S <= 24, D <= 8) a tight
    // fit; anything larger the general (slower, register-spilling) instantiation.
    if (S <= 8 && D <= 8)
        launch<8, 8, 2>(states, Wa1, ba1, Wa2, ba2, Wq1, bq1, wq2, bq2, actor_loss, grad_Wa1,
                     grad_ba1, grad_Wa2, grad_ba2, max_action, B, S, D, H);
    else if (S <= 24 && D <= 8)
        launch<24, 8, 2>(states, Wa1, ba1, Wa2, ba2, Wq1, bq1, wq2, bq2, actor_loss, grad_Wa1,
                      grad_ba1, grad_Wa2, grad_ba2, max_action, B, S, D, H);
    else
        launch<128, 32, 1>(states, Wa1, ba1, Wa2, ba2, Wq1, bq1, wq2, bq2, actor_loss, grad_Wa1,
                        grad_ba1, grad_Wa2, grad_ba2, max_action, B, S, D, H);
}
