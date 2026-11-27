#include <cuda_runtime.h>

constexpr int THREADS = 512;
constexpr int MAX_SLICE = 16384;  // A * P <= 16,384: one state's Jacobian slice is <= 64 KB
constexpr int MAX_P = 8192;
constexpr int SLICE_VEC_PER_THREAD = MAX_SLICE / 4 / THREADS;  // float4 prefetch registers
constexpr int COLS_PER_THREAD = MAX_P / THREADS;               // accumulator registers

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// z += sum over this block's states of J_b^T (diag(p_b) - p_b p_b^T) J_b d (scaled later).
// One block per SM, each owning a contiguous range of states, walked backwards when `reverse`.
// Per state, the [A, P] slice goes through shared memory once and serves both products:
//   u = J_b d (one warp per row), w = p * u - p (p . u), then J_b^T w (one thread per column).
// Each thread accumulates its columns of J^T w across all of the block's states in registers,
// so z sees one atomic add per column per block.
__global__ void __launch_bounds__(THREADS, 1)
fvp_kernel(const float* __restrict__ jac, const float* __restrict__ probs,
           const float* __restrict__ d, float* __restrict__ z, int B, int A, int P,
           int states_per_block, int reverse) {
    extern __shared__ float smem[];
    const int n = A * P;
    float* Js = smem;                    // the current state's slice
    float* ds = Js + ((n + 3) & ~3);     // the search direction, staged once
    float* us = ds + P;                  // u, then w (A <= 64 values)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int first = blockIdx.x * states_per_block;
    const int count = min(states_per_block, B - first);
    for (int j = tid; j < P; j += THREADS) ds[j] = d[j];

    float acc[COLS_PER_THREAD];
#pragma unroll
    for (int k = 0; k < COLS_PER_THREAD; ++k) acc[k] = 0.0f;

    // The next state's slice is loaded into registers while the current one is processed from
    // shared memory, so DRAM keeps streaming during the arithmetic. 16-byte loads when every
    // slice starts 16-byte aligned (A * P a multiple of 4). __ldcg caches in L2 only: L2 is
    // where the data is reused (see solve), and L1 is mostly given to shared memory anyway.
    const bool vec = (n % 4) == 0;
    float4 next[SLICE_VEC_PER_THREAD];
    auto state = [&](int i) { return reverse ? first + count - 1 - i : first + i; };
    auto prefetch = [&](int i) {
        const float* src = jac + (size_t)state(i) * n;
#pragma unroll
        for (int k = 0; k < SLICE_VEC_PER_THREAD; ++k) {
            int idx = 4 * (tid + k * THREADS);
            if (vec) {
                if (idx < n) next[k] = __ldcg(reinterpret_cast<const float4*>(src + idx));
            } else {
                next[k].x = idx < n ? __ldcg(src + idx) : 0.0f;
                next[k].y = idx + 1 < n ? __ldcg(src + idx + 1) : 0.0f;
                next[k].z = idx + 2 < n ? __ldcg(src + idx + 2) : 0.0f;
                next[k].w = idx + 3 < n ? __ldcg(src + idx + 3) : 0.0f;
            }
        }
    };

    if (count > 0) prefetch(0);
    for (int i = 0; i < count; ++i) {
        const int b = state(i);
        __syncthreads();  // everyone is done with the previous slice
#pragma unroll
        for (int k = 0; k < SLICE_VEC_PER_THREAD; ++k) {
            int idx = 4 * (tid + k * THREADS);
            if (idx < n) reinterpret_cast<float4*>(Js)[idx / 4] = next[k];
        }
        __syncthreads();
        if (i + 1 < count) prefetch(i + 1);  // in flight during the arithmetic below

        // u_a = J_b[a, :] . d, one warp per row (consecutive lanes, consecutive banks).
        for (int a = warp; a < A; a += THREADS / 32) {
            float s = 0.0f;
#pragma unroll 8
            for (int j = lane; j < P; j += 32) s += Js[a * P + j] * ds[j];
            s = warp_sum(s);
            if (lane == 0) us[a] = s;
        }
        __syncthreads();
        // w = p * u - p (p . u), by one warp (A <= 64: two actions per lane).
        if (warp == 0) {
            const float* p = probs + (size_t)b * A;
            float p0 = lane < A ? p[lane] : 0.0f;
            float p1 = lane + 32 < A ? p[lane + 32] : 0.0f;
            float pu0 = lane < A ? p0 * us[lane] : 0.0f;
            float pu1 = lane + 32 < A ? p1 * us[lane + 32] : 0.0f;
            float s = warp_sum(pu0 + pu1);
            if (lane < A) us[lane] = pu0 - p0 * s;
            if (lane + 32 < A) us[lane + 32] = pu1 - p1 * s;
        }
        __syncthreads();
        // J_b^T w, one thread per column.
#pragma unroll
        for (int k = 0; k < COLS_PER_THREAD; ++k) {
            int j = tid + k * THREADS;
            if (j < P) {
                float s = 0.0f;
#pragma unroll 8
                for (int a = 0; a < A; ++a) s += us[a] * Js[a * P + j];
                acc[k] += s;
            }
        }
    }
    if (count > 0) {
#pragma unroll
        for (int k = 0; k < COLS_PER_THREAD; ++k) {
            int j = tid + k * THREADS;
            if (j < P) atomicAdd(z + j, acc[k]);
        }
    }
}

__device__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[32] = v;
    }
    __syncthreads();
    v = red[32];
    __syncthreads();
    return v;
}

// scalars = [rho, threshold] stay in device memory: the host never reads them.
__global__ void cg_init_kernel(const float* __restrict__ g, float* x, float* r, float* d, float* z,
                               float* scalars, int P) {
    __shared__ float red[33];
    float s = 0.0f;
    for (int j = threadIdx.x; j < P; j += blockDim.x) {
        float v = g[j];
        x[j] = 0.0f;
        r[j] = v;
        d[j] = v;
        z[j] = 0.0f;
        s += v * v;
    }
    s = block_sum(s, red);
    if (threadIdx.x == 0) {
        scalars[0] = s;
        scalars[1] = 1e-20f * s;
    }
}

// One CG iteration after the product, in one block. Each thread touches the same elements in
// every loop, so only the two reductions need synchronization.
__global__ void cg_step_kernel(float* z, float* x, float* r, float* d, float* scalars,
                               float damping, float inv_B, int P) {
    __shared__ float red[33];
    const float rho = scalars[0];
    const bool active = rho > scalars[1];  // once stopped, alpha = 0 and rho is pinned to 0
    float dz = 0.0f;
    for (int j = threadIdx.x; j < P; j += blockDim.x) {
        float zj = z[j] * inv_B + damping * d[j];  // (F + damping I) d
        z[j] = zj;
        dz += d[j] * zj;
    }
    dz = block_sum(dz, red);
    const float alpha = active ? rho / dz : 0.0f;
    float rr = 0.0f;
    for (int j = threadIdx.x; j < P; j += blockDim.x) {
        x[j] += alpha * d[j];
        float rj = r[j] - alpha * z[j];
        r[j] = rj;
        rr += rj * rj;
    }
    rr = block_sum(rr, red);
    const float rho_new = active ? rr : 0.0f;
    const float beta = active ? rho_new / rho : 0.0f;
    for (int j = threadIdx.x; j < P; j += blockDim.x) {
        d[j] = r[j] + beta * d[j];
        z[j] = 0.0f;  // ready for the next product's atomics
    }
    if (threadIdx.x == 0) scalars[0] = rho_new;
}

// jac, probs, g, x are device pointers
extern "C" void solve(const float* jac, const float* probs, const float* g, float* x, float damping,
                      int iters, int B, int A, int P) {
    // Device queries and the shared-memory opt-in (above 48 KB) are done once.
    static int sms = 0;
    if (!sms) {
        int device;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        cudaFuncSetAttribute(fvp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (MAX_SLICE + MAX_P + 64) * (int)sizeof(float));
    }
    // Scratch for r, d, z and the scalars, kept across calls. Allocating per call is a trap:
    // cudaMallocAsync from the default pool returns the memory at every synchronization and
    // then takes ~0.5 ms to map it again, half the run time here.
    static float* scratch = nullptr;
    static size_t capacity = 0;
    size_t need = 3 * (size_t)P + 2;
    if (need > capacity) {
        cudaFree(scratch);
        cudaMalloc(&scratch, need * sizeof(float));
        capacity = need;
    }
    float *r = scratch, *d = scratch + P, *z = scratch + 2 * P, *scalars = scratch + 3 * P;

    // One block per SM: all blocks run at once, each streaming its share of J. Reversing the
    // walk on odd iterations starts every block on the states it read last, still in L2.
    int per_block = (B + sms - 1) / sms;
    int blocks = (B + per_block - 1) / per_block;
    size_t smem = (size_t)(((A * P + 3) & ~3) + P + 64) * sizeof(float);
    cg_init_kernel<<<1, 1024>>>(g, x, r, d, z, scalars, P);
    for (int it = 0; it < iters; ++it) {
        fvp_kernel<<<blocks, THREADS, smem>>>(jac, probs, d, z, B, A, P, per_block, it & 1);
        cg_step_kernel<<<1, 1024>>>(z, x, r, d, scalars, damping, 1.0f / B, P);
    }
}
