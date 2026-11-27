#include <cuda_runtime.h>

constexpr int MAX_B = 4096;    // the constraints' largest batch
constexpr int MAX_M = 256;     // the constraints' largest number of target samples
constexpr int REDUCE_THREADS = 1024;

// One partial sum per batch row. A static buffer avoids allocating scratch memory on every call.
__device__ float g_row_loss[MAX_B];

__device__ float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

// Sums x over the block (blockDim.x a multiple of 32); the result is valid in thread 0.
__device__ float block_sum(float x) {
    __shared__ float warp_totals[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = warp_sum(x);
    if (lane == 0) warp_totals[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < blockDim.x / 32 ? warp_totals[lane] : 0.0f;
        x = warp_sum(x);
    }
    return x;
}

// One block per batch row, one thread per predicted quantile i. The row's M targets are staged in
// shared memory once; every thread then walks all of them, and since the whole warp reads the same
// target at the same time, each read is a single broadcast. Nothing pairwise touches DRAM.
__global__ void quantile_huber_rows(const float* __restrict__ pred, const float* __restrict__ taus,
                                    const float* __restrict__ target, float kappa, int N, int M) {
    __shared__ __align__(16) float z[MAX_M];
    const int b = blockIdx.x, i = threadIdx.x;
    for (int j = threadIdx.x; j < M; j += blockDim.x) z[j] = target[(size_t)b * M + j];
    __syncthreads();

    float s = 0.0f;
    if (i < N) {
        const float p = pred[(size_t)b * N + i];
        const float w_above = taus[(size_t)b * N + i], w_below = 1.0f - w_above;
        auto pair = [&](float zj) {
            const float u = zj - p, a = fabsf(u);
            // Branch-free Huber: with q = min(|u|, kappa), q * (|u| - q / 2) is u^2 / 2 when
            // |u| <= kappa and kappa * (|u| - kappa / 2) otherwise.
            const float q = fminf(a, kappa);
            s = fmaf(u < 0.0f ? w_below : w_above, q * fmaf(-0.5f, q, a), s);
        };
        // Four targets per 128-bit shared-memory load, then the M % 4 leftovers.
        const float4* z4 = reinterpret_cast<const float4*>(z);
        const int M4 = M / 4;
#pragma unroll 4
        for (int j = 0; j < M4; ++j) {
            const float4 v = z4[j];
            pair(v.x);
            pair(v.y);
            pair(v.z);
            pair(v.w);
        }
        for (int j = 4 * M4; j < M; ++j) pair(z[j]);
    }
    // s sums M terms; the tree over the block keeps the row's N * M terms out of one long chain.
    s = block_sum(s);
    if (threadIdx.x == 0) g_row_loss[b] = s;
}

// The batch mean: a second, deterministic tree reduction over the B row sums, scaled by
// 1 / (kappa * M * B) for the mean over targets, the 1 / kappa and the mean over the batch.
__global__ void reduce_rows(float* __restrict__ loss, float scale, int B) {
    float s = 0.0f;
    for (int b = threadIdx.x; b < B; b += blockDim.x) s += g_row_loss[b];
    s = block_sum(s);
    if (threadIdx.x == 0) loss[0] = s * scale;
}

// pred, taus, target, loss are device pointers
extern "C" void solve(const float* pred, const float* taus, const float* target, float* loss,
                      float kappa, int B, int N, int M) {
    const int threads = (N + 31) / 32 * 32;
    quantile_huber_rows<<<B, threads>>>(pred, taus, target, kappa, N, M);
    reduce_rows<<<1, REDUCE_THREADS>>>(loss, 1.0f / (kappa * (float)M * (float)B), B);
}
