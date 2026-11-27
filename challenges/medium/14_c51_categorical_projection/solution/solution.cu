#include <cuda_runtime.h>

// The scatter "source j sends mass to atoms l_j and l_j + 1" becomes a gather: every output
// element (row i, target atom k) is computed by one thread, in a register, from the few sources
// that land within one atom of k. No atomics, no zero-initialization, each output written once,
// and the cross-entropy is accumulated on the way out.

constexpr int ROWS = 16;      // rows per block: a contiguous ROWS * K slice of each [B, K] tensor
constexpr int THREADS = 128;  // threads per block
constexpr int MAX_TILES = 1048576 / ROWS;  // the largest B allowed, in tiles

// One partial sum of m * log_probs per block, added up in a fixed order by finish_loss, so the
// loss is reproducible run to run (float atomics would add in a different order every time).
__device__ float tile_partials[MAX_TILES];

__global__ void __launch_bounds__(THREADS)
    c51_kernel(const float* __restrict__ next_probs, const float* __restrict__ rewards,
               const unsigned char* __restrict__ dones, const float* __restrict__ log_probs,
               float* __restrict__ projected, float gamma, float v_min, float v_max, int B, int K) {
    extern __shared__ float p[];  // the tile's next_probs, ROWS * K floats
    __shared__ float row_c[ROWS], row_g[ROWS], warp_sums[THREADS / 32];
    const int row0 = blockIdx.x * ROWS;
    const int rows = min(ROWS, B - row0);
    const int n = rows * K;
    const size_t base = (size_t)row0 * K;
    const float dz = (v_max - v_min) / (K - 1);
    const float top = (float)(K - 1);

    // The tile's rows are contiguous in memory, so the whole tile loads (and later stores) as one
    // flat, perfectly coalesced range, whatever K is. Threads then read sources from shared memory.
    for (int e = threadIdx.x; e < n; e += THREADS) p[e] = next_probs[base + e];
    // In units of atoms, source j of row i lands at b_j = clamp(c + g j, 0, K - 1) with
    // g = gamma (1 - done) and c = (r - (1 - g) v_min) / dz: an affine, nondecreasing map of j.
    if (threadIdx.x < rows) {
        const float g = dones[row0 + threadIdx.x] ? 0.0f : gamma;
        row_g[threadIdx.x] = g;
        row_c[threadIdx.x] = (rewards[row0 + threadIdx.x] - (1.0f - g) * v_min) / dz;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int e = threadIdx.x; e < n; e += THREADS) {
        const int r = e / K, k = e - r * K;
        const float g = row_g[r], c = row_c[r];
        const float* src = p + r * K;

        // Target k receives p_j max(0, 1 - |b_j - k|), so only from sources with
        // k - 1 < b_j < k + 1. Since b is monotone in j, they form a contiguous range: solve for
        // j and pad by one source on each side against rounding. The weights below are exact, so
        // a padded source just contributes 0. For gamma = 0.99 the range holds ~4 sources.
        float lo, hi;
        if (g > 0.0f) {
            lo = ceilf((k - 1 - c) / g) - 1.0f;
            hi = floorf((k + 1 - c) / g) + 1.0f;
        } else {  // no bootstrap: every source lands on clamp(c), next to at most two targets
            const bool near = fabsf(fminf(fmaxf(c, 0.0f), top) - k) < 1.0f;
            lo = near ? 0.0f : top + 1.0f;
            hi = near ? top : -1.0f;
        }
        // Sources clipped to an end of the support sit exactly on atom 0 or K - 1, however far
        // outside it their Tz was: those two targets extend their range to the end.
        if (k == 0) lo = 0.0f;
        if (k == K - 1) hi = top;
        // Clamp in float before converting: with a tiny g the bounds can be huge or infinite.
        const int j0 = (int)fminf(fmaxf(lo, 0.0f), top + 1.0f);
        const int j1 = (int)fmaxf(fminf(hi, top), -1.0f);

        float m = 0.0f;
        for (int j = j0; j <= j1; ++j) {
            const float b = fminf(fmaxf(fmaf(g, (float)j, c), 0.0f), top);
            // The hat weight is 1 when b == k exactly: there is no l == u case to get wrong.
            m = fmaf(src[j], fmaxf(0.0f, 1.0f - fabsf(b - k)), m);
        }
        projected[base + e] = m;
        acc = fmaf(m, log_probs[base + e], acc);  // fused loss: m never travels to memory and back
    }

    // Block reduction: shuffles within each warp, then the warp sums in shared memory.
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int w = 0; w < THREADS / 32; ++w) sum += warp_sums[w];
        tile_partials[blockIdx.x] = sum;
    }
}

// One block adds up the per-tile partials in a fixed tree order and applies -1 / B.
__global__ void finish_loss(float* __restrict__ loss, int num_tiles, int B) {
    __shared__ float s[1024];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_tiles; i += 1024) sum += tile_partials[i];
    s[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 512; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) loss[0] = -s[0] / B;
}

// next_probs, rewards, dones, log_probs, projected, loss are device pointers
extern "C" void solve(const float* next_probs, const float* rewards, const unsigned char* dones,
                      const float* log_probs, float* projected, float* loss, float gamma,
                      float v_min, float v_max, int B, int K) {
    const int tiles = (B + ROWS - 1) / ROWS;
    const size_t smem = (size_t)ROWS * K * sizeof(float);
    c51_kernel<<<tiles, THREADS, smem>>>(next_probs, rewards, dones, log_probs, projected, gamma,
                                         v_min, v_max, B, K);
    finish_loss<<<1, 1024>>>(loss, tiles, B);
}
