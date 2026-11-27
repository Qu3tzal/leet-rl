#include <cuda_runtime.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

// The batch is cut into tasks: a strip of COLS features times a range of rows. Within a block,
// lane l of every warp owns feature (strip * COLS + l) and warp w takes rows w, w + WARPS, ...,
// so each warp load is one contiguous 128-byte segment of a row.
constexpr int COLS = 32;
constexpr int WARPS = 8;
constexpr int THREADS = COLS * WARPS;
constexpr int MAX_TASKS = 8192;

// Partial (mean, M2) of every task; its count is known from the row range.
__device__ float g_part_mean[MAX_TASKS * COLS];
__device__ float g_part_m2[MAX_TASKS * COLS];

struct Moments {
    float n, mean, m2;  // count, mean, sum of squared deviations from the mean
};

// Chan et al.'s merge of two disjoint sets of rows. Associative, so any grouping works. The
// guard matters: a warp whose row range is empty contributes n = 0, and 0 / 0 is NaN.
__device__ __forceinline__ void merge(Moments& a, float nb, float mean_b, float m2_b) {
    if (nb == 0.0f) return;
    float n = a.n + nb;
    float delta = mean_b - a.mean;
    a.mean += delta * (nb / n);
    a.m2 += m2_b + delta * delta * (a.n * nb / n);
    a.n = n;
}

// One cooperative kernel: every block is resident at once, so grid.sync() is a true grid-wide
// barrier and the three phases run in a single launch.
__global__ void __launch_bounds__(THREADS)
running_norm_kernel(const float* __restrict__ obs, float* __restrict__ mean,
                    float* __restrict__ var, float* __restrict__ count, float* __restrict__ out,
                    float clip, float eps, int B, int D, int splits, int rows_per_split) {
    cg::grid_group grid = cg::this_grid();
    __shared__ Moments warp_part[WARPS][COLS];
    const int lane = threadIdx.x % COLS, warp = threadIdx.x / COLS;
    const int tasks = (D + COLS - 1) / COLS * splits;  // task = strip * splits + split

    // Phase 1: moments of each task. Each thread runs Welford's update over its rows, the
    // block merges its 8 warps, and the result goes to the global partial arrays.
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        const int c = task / splits * COLS + lane;
        const int r0 = task % splits * rows_per_split, r1 = min(r0 + rows_per_split, B);
        Moments t = {0.0f, 0.0f, 0.0f};
        if (c < D) {
            // The loads do not depend on the running moments: unrolling lets several be in
            // flight at once while the dependent Welford chain proceeds.
#pragma unroll 4
            for (int r = r0 + warp; r < r1; r += WARPS) {
                float x = obs[(size_t)r * D + c];
                t.n += 1.0f;
                float d = x - t.mean;
                t.mean += d / t.n;
                t.m2 += d * (x - t.mean);
            }
        }
        warp_part[warp][lane] = t;
        __syncthreads();
        if (warp == 0) {
            Moments m = warp_part[0][lane];
            for (int w = 1; w < WARPS; ++w)
                merge(m, warp_part[w][lane].n, warp_part[w][lane].mean, warp_part[w][lane].m2);
            g_part_mean[task * COLS + lane] = m.mean;
            g_part_m2[task * COLS + lane] = m.m2;
        }
        __syncthreads();  // warp_part is reused by the next task
    }
    grid.sync();  // every partial is written and visible

    // Phase 2: one thread per feature merges that feature's partials into the batch moments,
    // then merges the batch into the running statistics. Each thread reads and writes only its
    // own mean[d] and var[d], so the in-place update is safe.
    const float n_old = count[0];
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x) {
        Moments batch = {0.0f, 0.0f, 0.0f};
        const int first = d / COLS * splits * COLS + d % COLS;  // task (strip, 0), lane d % COLS
        for (int s = 0; s < splits; ++s) {
            float nb = (float)min(rows_per_split, B - s * rows_per_split);
            merge(batch, nb, g_part_mean[first + s * COLS], g_part_m2[first + s * COLS]);
        }
        const float total = n_old + batch.n;
        const float mu = mean[d];
        const float delta = batch.mean - mu;
        mean[d] = mu + delta * (batch.n / total);
        var[d] = (var[d] * n_old + batch.m2 + delta * delta * (n_old * batch.n / total)) / total;
    }
    // Every thread has read the old count and every new mean and variance is written. Only now
    // may the shared count change: bumping it before this barrier would race with the reads.
    grid.sync();
    if (blockIdx.x == 0 && threadIdx.x == 0) count[0] = n_old + (float)B;

    // Phase 3: normalize. The block revisits its own tasks in reverse, and each warp its rows
    // from the last one: the data phase 1 read last is still in L2, so it is re-read first.
    // (blocks <= tasks, so every block owns at least one task.)
    for (int task = blockIdx.x + (tasks - 1 - blockIdx.x) / gridDim.x * gridDim.x; task >= 0;
         task -= gridDim.x) {
        const int c = task / splits * COLS + lane;
        const int r0 = task % splits * rows_per_split, r1 = min(r0 + rows_per_split, B);
        const int first = r0 + warp;
        if (c >= D || first >= r1) continue;
        const float mu = mean[c];
        const float inv_std = 1.0f / sqrtf(var[c] + eps);
#pragma unroll 4
        for (int r = first + (r1 - 1 - first) / WARPS * WARPS; r >= first; r -= WARPS) {
            size_t i = (size_t)r * D + c;
            float z = (obs[i] - mu) * inv_std;
            out[i] = fminf(fmaxf(z, -clip), clip);
        }
    }
}

// obs, mean, var, count, normalized are device pointers
extern "C" void solve(const float* obs, float* mean, float* var, float* count, float* normalized,
                      float clip, float eps, int B, int D) {
    // A cooperative launch must fit on the GPU all at once: at most (SMs x resident blocks
    // per SM) blocks. Query it once.
    static int max_blocks = 0;
    if (max_blocks == 0) {
        int device, sms, per_sm;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, running_norm_kernel, THREADS, 0);
        max_blocks = sms * per_sm;
    }
    // About one task per resident block: split the rows so that strips x splits ~ max_blocks.
    const int strips = (D + COLS - 1) / COLS;
    int splits = max(1, min(max_blocks / strips, MAX_TASKS / strips));
    splits = min(splits, B);
    int rows_per_split = (B + splits - 1) / splits;
    splits = (B + rows_per_split - 1) / rows_per_split;  // no empty row range
    const int blocks = min(max_blocks, strips * splits);
    void* args[] = {&obs, &mean, &var,  &count,  &normalized,    &clip,
                    &eps, &B,    &D,    &splits, &rows_per_split};
    cudaLaunchCooperativeKernel((void*)running_norm_kernel, blocks, THREADS, args, 0, 0);
}
