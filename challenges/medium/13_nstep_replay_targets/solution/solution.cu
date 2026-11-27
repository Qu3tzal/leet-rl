#include <cuda_runtime.h>

// Random window starts make every sample pay ~3 random 32-byte sector reads (rewards, dones,
// bootstrap_q), the least efficient way to use DRAM. Visiting the samples in slot order lets
// neighbours share sectors and DRAM pages. That needs locality, not a sorted order: a counting
// sort into buckets of 2^shift consecutive slots (256 for the performance test) is enough, and
// costs three cheap passes over the 4-byte indices (histogram, offsets, scatter).
#define NBUCKETS 65536

// Pass 1: how many samples start in each bucket.
__global__ void count_kernel(const int* __restrict__ indices, int* __restrict__ counts, int shift,
                             int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) atomicAdd(&counts[indices[b] >> shift], 1);
}

// Pass 2: turn the counts into the first position of each bucket. A warp scans its 32 counts
// with shuffles and reserves room for all of them with one atomicAdd on a global counter. Groups
// of 32 buckets (8,192 slots) are then contiguous but placed in whatever order the atomics run:
// that keeps all the locality that matters, without a grid-wide prefix sum.
__global__ void offsets_kernel(int* __restrict__ counts, int* __restrict__ total) {
    int bucket = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int c = counts[bucket], x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {  // inclusive scan within the warp
        int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    int base = 0;
    if (lane == 31) base = atomicAdd(total, x);  // x is now the warp's total
    base = __shfl_sync(0xffffffffu, base, 31);
    counts[bucket] = base + x - c;
}

// Pass 3: each sample claims the next free position of its bucket. The order inside a bucket
// depends on the atomics, which is fine: every target is computed independently.
__global__ void scatter_kernel(const int* __restrict__ indices, int* __restrict__ cursor,
                               int* __restrict__ order, int shift, int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) order[atomicAdd(&cursor[indices[b] >> shift], 1)] = b;
}

// One thread per sample, in bucket order. It walks the window forwards and stops at the first
// done: that reward still counts, nothing after it does, and there is no bootstrap.
__global__ void targets_kernel(const float* __restrict__ rewards,
                               const unsigned char* __restrict__ dones,
                               const float* __restrict__ bootstrap_q,
                               const int* __restrict__ indices, const int* __restrict__ order,
                               float* __restrict__ targets, int n, float gamma, int C, int B) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= B) return;
    int b = order[j];
    int s = indices[b];
    float g = 0.0f, discount = 1.0f;  // discount = gamma^k, by repeated multiplication
    for (int k = 0; k < n; ++k) {
        g = fmaf(discount, rewards[s], g);
        discount *= gamma;
        if (dones[s]) {
            targets[b] = g;
            return;
        }
        if (++s == C) s = 0;  // wrap-around without a modulo
    }
    s = (s == 0 ? C : s) - 1;  // back to the window's last slot, i + n - 1
    targets[b] = fmaf(discount, bootstrap_q[s], g);
}

// rewards, dones, bootstrap_q, indices, targets are device pointers
extern "C" void solve(const float* rewards, const unsigned char* dones, const float* bootstrap_q,
                      const int* indices, float* targets, int n, float gamma, int C, int B) {
    int shift = 8;
    while (((C - 1) >> shift) >= NBUCKETS) ++shift;
    // A workspace kept across calls: allocating per call costs ~0.1 ms (cudaMallocAsync returns
    // the memory to the driver at every synchronization unless its pool is told to keep it).
    static int* workspace = nullptr;
    static size_t capacity = 0;
    size_t need = (size_t)NBUCKETS + 1 + B;
    if (need > capacity) {
        cudaFree(workspace);
        cudaMalloc(&workspace, need * sizeof(int));
        capacity = need;
    }
    int *counts = workspace, *total = workspace + NBUCKETS, *order = workspace + NBUCKETS + 1;
    cudaMemsetAsync(counts, 0, (NBUCKETS + 1) * sizeof(int), 0);  // counts and total
    int threads = 256, blocks = (B + threads - 1) / threads;
    count_kernel<<<blocks, threads>>>(indices, counts, shift, B);
    offsets_kernel<<<NBUCKETS / 1024, 1024>>>(counts, total);
    scatter_kernel<<<blocks, threads>>>(indices, counts, order, shift, B);
    targets_kernel<<<blocks, threads>>>(rewards, dones, bootstrap_q, indices, order, targets, n,
                                        gamma, C, B);
}
