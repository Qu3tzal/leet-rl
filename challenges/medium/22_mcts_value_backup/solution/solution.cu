#include <cuda_runtime.h>

// One block backs up 32 simulations, one per lane. It first copies their 32 rows of `paths` into
// shared memory with coalesced loads; then its 8 warps split the columns between them (warp w
// takes depths w, w + 8, w + 16, ...), so a block works on 8 levels of the tree at once instead of
// walking 48 levels one after the other. In each column, the lanes whose paths hold the same node
// (all 32 of them at the root) first add up their updates, and one leader lane per node issues the
// atomics: the root receives B / 32 atomics instead of B.

constexpr int WARPS = 8;
constexpr unsigned FULL = 0xffffffffu;

__global__ void __launch_bounds__(32 * WARPS)
    backup_kernel(int* __restrict__ visit_counts, float* __restrict__ value_sums,
                  const int* __restrict__ paths, const float* __restrict__ leaf_values, int B,
                  int D) {
    extern __shared__ int tile[];  // 32 rows of D | 1 ints
    // An odd row stride (D | 1: D itself if odd, else D + 1) puts the 32 entries of a column in
    // 32 different banks.
    const int stride = D | 1;
    const int first = blockIdx.x * 32;
    const int rows = min(32, B - first);
    // The block's rows are contiguous in memory: consecutive threads copy consecutive ints.
    const int* src = paths + (size_t)first * D;
    for (int i = threadIdx.x; i < rows * D; i += 32 * WARPS) {
        int r = i / D;
        tile[r * stride + (i - r * D)] = src[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int* row = tile + lane * stride;
    // Lanes past the end of the batch keep leaf = -1: they join the warp intrinsics below but
    // never update anything.
    int leaf = -1;
    float even = 0.0f;  // the update at even depths, (-1)^leaf * v: depth k adds (-1)^k * even
    if (lane < rows) {
        // The padding is a suffix of the row, so the leaf column (the last non-negative entry)
        // can be found by binary search: row[lo] >= 0 always, and hi is D or a padding column.
        int lo = 0, hi = D;
        while (hi - lo > 1) {
            int mid = (lo + hi) / 2;
            if (row[mid] >= 0)
                lo = mid;
            else
                hi = mid;
        }
        leaf = lo;
        float v = leaf_values[first + lane];
        even = (leaf & 1) ? -v : v;
    }
    const int depth = __reduce_max_sync(FULL, leaf);  // the deepest leaf of the 32 paths

    for (int k = warp; k <= depth; k += WARPS) {
        const bool on = k <= leaf;
        const unsigned active = __ballot_sync(FULL, on);
        if (!on) continue;
        const int node = row[k];
        const float x = (k & 1) ? -even : even;
        // The lanes holding the same node, as a bit mask (identical in all of them).
        const unsigned peers = __match_any_sync(active, node);
        const int leader = __ffs(peers) - 1;  // the group's lowest lane
        float sum;
        if (peers == FULL) {
            // The whole warp is on one node (the root, and usually the next few levels): a
            // butterfly reduction. This branch is warp-uniform: either every lane sees a full
            // mask or none does.
            sum = x;
            for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_xor_sync(FULL, sum, offset);
        } else {
            // Groups of any shape: every leader collects its peers' updates one at a time. All
            // active lanes take part in every shuffle, and the loop runs as many times as the
            // largest group has members (once, deep in the tree, where paths no longer meet).
            unsigned todo = lane == leader ? peers : 0u;
            sum = 0.0f;
            while (__any_sync(active, todo)) {
                int from = todo ? __ffs(todo) - 1 : lane;
                float y = __shfl_sync(active, x, from);
                if (todo) {
                    sum += y;
                    todo &= todo - 1;
                }
            }
        }
        if (lane == leader) {
            // The results are unused, so these compile to fire-and-forget RED instructions.
            atomicAdd(&value_sums[node], sum);
            atomicAdd(&visit_counts[node], __popc(peers));
        }
    }
}

// visit_counts, value_sums, paths, leaf_values are device pointers
extern "C" void solve(int* visit_counts, float* value_sums, const int* paths,
                      const float* leaf_values, int M, int B, int D) {
    size_t smem = 32 * (D | 1) * sizeof(int);  // at most 8.3 KB for D = 64
    backup_kernel<<<(B + 31) / 32, 32 * WARPS, smem>>>(visit_counts, value_sums, paths,
                                                       leaf_values, B, D);
}
