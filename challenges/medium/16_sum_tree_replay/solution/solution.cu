#include <cuda_runtime.h>

// Phase 1a, one thread per update: write the leaf, then add (new - old) to every ancestor at or
// below level `dense` (node index >= top = 2^dense). Integer atomicAdd is exact and commutative, so
// sibling updates may land in any order. The return value is unused, so this compiles to RED:
// fire-and-forget, the thread does not wait for it.
__global__ void update_kernel(int* __restrict__ tree, const int* __restrict__ update_indices,
                              const int* __restrict__ new_priorities, int C, int U, int top) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= U) return;
    int node = C + update_indices[i];
    int p = new_priorities[i];
    int delta = p - tree[node];  // slots are distinct: no other thread touches this leaf
    tree[node] = p;
    if (delta == 0) return;
    for (node >>= 1; node >= top; node >>= 1) atomicAdd(tree + node, delta);
}

// Phase 1b: recompute every node above the `width` nodes stored at [width, 2 * width). Each block
// of 1,024 threads owns up to REBUILD consecutive nodes of that level and reduces them pairwise in
// shared memory, writing each level it produces, down to the root of its subtree (11 levels).
constexpr int REBUILD = 2048;
__global__ void rebuild_kernel(int* __restrict__ tree, int width) {
    __shared__ int s[REBUILD / 2];
    int tid = threadIdx.x;
    int n = min(width, REBUILD) / 2;          // this block's nodes in the parent level
    int w = width / 2;                        // that level occupies [w, 2w)
    int first = blockIdx.x * (REBUILD / 2);   // this block's first node in it, relative to w
    int v = 0;
    if (tid < n) {
        int2 c = reinterpret_cast<const int2*>(tree + 2 * (w + first))[tid];  // both children
        v = c.x + c.y;
        tree[w + first + tid] = v;
        s[tid] = v;
    }
    while (n > 1) {  // the same trip count for the whole block, so __syncthreads is safe
        n /= 2, w /= 2, first /= 2;
        __syncthreads();
        if (tid < n) v = s[2 * tid] + s[2 * tid + 1];
        __syncthreads();
        if (tid < n) {
            s[tid] = v;
            tree[w + first + tid] = v;
        }
    }
}

// Phase 2, one thread per target, descending two levels per load. In heap order the four
// grandchildren of node n are tree[4n .. 4n + 3], one aligned 16-byte int4, and the left child's
// sum is the sum of the first two. That halves the chain of dependent loads, which is what bounds
// a descent (each level must wait for the previous one).
__global__ void sample_kernel(const int* __restrict__ tree, const int* __restrict__ targets,
                              int* __restrict__ indices, int C, int B, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    int t = targets[i], node = 1;
    if (depth & 1) {  // an odd number of levels: take one binary step first
        int left = tree[2];
        bool right = t >= left;
        t -= right ? left : 0;
        node = 2 + right;
    }
    const int4* quads = reinterpret_cast<const int4*>(tree);  // quads[n] = tree[4n .. 4n + 3]
    while (node < C) {
        int4 g = __ldg(quads + node);
        int left = g.x + g.y;  // the left child 2n
        bool r1 = t >= left;   // go to child 2n + r1
        t -= r1 ? left : 0;
        int left2 = r1 ? g.z : g.x;  // that child's left child
        bool r2 = t >= left2;
        t -= r2 ? left2 : 0;
        node = 4 * node + 2 * r1 + r2;
    }
    indices[i] = node - C;
}

static int ceil_log2(int x) {
    int k = 0;
    while ((1 << k) < x) ++k;
    return k;
}

// tree, update_indices, new_priorities, targets, indices are device pointers
extern "C" void solve(int* tree, const int* update_indices, const int* new_priorities,
                      const int* targets, int* indices, int C, int U, int B) {
    int depth = ceil_log2(C);  // C is a power of two
    if (U > 0) {
        // Level d has 2^d nodes. Once 2^d <= U, almost every node there is an ancestor of many
        // updates, and atomics on it would serialize (65,536 on the root alone). So deltas go up
        // with atomics only through the deep levels, where paths are disjoint, and the top
        // `dense` levels (2^dense - 1 nodes) are recomputed from level `dense`, contention-free.
        int dense = ceil_log2(U) < depth ? ceil_log2(U) : depth;
        update_kernel<<<(U + 255) / 256, 256>>>(tree, update_indices, new_priorities, C, U,
                                                1 << dense);
        for (int width = 1 << dense; width > 1; width /= REBUILD)
            rebuild_kernel<<<(width + REBUILD - 1) / REBUILD, REBUILD / 2>>>(tree, width);
    }
    sample_kernel<<<(B + 255) / 256, 256>>>(tree, targets, indices, C, B, depth);
}
