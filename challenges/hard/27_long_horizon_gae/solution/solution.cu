#include <cuda_runtime.h>
#include <cuda/atomic>

// Single-pass reverse scan with decoupled look-back (Merrill & Garland, 2016).
//
// Step t is the affine map f_t(x) = d_t + c_t * x, and A_t = (f_t o f_{t+1} o ... o f_{T-1})(0).
// Time is cut into tiles. Each block takes one tile, computes the composition of its maps (its
// "aggregate"), publishes it, and then looks at the tiles after it (later in time) to find the
// advantage flowing into its last row. Every input is read once and every output written once,
// so the kernel moves the minimum number of bytes.

constexpr int THREADS = 512;  // per block; thread j handles environment j % N
constexpr int ITEMS = 8;      // consecutive steps per thread
constexpr unsigned FULL = 0xffffffffu;

// Status of a (tile, environment) descriptor.
constexpr unsigned EMPTY = 0, AGGREGATE = 1, INCLUSIVE = 2;

// Tile descriptors. A tile holds at least 64 rows (N <= 64) of N environments, and T * N <= 2^24,
// so the constraints bound tiles * N by 2^24 / 64.
constexpr int MAX_DESCRIPTORS = (1 << 24) / 64 + 64;
__device__ unsigned g_status[MAX_DESCRIPTORS];
__device__ float g_agg_c[MAX_DESCRIPTORS], g_agg_d[MAX_DESCRIPTORS];  // the tile's composition
__device__ float g_incl[MAX_DESCRIPTORS];  // A at the tile's first row, once known
__device__ unsigned g_ticket;

// (c1, d1) o (c2, d2): apply the later map first. The operator is not commutative.
__device__ __forceinline__ void compose(float& c1, float& d1, float c2, float d2) {
    d1 = d1 + c1 * d2;
    c1 = c1 * c2;
}

__device__ __forceinline__ unsigned load_status(int i) {
    return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(g_status[i]).load(
        cuda::memory_order_acquire);
}

__device__ __forceinline__ void store_status(int i, unsigned s) {
    // Release: the descriptor's data, written before, is visible to whoever sees the status.
    cuda::atomic_ref<unsigned, cuda::thread_scope_device>(g_status[i]).store(
        s, cuda::memory_order_release);
}

__global__ void __launch_bounds__(THREADS)
    gae_kernel(const float* __restrict__ rewards, const float* __restrict__ values,
               const unsigned char* __restrict__ terminated,
               const unsigned char* __restrict__ truncated,
               const float* __restrict__ final_values, const float* __restrict__ last_values,
               float* __restrict__ advantages, float* __restrict__ returns, float gamma,
               float lam, int T, int N, int segs, int num_tiles) {
    __shared__ int s_tile;
    __shared__ float s_c[THREADS], s_d[THREADS];
    __shared__ float s_carry[64];

    // Tiles are handed out from the end of time by a ticket counter, not by blockIdx: a block
    // only ever waits for tiles that were handed out before it, so they are already running
    // (or done) and the look-back cannot deadlock however the hardware schedules blocks.
    if (threadIdx.x == 0) s_tile = num_tiles - 1 - (int)atomicAdd(&g_ticket, 1u);
    __syncthreads();
    const int tile = s_tile;
    const int j = threadIdx.x, seg = j / N, n = j % N;
    const bool active = seg < segs;  // when N does not divide THREADS, a few threads idle
    const long long row0 = ((long long)tile * segs + seg) * ITEMS;
    const float gl = gamma * lam;

    // 1. This thread's ITEMS maps, straight from global memory. For N = 4, a warp's load reads
    //    8 runs of 16 bytes, half of 8 sectors; the next step's load reads the other halves from
    //    L1, so DRAM still sees every byte once without staging the tile in shared memory.
    float c[ITEMS], d[ITEMS], v[ITEMS];
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const long long row = row0 + i;
        c[i] = 0.0f, d[i] = 0.0f, v[i] = 0.0f;  // rows past T: f(x) = 0, harmless at the end
        if (active && row < T) v[i] = values[row * N + n];
    }
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const long long row = row0 + i;
        if (!active || row >= T) continue;
        const long long idx = row * N + n;
        const bool term = terminated[idx], trunc = truncated[idx];
        float next_v;
        if (term) {
            next_v = 0.0f;  // terminated wins over truncated: no bootstrap
        } else if (trunc) {
            next_v = final_values[idx];  // read only here: elsewhere it is garbage, even NaN
        } else if (row + 1 == T) {
            next_v = last_values[n];
        } else {
            next_v = (i + 1 < ITEMS) ? v[i + 1] : values[idx + N];
        }
        d[i] = rewards[idx] + gamma * next_v - v[i];
        c[i] = (term || trunc) ? 0.0f : gl;
    }

    // 2. Thread aggregate: the composition of its ITEMS maps, folded from the latest one.
    float agg_c = 1.0f, agg_d = 0.0f;
#pragma unroll
    for (int i = ITEMS - 1; i >= 0; --i) {
        agg_d = d[i] + c[i] * agg_d;
        agg_c = c[i] * agg_c;
    }

    // 3. Block-wide suffix scan over the segments of each environment (thread j combines with
    //    j + k * N). Hillis-Steele is fine here: 512 entries in shared memory, log2 segs passes.
    s_c[j] = active ? agg_c : 1.0f;
    s_d[j] = active ? agg_d : 0.0f;
    __syncthreads();
    for (int k = 1; k < segs; k <<= 1) {
        float oc = 1.0f, od = 0.0f;
        const bool has = active && seg + k < segs;
        if (has) oc = s_c[j + k * N], od = s_d[j + k * N];
        __syncthreads();
        if (has) {
            float cc = s_c[j], dd = s_d[j];
            compose(cc, dd, oc, od);
            s_c[j] = cc, s_d[j] = dd;
        }
        __syncthreads();
    }
    // Composition of the segments after this one in the tile (identity for the last segment).
    float after_c = 1.0f, after_d = 0.0f;
    if (active && seg + 1 < segs) after_c = s_c[j + N], after_d = s_d[j + N];

    // 4. Publish the tile aggregate (s_c[n], s_d[n]) so that earlier tiles can skip over us.
    if (j < N) {
        const int q = tile * N + j;
        g_agg_c[q] = s_c[j];
        g_agg_d[q] = s_d[j];
        store_status(q, AGGREGATE);
    }

    // 5. Decoupled look-back: warp w resolves environments w, w + 16, ... One lane per later tile,
    //    32 tiles per round trip to L2.
    const int warp = j / 32, lane = j % 32;
    for (int e = warp; e < N; e += THREADS / 32) {
        float acc_c = 1.0f, acc_d = 0.0f;  // composition of the tiles looked at so far
        for (int base = tile + 1;; base += 32) {
            const int q = base + lane;
            unsigned status = INCLUSIVE;
            float fc = 0.0f, fd = 0.0f;  // past the end: A_T = 0, the constant map x -> 0
            if (q < num_tiles) {
                do status = load_status(q * N + e);
                while (status == EMPTY);
                if (status == INCLUSIVE) {
                    fd = g_incl[q * N + e];  // a known A is the constant map x -> A
                } else {
                    fc = g_agg_c[q * N + e];
                    fd = g_agg_d[q * N + e];
                }
            }
            const unsigned incl = __ballot_sync(FULL, status == INCLUSIVE);
            const int first = incl ? __ffs(incl) - 1 : 32;
            if (lane > first) fc = 1.0f, fd = 0.0f;  // beyond the first known A: irrelevant
            // Ordered tree reduction: lane 0 ends with f_base o f_base+1 o ... o f_base+31.
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float oc = __shfl_down_sync(FULL, fc, off);
                const float od = __shfl_down_sync(FULL, fd, off);
                if (lane + off < 32) compose(fc, fd, oc, od);
            }
            compose(acc_c, acc_d, __shfl_sync(FULL, fc, 0), __shfl_sync(FULL, fd, 0));
            // Stop at a known A, or as soon as an episode boundary (c = 0) has cut the chain:
            // nothing further back in the look-back can change the carry then.
            if (incl || acc_c == 0.0f) break;
        }
        // acc ends with a constant map (or has c = 0), so acc_d is the carry: A at the first
        // row of tile + 1. Publish A at our own first row for the tiles before us.
        if (lane == 0) {
            const int q = tile * N + e;
            s_carry[e] = acc_d;
            g_incl[q] = s_d[e] + s_c[e] * acc_d;
            store_status(q, INCLUSIVE);
        }
    }
    __syncthreads();

    // 6. Finish: the carry into this thread's last step, then the local recurrence.
    if (!active) return;
    float a = after_d + after_c * s_carry[n];
#pragma unroll
    for (int i = ITEMS - 1; i >= 0; --i) {
        const long long row = row0 + i;
        a = d[i] + c[i] * a;
        if (row < T) {
            advantages[row * N + n] = a;
            returns[row * N + n] = a + v[i];
        }
    }
}

// rewards, values, terminated, truncated, final_values, last_values, advantages, returns are device pointers
extern "C" void solve(const float* rewards, const float* values, const unsigned char* terminated,
                      const unsigned char* truncated, const float* final_values,
                      const float* last_values, float* advantages, float* returns, float gamma,
                      float lam, int T, int N) {
    const int segs = THREADS / N;  // segments of ITEMS steps per environment in a tile
    const int rows = segs * ITEMS;
    const int num_tiles = (T + rows - 1) / rows;
    // Reset the ticket counter and the descriptors of this call's tiles.
    void *status, *ticket;
    cudaGetSymbolAddress(&status, g_status);
    cudaGetSymbolAddress(&ticket, g_ticket);
    cudaMemsetAsync(status, 0, sizeof(unsigned) * num_tiles * N);
    cudaMemsetAsync(ticket, 0, sizeof(unsigned));
    gae_kernel<<<num_tiles, THREADS>>>(rewards, values, terminated, truncated, final_values,
                                       last_values, advantages, returns, gamma, lam, T, N, segs,
                                       num_tiles);
}
