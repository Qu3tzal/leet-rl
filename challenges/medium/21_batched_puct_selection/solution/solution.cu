#include <cuda_runtime.h>
#include <math.h>

// One warp per node. Lane l owns children l, l + 32, l + 64, ...: at every step the 32 lanes read
// 32 consecutive children, so every load is coalesced.
constexpr int WARPS = 4;          // nodes per block
constexpr int ITEMS = 12;         // children per lane kept in registers
constexpr int TILE = 32 * ITEMS;  // 384 >= 362: a Go node is a single tile

// Loads one tile of visit counts and legal flags. The loop is fully unrolled, so all 2 * ITEMS
// loads are in flight before the first one is used: one memory round trip per tile, not ITEMS.
__device__ __forceinline__ void load_tile(const int* __restrict__ n_row,
                                          const unsigned char* __restrict__ legal_row, int start,
                                          int A, int lane, int (&n)[ITEMS], bool (&ok)[ITEMS]) {
#pragma unroll
    for (int k = 0; k < ITEMS; ++k) {
        int a = start + lane + 32 * k;
        n[k] = a < A ? n_row[a] : 0;
        ok[k] = a < A && legal_row[a] != 0;
    }
}

__global__ void puct_kernel(const int* __restrict__ visit_counts,
                            const float* __restrict__ value_sums, const float* __restrict__ priors,
                            const unsigned char* __restrict__ legal,
                            const float* __restrict__ fpu_values, int* __restrict__ actions,
                            float c_puct, int B, int A) {
    int row = blockIdx.x * WARPS + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (row >= B) return;  // whole warps exit together, so the shuffles below stay full-warp
    size_t base = (size_t)row * A;
    const int* n_row = visit_counts + base;
    const unsigned char* legal_row = legal + base;
    int n[ITEMS];
    bool ok[ITEMS];

    // Pass 1: the parent count, a warp-wide sum. A row of at most TILE children is one tile that
    // stays in registers for pass 2; longer rows (chess: 4,672) are summed tile by tile.
    int total = 0;
    for (int start = 0; start < A; start += TILE) {
        load_tile(n_row, legal_row, start, A, lane, n, ok);
#pragma unroll
        for (int k = 0; k < ITEMS; ++k) total += n[k];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_xor_sync(0xffffffffu, total, offset);
    float explore = c_puct * sqrtf((float)total);  // exact parent count, then c * sqrt(.)
    float fpu = fpu_values[row];

    // Pass 2: scores and a running argmax per lane. The score matrix is never stored.
    float best = -INFINITY;
    int best_a = A;  // a sentinel above every index, for lanes without a legal child
    for (int start = 0; start < A; start += TILE) {
        if (A > TILE) load_tile(n_row, legal_row, start, A, lane, n, ok);  // re-read from cache
        // Predicated loads: value sums only for visited legal children, priors only for legal
        // ones. Most children are unvisited, so most sectors of value_sums are never requested.
        float w[ITEMS], p[ITEMS];
#pragma unroll
        for (int k = 0; k < ITEMS; ++k) {
            size_t i = base + start + lane + 32 * k;
            w[k] = ok[k] && n[k] > 0 ? value_sums[i] : 0.0f;
            p[k] = ok[k] ? priors[i] : 0.0f;
        }
#pragma unroll
        for (int k = 0; k < ITEMS; ++k) {
            float q = n[k] > 0 ? w[k] / (float)n[k] : fpu;
            float s = q + explore * p[k] / (float)(n[k] + 1);
            // Each lane visits its children in increasing index order, so a strict > keeps the
            // lowest index among equal scores.
            if (ok[k] && s > best) {
                best = s;
                best_a = start + lane + 32 * k;
            }
        }
    }

    // Warp argmax over (score, index) pairs: the higher score wins, the lower index on ties.
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float s = __shfl_xor_sync(0xffffffffu, best, offset);
        int a = __shfl_xor_sync(0xffffffffu, best_a, offset);
        if (s > best || (s == best && a < best_a)) {
            best = s;
            best_a = a;
        }
    }
    if (lane == 0) actions[row] = best_a;
}

// visit_counts, value_sums, priors, legal, fpu_values, actions are device pointers
extern "C" void solve(const int* visit_counts, const float* value_sums, const float* priors,
                      const unsigned char* legal, const float* fpu_values, int* actions,
                      float c_puct, int B, int A) {
    puct_kernel<<<(B + WARPS - 1) / WARPS, WARPS * 32>>>(visit_counts, value_sums, priors, legal,
                                                         fpu_values, actions, c_puct, B, A);
}
