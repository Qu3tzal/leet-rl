#include <cuda_runtime.h>

#define THREADS 256  // one thread per radix bin in the select
#define MAX_S 4096   // the largest population allowed: keys and elite list fit in shared memory
#define WARPS (THREADS / 32)

// Map a float to a uint32 whose unsigned order is the float order. Positive floats get their
// sign bit set (they rank above every negative); negative floats get every bit flipped (a larger
// magnitude must give a smaller key).
__device__ __forceinline__ unsigned int order_key(float f) {
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One block per planner. Select first: the elites are found from the S returns alone (4 KB),
// in shared memory. Read later: only the k elite sequences of the samples are ever loaded.
__global__ void __launch_bounds__(THREADS)
cem_kernel(const float* __restrict__ samples, const float* __restrict__ returns,
           float* __restrict__ mean, float* __restrict__ std, int k, float momentum, int S, int HD) {
    __shared__ unsigned int keys[MAX_S];
    __shared__ int elite[MAX_S];
    __shared__ int hist[256];
    __shared__ int warp_total[WARPS];
    __shared__ unsigned int sel_prefix;
    __shared__ int sel_remaining;

    const int p = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* r = returns + (size_t)p * S;
    for (int s = tid; s < S; s += THREADS) keys[s] = order_key(r[s]);

    // ---- 1. Radix select, 8 bits at a time from the most significant digit. `prefix` holds the
    // digits of the k-th largest key found so far, `remaining` its rank among the keys that
    // share them. Each pass histograms the next digit of those keys and keeps the bin where the
    // k-th largest falls. After four passes `prefix` is that key exactly. Unlike a sort, the
    // S - k losers are never ordered.
    unsigned int prefix = 0, known = 0;  // known: mask of the digits already fixed
    int remaining = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int s = tid; s < S; s += THREADS) {
            unsigned int u = keys[s];
            if ((u & known) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        // Thread tid owns digit d = 255 - tid, so an inclusive prefix sum over threads counts,
        // for every digit, the candidates whose digit is >= d.
        const int d = 255 - tid;
        const int count = hist[d];
        int at_least = count;
        for (int o = 1; o < 32; o <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, at_least, o);
            if (lane >= o) at_least += v;
        }
        if (lane == 31) warp_total[warp] = at_least;
        __syncthreads();
        for (int w = 0; w < warp; ++w) at_least += warp_total[w];
        const int above = at_least - count;  // candidates with a larger digit
        // Exactly one digit has the k-th largest key: fewer than `remaining` above it, enough
        // at or above it.
        if (above < remaining && at_least >= remaining) {
            sel_prefix = prefix | ((unsigned int)d << shift);
            sel_remaining = remaining - above;
        }
        __syncthreads();
        prefix = sel_prefix;
        remaining = sel_remaining;
        known |= 255u << shift;
    }
    const unsigned int threshold = prefix;  // returns are distinct: exactly k keys are >= it

    // ---- 2. Compact the elite indices, in index order: a warp ballot gives each elite its rank
    // within the warp, the warp totals give the warp's offset.
    int base = 0;
    for (int s0 = 0; s0 < S; s0 += THREADS) {
        const int s = s0 + tid;
        const bool is_elite = s < S && keys[s] >= threshold;
        const unsigned int ballot = __ballot_sync(0xffffffffu, is_elite);
        if (lane == 0) warp_total[warp] = __popc(ballot);
        __syncthreads();
        int offset = base, total = 0;
        for (int w = 0; w < WARPS; ++w) {
            if (w < warp) offset += warp_total[w];
            total += warp_total[w];
        }
        if (is_elite) elite[offset + __popc(ballot & ((1u << lane) - 1u))] = s;
        base += total;
        __syncthreads();
    }

    // ---- 3. Statistics. Thread c owns column c (one (h, d) pair) and walks the k elites: at
    // every step a warp reads 32 consecutive floats of one elite sequence, fully coalesced.
    // Two passes: the mean, then the squared deviations from it (the second pass hits the cache).
    // The one-pass E[x^2] - E[x]^2 would cancel catastrophically once the samples concentrate.
    // Unrolling lets each thread keep several independent loads in flight.
    const float* x = samples + (size_t)p * S * HD;
    const float inv_k = 1.0f / (float)k;
    for (int c = tid; c < HD; c += THREADS) {
        float sum = 0.0f;
#pragma unroll 8
        for (int j = 0; j < k; ++j) sum += x[(size_t)elite[j] * HD + c];
        const float mu = sum * inv_k;
        float sq = 0.0f;
#pragma unroll 8
        for (int j = 0; j < k; ++j) {
            const float dev = x[(size_t)elite[j] * HD + c] - mu;
            sq += dev * dev;
        }
        const float sigma = sqrtf(sq * inv_k);
        const size_t o = (size_t)p * HD + c;
        mean[o] = momentum * mean[o] + (1.0f - momentum) * mu;
        std[o] = momentum * std[o] + (1.0f - momentum) * sigma;
    }
}

// samples, returns, mean, std are device pointers
extern "C" void solve(const float* samples, const float* returns, float* mean, float* std, int k,
                      float momentum, int P, int S, int H, int D) {
    cem_kernel<<<P, THREADS>>>(samples, returns, mean, std, k, momentum, S, H * D);
}
