#include <cuda_runtime.h>

// One warp processes a chunk of 512 consecutive transitions, 16 per lane, so every scan in the
// passes over the buffer is a warp-shuffle scan: no shared memory, no block-wide barriers.
constexpr int PER_LANE = 16;
constexpr int CHUNK = 32 * PER_LANE;
constexpr int WARPS = 8;  // warps (chunks) per block in the passes over the buffer
constexpr int DIGIT = 10;  // radix-select digit width: 5 passes cover the 50-bit keys
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ int warp_inclusive_sum(int v) {
    const int lane = threadIdx.x & 31;
    for (int o = 1; o < 32; o <<= 1) {
        int up = __shfl_up_sync(FULL, v, o);
        if (lane >= o) v += up;
    }
    return v;
}

// Inclusive prefix sum over a block of 1024 threads.
__device__ int block_inclusive_sum(int v) {
    __shared__ int warp_total[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_inclusive_sum(v);
    if (lane == 31) warp_total[warp] = v;
    __syncthreads();
    if (warp == 0) warp_total[lane] = warp_inclusive_sum(warp_total[lane]);
    __syncthreads();
    if (warp > 0) v += warp_total[warp - 1];
    __syncthreads();  // warp_total may be reused by the next call
    return v;
}

// The 16 dones of a lane as a 16-bit mask (bit i = dones[base + i]), from one 16-byte load.
// Each byte is 0 or 1, so the four bits of a 32-bit word sit at bit positions 0, 8, 16, 24.
__device__ __forceinline__ unsigned load_done_mask(const unsigned char* dones, long long base,
                                                   int T) {
    unsigned m = 0;
    if (base + PER_LANE <= T) {
        uint4 v = *reinterpret_cast<const uint4*>(dones + base);
        unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j)
            m |= ((w[j] & 1) | (w[j] >> 7 & 2) | (w[j] >> 14 & 4) | (w[j] >> 21 & 8)) << (4 * j);
    } else {
        for (int i = 0; i < PER_LANE; ++i)
            if (base + i < T && dones[base + i]) m |= 1u << i;
    }
    return m;
}

__device__ __forceinline__ void load_floats(const float* x, long long base, int T, float out[16]) {
    if (base + PER_LANE <= T) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 v = *reinterpret_cast<const float4*>(x + base + 4 * j);
            out[4 * j] = v.x, out[4 * j + 1] = v.y, out[4 * j + 2] = v.z, out[4 * j + 3] = v.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) out[i] = base + i < T ? x[base + i] : 0.0f;
    }
}

// A unique 50-bit key ordered like the ranking: higher return first, then the earlier episode.
// ret is in [-2^24, 2^24] units of 1/64 and e < 2^24.
__device__ __forceinline__ long long sort_key(int ret, int e) {
    return ((long long)(ret + (1 << 24)) << 24) | ((1 << 24) - 1 - e);
}

__global__ void count_dones(const unsigned char* dones, int* counts, int n_chunks, int T) {
    const int w = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= n_chunks) return;
    int c = __popc(load_done_mask(dones, (long long)w * CHUNK + lane * PER_LANE, T));
    c = __reduce_add_sync(FULL, c);
    if (lane == 0) counts[w] = c;
}

// One block of 1024 threads: first_id[w] = episodes finished before chunk w, plus E and
// K = ceil(bp * E / 10,000). T <= 2^24 means at most 32,768 chunks, 1,024 per warp: the warp
// reads them as 32 coalesced rows of 32 and scans the rows in order, carrying the running total.
constexpr int ROWS = 32;
// __launch_bounds__(1024) caps registers at 64 per thread: 1,024 threads must fit the SM.
__global__ void __launch_bounds__(1024)
    scan_chunks(const int* counts, int* first_id, int n_chunks, int bp, int* E_out,
                long long* K_out) {
    __shared__ int warp_offset[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, base = warp * ROWS * 32;
    int v[ROWS];
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {
        const int i = base + k * 32 + lane;
        v[k] = i < n_chunks ? counts[i] : 0;
    }
    int carry = 0;
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {
        const int incl = warp_inclusive_sum(v[k]);
        v[k] = carry + incl - v[k];  // exclusive prefix within the warp's 1,024 chunks
        carry += __shfl_sync(FULL, incl, 31);
    }
    if (lane == 0) warp_offset[warp] = carry;
    __syncthreads();
    if (warp == 0) {
        const int total = warp_offset[lane], incl = warp_inclusive_sum(total);
        warp_offset[lane] = incl - total;
        if (lane == 31) {
            *E_out = incl;
            *K_out = ((long long)bp * incl + 9999) / 10000;  // 64 bits: bp * E can exceed 2^31
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {
        const int i = base + k * 32 + lane;
        if (i < n_chunks) first_id[i] = warp_offset[warp] + v[k];
    }
}

// Chunk w owns the ids of the episodes that end inside it; together the warps clear exactly
// returns[0:E], without E ever going back to the host.
__global__ void zero_returns(const int* first_id, const int* counts, int* returns, int n_chunks) {
    const int w = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= n_chunks) return;
    for (int i = lane; i < counts[w]; i += 32) returns[first_id[w] + i] = 0;
}

__global__ void episode_returns(const float* __restrict__ rewards,
                                const unsigned char* __restrict__ dones,
                                const int* __restrict__ first_id, int* __restrict__ returns,
                                int n_chunks, int T) {
    const int w = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= n_chunks) return;
    const long long base = (long long)w * CHUNK + lane * PER_LANE;
    const unsigned dm = load_done_mask(dones, base, T);
    float r[PER_LANE];
    load_floats(rewards, base, T, r);
    // Rewards are multiples of 1/64: in units of 1/64 they are small integers, exactly.
    int u[PER_LANE], tail = 0;
#pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
        u[i] = __float2int_rn(r[i] * 64.0f);
        tail = (dm >> i & 1) ? 0 : tail + u[i];  // the sum after the lane's last done
    }
    // Segmented scan over the lanes: s = the partial return of the episode that is open at the
    // end of this lane, counted from the warp's first transition. A lane with a done restarts it.
    int s = tail, f = dm != 0;
    for (int o = 1; o < 32; o <<= 1) {
        int s_up = __shfl_up_sync(FULL, s, o), f_up = __shfl_up_sync(FULL, f, o);
        if (lane >= o) {
            if (!f) s += s_up;
            f |= f_up;
        }
    }
    int carry = __shfl_up_sync(FULL, s, 1);  // what earlier lanes hand to this lane's first episode
    if (lane == 0) carry = 0;
    int id = first_id[w] + warp_inclusive_sum(__popc(dm)) - __popc(dm);
    // Each episode gets one atomic from the lane where it ends, plus one from every earlier warp
    // it runs through (their tails below): about E + T / 512 atomics in all.
    int run = carry;
#pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
        run += u[i];
        if (dm >> i & 1) {
            atomicAdd(&returns[id++], run);
            run = 0;
        }
    }
    // The warp's last lane hands the open episode's partial sum to the episode directly. It is 0
    // past the end of the buffer (dones[T - 1] = 1), where id would be out of range.
    if (lane == 31 && run != 0) atomicAdd(&returns[id], run);
}

// One block of 1024 threads finds the K-th largest key, DIGIT bits at a time from the top.
__global__ void __launch_bounds__(1024)
    radix_select(const int* returns, const int* E_ptr, const long long* K_ptr,
                 long long* threshold) {
    __shared__ int hist[1 << DIGIT];
    __shared__ long long chosen_prefix, chosen_rank;
    const int E = *E_ptr, t = threadIdx.x;
    long long prefix = 0, rank = *K_ptr;  // the wanted key is the rank-th largest matching one
    for (int shift = 4 * DIGIT; shift >= 0; shift -= DIGIT) {
        hist[t] = 0;
        __syncthreads();
        for (int e = t; e < E; e += blockDim.x) {
            long long key = sort_key(returns[e], e);
            if ((key >> (shift + DIGIT)) == (prefix >> (shift + DIGIT)))
                atomicAdd(&hist[(key >> shift) & ((1 << DIGIT) - 1)], 1);
        }
        __syncthreads();
        // Thread t handles digit j = 1023 - t, so a prefix sum gives at_least = sum of hist[>= j].
        const int j = (1 << DIGIT) - 1 - t, h = hist[j];
        const int at_least = block_inclusive_sum(h);
        if (at_least >= rank && at_least - h < rank) {  // exactly one digit qualifies
            chosen_prefix = prefix | ((long long)j << shift);
            chosen_rank = rank - (at_least - h);
        }
        __syncthreads();
        prefix = chosen_prefix;
        rank = chosen_rank;
    }
    if (t == 0) *threshold = prefix;  // all 50 bits are fixed: this is the K-th largest key
}

__global__ void keep_loss(const unsigned char* __restrict__ dones,
                          const float* __restrict__ log_probs, const int* __restrict__ first_id,
                          const int* __restrict__ returns, const long long* __restrict__ threshold,
                          unsigned char* __restrict__ keep, float* part_sum, int* part_count,
                          int n_chunks, int T) {
    const int w = blockIdx.x * WARPS + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= n_chunks) return;
    const long long base = (long long)w * CHUNK + lane * PER_LANE;
    const long long thr = *threshold;
    const unsigned dm = load_done_mask(dones, base, T);
    int id = first_id[w] + warp_inclusive_sum(__popc(dm)) - __popc(dm);
    // Broadcast the decision: one lookup per episode the lane touches (returns stays in L2).
    unsigned km = 0;  // bit i: transition base + i is kept
    bool kept = base < T && sort_key(returns[id], id) >= thr;
#pragma unroll
    for (int i = 0; i < PER_LANE; ++i) {
        if (kept && base + i < T) km |= 1u << i;
        if ((dm >> i & 1) && base + i + 1 < T) {
            ++id;
            kept = sort_key(returns[id], id) >= thr;
        }
    }
    if (base + PER_LANE <= T) {
        unsigned b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)  // spread 4 mask bits over 4 bytes
            b[j] = (km >> (4 * j) & 1) | (km >> (4 * j + 1) & 1) << 8 |
                   (km >> (4 * j + 2) & 1) << 16 | (km >> (4 * j + 3) & 1) << 24;
        *reinterpret_cast<uint4*>(keep + base) = make_uint4(b[0], b[1], b[2], b[3]);
    } else {
        for (int i = 0; i < PER_LANE && base + i < T; ++i) keep[base + i] = km >> i & 1;
    }
    // Read only the log-probabilities that are kept, a float4 at a time.
    float s = 0.0f;
    if (base + PER_LANE <= T) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (km >> (4 * j) & 0xF) {
                float4 v = *reinterpret_cast<const float4*>(log_probs + base + 4 * j);
                s += (km >> (4 * j) & 1 ? v.x : 0.0f) + (km >> (4 * j + 1) & 1 ? v.y : 0.0f) +
                     (km >> (4 * j + 2) & 1 ? v.z : 0.0f) + (km >> (4 * j + 3) & 1 ? v.w : 0.0f);
            }
        }
    } else {
        for (int i = 0; i < PER_LANE && base + i < T; ++i)
            if (km >> i & 1) s += log_probs[base + i];
    }
    int c = __reduce_add_sync(FULL, __popc(km));
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
    if (lane == 0) part_sum[w] = s, part_count[w] = c;
}

// One block: loss = -(sum of kept log-probabilities) / (number of kept transitions). Float32
// partial sums (a few dozen terms per thread), float64 only at the end: on this GPU float64
// runs at 1/64 of the float32 rate, so 32,768 float64 additions on one SM would cost ~10 us.
__global__ void __launch_bounds__(1024)
    finalize(const float* part_sum, const int* part_count, float* loss, int n) {
    __shared__ float s_sum[32];
    __shared__ int s_count[32];
    float s = 0.0f;
    int c = 0;
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {  // n <= 32,768 = 32 * 1024
        const int i = k * blockDim.x + threadIdx.x;
        if (i < n) s += part_sum[i], c += part_count[i];
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(FULL, s, o);
        c += __shfl_xor_sync(FULL, c, o);
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) s_sum[warp] = s, s_count[warp] = c;
    __syncthreads();
    if (warp == 0) {
        double total = s_sum[lane];
        c = s_count[lane];
        for (int o = 16; o > 0; o >>= 1) {
            total += __shfl_xor_sync(FULL, total, o);
            c += __shfl_xor_sync(FULL, c, o);
        }
        if (lane == 0) *loss = (float)(-total / c);
    }
}

// Scratch buffers, kept between calls and grown when a larger input arrives.
template <typename X>
static X* scratch(X*& p, size_t& capacity, size_t n) {
    if (n > capacity) {
        cudaFree(p);
        cudaMalloc(&p, n * sizeof(X));
        capacity = n;
    }
    return p;
}

// rewards, dones, log_probs, keep, loss are device pointers
extern "C" void solve(const float* rewards, const unsigned char* dones, const float* log_probs,
                      unsigned char* keep, float* loss, float percent, int T) {
    static int *counts, *first_id, *returns, *part_count, *E;
    static float* part_sum;
    static long long *K, *threshold;
    static size_t cap[8];
    const int n_chunks = (T + CHUNK - 1) / CHUNK, blocks = (n_chunks + WARPS - 1) / WARPS;
    scratch(counts, cap[0], n_chunks);
    scratch(first_id, cap[1], n_chunks);
    scratch(returns, cap[2], T);  // E <= T, so E never has to be read back to size this
    scratch(part_sum, cap[3], n_chunks);
    scratch(part_count, cap[4], n_chunks);
    scratch(E, cap[5], 1);
    scratch(K, cap[6], 1);
    scratch(threshold, cap[7], 1);
    const int bp = (int)lroundf(percent * 100.0f);  // basis points: percent has two decimals

    count_dones<<<blocks, 32 * WARPS>>>(dones, counts, n_chunks, T);
    scan_chunks<<<1, 1024>>>(counts, first_id, n_chunks, bp, E, K);
    zero_returns<<<blocks, 32 * WARPS>>>(first_id, counts, returns, n_chunks);
    episode_returns<<<blocks, 32 * WARPS>>>(rewards, dones, first_id, returns, n_chunks, T);
    radix_select<<<1, 1 << DIGIT>>>(returns, E, K, threshold);
    keep_loss<<<blocks, 32 * WARPS>>>(dones, log_probs, first_id, returns, threshold, keep,
                                      part_sum, part_count, n_chunks, T);
    finalize<<<1, 1024>>>(part_sum, part_count, loss, n_chunks);
}
