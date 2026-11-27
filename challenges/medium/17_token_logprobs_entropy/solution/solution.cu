#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>

constexpr int THREADS = 256;

// Online-softmax state of a set of scaled logits x, relative to their maximum m:
//   z = sum exp(x - m)   and   s = sum exp(x - m) * (x - m).
// At the end, log Z = m + log z, log p(v) = x_v - m - log z and H = log z - s / z.
struct SoftmaxState {
    float m, z, s;
};

// The empty set. m is a large finite negative number rather than -INFINITY: rebasing an empty
// state onto another empty one would compute exp(-inf - (-inf)) = NaN, and (-inf) * 0 = NaN.
__device__ __forceinline__ SoftmaxState empty_state() { return {-1e30f, 0.0f, 0.0f}; }

// Moves a state to a reference point M >= m: exp(x - M) = exp(x - m) * exp(m - M) and
// x - M = (x - m) + (m - M). The second term is the one naive online softmaxes forget.
__device__ __forceinline__ void rebase(SoftmaxState& st, float M) {
    float a = __expf(st.m - M);
    st.s = a * (st.s + (st.m - M) * st.z);
    st.z = a * st.z;
    st.m = M;
}

__device__ __forceinline__ SoftmaxState merge(SoftmaxState a, SoftmaxState b) {
    float M = fmaxf(a.m, b.m);
    rebase(a, M);
    rebase(b, M);
    return {M, a.z + b.z, a.s + b.s};
}

// Adds K values with one rebase per group (and only when the maximum grows, which after the
// first few groups is rare), then one exp per value.
template <int K>
__device__ __forceinline__ void add(SoftmaxState& st, const float (&x)[K]) {
    float mx = x[0];
#pragma unroll
    for (int k = 1; k < K; ++k) mx = fmaxf(mx, x[k]);
    if (mx > st.m) rebase(st, mx);
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float y = x[k] - st.m;  // <= 0: exp cannot overflow
        float e = __expf(y);
        st.z += e;
        st.s += e * y;
    }
}

__device__ __forceinline__ SoftmaxState warp_reduce(SoftmaxState st) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        SoftmaxState other = {__shfl_xor_sync(0xffffffffu, st.m, offset),
                              __shfl_xor_sync(0xffffffffu, st.z, offset),
                              __shfl_xor_sync(0xffffffffu, st.s, offset)};
        st = merge(st, other);
    }
    return st;
}

// One block per row: its threads stride through the row once, each keeping its own online
// state in registers, then the block merges the 256 states. Each byte of logits is read once.
template <bool VECTORIZED>
__global__ void __launch_bounds__(THREADS)
    logprob_entropy_kernel(const __nv_bfloat16* __restrict__ logits,
                           const int* __restrict__ tokens, float* __restrict__ log_probs,
                           float* __restrict__ entropy, float inv_temp, int V) {
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = logits + (size_t)row * V;  // 64-bit: N * V may exceed 2^31
    SoftmaxState st = empty_state();
    if (VECTORIZED) {
        // 16-byte loads, 8 bf16 per thread per iteration: a warp reads 512 contiguous bytes.
        // __ldcs marks them streaming (evict first): nothing here is read twice.
        const uint4* row_vec = reinterpret_cast<const uint4*>(x_row);
        for (int i = threadIdx.x; i < V / 8; i += THREADS) {
            uint4 raw = __ldcs(row_vec + i);
            const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float x[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(pairs[k]);  // exact: bf16 is truncated fp32
                x[2 * k] = f.x * inv_temp;
                x[2 * k + 1] = f.y * inv_temp;
            }
            add<8>(st, x);
        }
    } else {
        // Rows that are not 16-byte aligned (V % 8 != 0): one element at a time, still coalesced.
        for (int i = threadIdx.x; i < V; i += THREADS) {
            float x[1] = {__bfloat162float(x_row[i]) * inv_temp};
            add<1>(st, x);
        }
    }

    // Block reduction: shuffles within each warp, then the 8 warp states through shared memory.
    __shared__ SoftmaxState warp_states[THREADS / 32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    st = warp_reduce(st);
    if (lane == 0) warp_states[warp] = st;
    __syncthreads();
    if (warp == 0) {
        st = lane < THREADS / 32 ? warp_states[lane] : empty_state();
        st = warp_reduce(st);
        if (lane == 0) {
            // The sampled token's logit, scaled like the others: one extra 2-byte read per row.
            float x_tok = __bfloat162float(x_row[tokens[row]]) * inv_temp;
            float log_z = logf(st.z);  // z >= 1: the maximum contributes exp(0)
            log_probs[row] = (x_tok - st.m) - log_z;
            // H = log z - E[x - m]: both terms are >= 0, so nothing cancels for peaked rows.
            entropy[row] = log_z - st.s / st.z;
        }
    }
}

// logits, tokens, log_probs, entropy are device pointers
extern "C" void solve(const __nv_bfloat16* logits, const int* tokens, float* log_probs,
                      float* entropy, float temperature, int N, int V) {
    const float inv_temp = 1.0f / temperature;
    // Vector loads need every row start on a 16-byte boundary: V % 8 == 0 and an aligned base.
    if (V % 8 == 0 && reinterpret_cast<uintptr_t>(logits) % 16 == 0)
        logprob_entropy_kernel<true><<<N, THREADS>>>(logits, tokens, log_probs, entropy,
                                                     inv_temp, V);
    else
        logprob_entropy_kernel<false><<<N, THREADS>>>(logits, tokens, log_probs, entropy,
                                                      inv_temp, V);
}
