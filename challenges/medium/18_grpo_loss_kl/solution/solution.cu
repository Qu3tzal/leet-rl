#include <cuda_runtime.h>
#include <stdint.h>

// One block reduces CHUNK tokens of one sequence (row) to two numbers: the sum of its masked
// token losses and its count of response tokens. A second, single-block kernel combines the
// per-(row, chunk) partials into the loss, so per-row sums exist for the GRPO (mode 0) mean.
constexpr int THREADS = 256;
constexpr int CHUNK = 4096;  // 16 tokens per thread
// B * ceil(L / CHUNK) <= B * L / CHUNK + B <= 4,096 + 4,096 under the constraints. A static
// buffer avoids a cudaMalloc (hundreds of microseconds) on every call; launches on the same
// stream run in order, so reusing it from one call to the next is safe.
constexpr int MAX_PARTIALS = 8192;
__device__ float2 g_partials[MAX_PARTIALS];  // (sum of token losses, token count)

__device__ __forceinline__ float token_loss(float lp, float old, float ref, float adv, float lo,
                                            float hi, float beta) {
    float ratio = expf(lp - old);  // never exp(lp) / exp(old): both underflow near lp = -100
    float clipped = fminf(fmaxf(ratio, lo), hi);
    float surrogate = fminf(ratio * adv, clipped * adv);
    float x = ref - lp;
    float kl = expf(x) - x - 1.0f;  // k3, >= 0
    return beta * kl - surrogate;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// VEC = 4: rows start on 16-byte boundaries (L % 4 == 0), so each thread reads 4 tokens with one
// float4 load per array and one 4-byte load of the mask. VEC = 1 is the general fallback.
template <int VEC>
__global__ void __launch_bounds__(THREADS)
    partials_kernel(const float* __restrict__ log_probs, const float* __restrict__ old_log_probs,
                    const float* __restrict__ ref_log_probs, const float* __restrict__ advantages,
                    const unsigned char* __restrict__ mask, float lo, float hi, float beta, int L,
                    int n_chunks) {
    const int row = blockIdx.y, chunk = blockIdx.x;
    const size_t row_start = (size_t)row * L;
    const float adv = advantages[row];
    const int begin = chunk * CHUNK, end = min(begin + CHUNK, L);
    float sum = 0.0f, count = 0.0f;

    if (VEC == 4) {
        const float4* lp4 = reinterpret_cast<const float4*>(log_probs + row_start);
        const float4* old4 = reinterpret_cast<const float4*>(old_log_probs + row_start);
        const float4* ref4 = reinterpret_cast<const float4*>(ref_log_probs + row_start);
        const uint32_t* m4 = reinterpret_cast<const uint32_t*>(mask + row_start);
#pragma unroll 4
        for (int j = begin / 4 + threadIdx.x; j < end / 4; j += THREADS) {
            uint32_t m = m4[j];
            // Four padding tokens: skip their 48 bytes of floats. Padding is contiguous at the
            // end of each response, so whole warps skip and those sectors never leave DRAM.
            if (m == 0) continue;
            float4 a = lp4[j], o = old4[j], r = ref4[j];
            const float lpv[4] = {a.x, a.y, a.z, a.w}, oldv[4] = {o.x, o.y, o.z, o.w},
                        refv[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if ((m >> (8 * k)) & 0xffu) {  // select, never multiply: padding may be inf
                    sum += token_loss(lpv[k], oldv[k], refv[k], adv, lo, hi, beta);
                    count += 1.0f;
                }
            }
        }
    } else {
        for (int j = begin + threadIdx.x; j < end; j += THREADS) {
            if (mask[row_start + j]) {
                sum += token_loss(log_probs[row_start + j], old_log_probs[row_start + j],
                                  ref_log_probs[row_start + j], adv, lo, hi, beta);
                count += 1.0f;
            }
        }
    }

    // Block reduction: shuffles within each warp, then one value per warp through shared memory.
    __shared__ float s_sum[THREADS / 32], s_count[THREADS / 32];
    sum = warp_sum(sum);
    count = warp_sum(count);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        s_sum[warp] = sum;
        s_count[warp] = count;
    }
    __syncthreads();
    if (warp == 0) {
        sum = lane < THREADS / 32 ? s_sum[lane] : 0.0f;
        count = lane < THREADS / 32 ? s_count[lane] : 0.0f;
        sum = warp_sum(sum);
        count = warp_sum(count);
        if (lane == 0) g_partials[row * n_chunks + chunk] = make_float2(sum, count);
    }
}

// One block: thread i owns rows i, i + 1024, ...; it adds up each row's chunks, then the block
// reduces the three totals. Counts are integers below 2^24, so they are exact in float32.
__global__ void finalize_kernel(float* __restrict__ loss, int B, int n_chunks, int aggregation) {
    float mean_acc = 0.0f, sum_acc = 0.0f, count_acc = 0.0f;
    for (int row = threadIdx.x; row < B; row += blockDim.x) {
        float s = 0.0f, c = 0.0f;
        for (int k = 0; k < n_chunks; ++k) {
            float2 p = g_partials[row * n_chunks + k];
            s += p.x;
            c += p.y;
        }
        mean_acc += s / c;  // every sequence has at least one response token
        sum_acc += s;
        count_acc += c;
    }
    __shared__ float s_mean[32], s_sum[32], s_count[32];
    mean_acc = warp_sum(mean_acc);
    sum_acc = warp_sum(sum_acc);
    count_acc = warp_sum(count_acc);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        s_mean[warp] = mean_acc;
        s_sum[warp] = sum_acc;
        s_count[warp] = count_acc;
    }
    __syncthreads();
    if (warp == 0) {
        const int n_warps = blockDim.x / 32;
        mean_acc = warp_sum(lane < n_warps ? s_mean[lane] : 0.0f);
        sum_acc = warp_sum(lane < n_warps ? s_sum[lane] : 0.0f);
        count_acc = warp_sum(lane < n_warps ? s_count[lane] : 0.0f);
        if (lane == 0) loss[0] = aggregation == 0 ? mean_acc / B : sum_acc / count_acc;
    }
}

// log_probs, old_log_probs, ref_log_probs, advantages, mask, loss are device pointers
extern "C" void solve(const float* log_probs, const float* old_log_probs,
                      const float* ref_log_probs, const float* advantages,
                      const unsigned char* mask, float* loss, float eps_low, float eps_high,
                      float beta, int aggregation, int B, int L) {
    const int n_chunks = (L + CHUNK - 1) / CHUNK;
    const dim3 grid(n_chunks, B);
    const float lo = 1.0f - eps_low, hi = 1.0f + eps_high;
    const uintptr_t any_misaligned = ((uintptr_t)log_probs | (uintptr_t)old_log_probs |
                                      (uintptr_t)ref_log_probs | (uintptr_t)mask) & 15;
    if (L % 4 == 0 && !any_misaligned) {
        partials_kernel<4><<<grid, THREADS>>>(log_probs, old_log_probs, ref_log_probs, advantages,
                                              mask, lo, hi, beta, L, n_chunks);
    } else {
        partials_kernel<1><<<grid, THREADS>>>(log_probs, old_log_probs, ref_log_probs, advantages,
                                              mask, lo, hi, beta, L, n_chunks);
    }
    finalize_kernel<<<1, 1024>>>(loss, B, n_chunks, aggregation);
}
