#include <cuda_runtime.h>

#include <cfloat>

constexpr int WARPS_PER_BLOCK = 8;
// Each lane loads UNROLL logits per chunk before doing any arithmetic on them: 8 independent loads
// in flight per thread, and a chunk of 32 * 8 = 256 columns covers DreamerV3's K = 255 at once.
constexpr int UNROLL = 8;
constexpr unsigned FULL_MASK = 0xffffffffu;

// One warp per row. The warp streams the row once, keeping three running statistics per lane:
//   m = max of the logits seen so far,
//   s = sum of exp(x_c - m),        (the softmax normalizer)
//   t = sum of exp(x_c - m) * c,    (the unnormalized expected bin index)
// so log-sum-exp = m + log(s) and the expected bin index = t / s. When a chunk raises the maximum,
// s and t are rescaled by exp(m_old - m_new): this "online softmax" needs a single pass over the
// row and no buffer, whatever K is.
__global__ void twohot_kernel(const float* __restrict__ logits, const float* __restrict__ targets,
                              float* __restrict__ loss, float* __restrict__ prediction,
                              float low, float high, int B, int K) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / 32;
    if (row >= B) return;  // the whole warp leaves together, so the shuffles below stay legal
    const float* x = logits + (size_t)row * K;

    // The two-hot part depends only on the target, so it is computed first and the two gathered
    // logits are requested now: their latency overlaps with the streaming loop below.
    const float delta = (high - low) / (float)(K - 1);
    const float target = targets[row];
    const float y = copysignf(log1pf(fabsf(target)), target);  // symlog
    // Position on the bin grid in units of bins, clamped to [0, K - 1] (= clamping y to the range).
    const float u = fminf(fmaxf((y - low) / delta, 0.0f), (float)(K - 1));
    const int k = min((int)u, K - 2);  // the bin at or below y; k + 1 always exists
    const float w = u - (float)k;      // weight of bin k + 1; bin k gets 1 - w
    float x_lo = 0.0f, x_hi = 0.0f;
    if (lane == 0) {
        x_lo = x[k];
        x_hi = x[k + 1];
    }

    float m = -FLT_MAX, s = 0.0f, t = 0.0f;
    for (int base = 0; base < K; base += 32 * UNROLL) {
        float v[UNROLL];
#pragma unroll
        for (int j = 0; j < UNROLL; ++j) {
            const int c = base + 32 * j + lane;  // consecutive lanes, consecutive columns
            v[j] = c < K ? x[c] : -INFINITY;
        }
        float chunk_max = m;
#pragma unroll
        for (int j = 0; j < UNROLL; ++j) chunk_max = fmaxf(chunk_max, v[j]);
        const float scale = __expf(m - chunk_max);  // 1 if the max did not move
        s *= scale;
        t *= scale;
#pragma unroll
        for (int j = 0; j < UNROLL; ++j) {
            const float e = __expf(v[j] - chunk_max);  // exp(-inf) = 0 for padding
            s += e;
            t += e * (float)(base + 32 * j + lane);
        }
        m = chunk_max;
    }

    // Merge the 32 lanes' (m, s, t) with the same rescaling rule, by butterfly shuffles.
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float m2 = __shfl_xor_sync(FULL_MASK, m, offset);
        const float s2 = __shfl_xor_sync(FULL_MASK, s, offset);
        const float t2 = __shfl_xor_sync(FULL_MASK, t, offset);
        const float mm = fmaxf(m, m2);
        const float a = __expf(m - mm), b = __expf(m2 - mm);
        s = s * a + s2 * b;
        t = t * a + t2 * b;
        m = mm;
    }

    if (lane == 0) {
        // Cross-entropy with a two-hot target whose weights sum to 1:
        //   logsumexp(x) - ((1 - w) x_k + w x_{k+1}) = (m - target logit) + log(s).
        // Subtracting the two large terms first keeps a small loss accurate for large logits.
        loss[row] = (m - (x_lo + w * (x_hi - x_lo))) + logf(s);
        // Expected bin value in symlog space, then symexp back to the raw scale.
        const float mean = low + delta * (t / s);
        prediction[row] = copysignf(expm1f(fabsf(mean)), mean);
    }
}

// logits, targets, loss, prediction are device pointers
extern "C" void solve(const float* logits, const float* targets, float* loss, float* prediction,
                      float low, float high, int B, int K) {
    const int blocks = (B + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    twohot_kernel<<<blocks, 32 * WARPS_PER_BLOCK>>>(logits, targets, loss, prediction, low, high,
                                                    B, K);
}
