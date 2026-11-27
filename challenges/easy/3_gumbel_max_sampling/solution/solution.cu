#include <cuda_runtime.h>

#include <climits>

constexpr unsigned FULL_MASK = 0xffffffffu;

// One warp per row. Lane l visits actions l, l + 32, l + 64, ...: at every step the warp reads 32
// consecutive floats of each input (coalesced), and every element is read exactly once. Each lane
// keeps the whole state in registers:
//   best, best_a  the best perturbed score logits + gumbel seen so far, and its action
//   m, s          the online log-sum-exp of the logits: running max m, running sum of exp(x - m)
// and the warp then merges its 32 partial states with shuffles.
__global__ void gumbel_max_kernel(const float* __restrict__ logits,
                                  const float* __restrict__ gumbel, int* __restrict__ actions,
                                  float* __restrict__ log_probs, int B, int A) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= B) return;  // the whole warp leaves together, so the shuffles stay full-mask
    const float* x_row = logits + (size_t)row * A;
    const float* g_row = gumbel + (size_t)row * A;

    float best = -INFINITY, m = -INFINITY, s = 0.0f;
    int best_a = INT_MAX;
#pragma unroll 4
    for (int a = lane; a < A; a += 32) {
        const float x = x_row[a], g = g_row[a];
        const float score = x + g;
        // Strict >: a lane visits its actions in increasing order, so it keeps the first of
        // several equal scores.
        if (score > best) {
            best = score;
            best_a = a;
        }
        // One exponential per element: if x is a new maximum, rescale the old sum (exp(-inf) = 0
        // on the first element); otherwise add exp(x - m).
        if (x > m) {
            s = s * __expf(m - x) + 1.0f;
            m = x;
        } else {
            s += __expf(x - m);
        }
    }

    // Butterfly merge across the warp. A lane that saw no action (A < 32) holds m = -inf, s = 0:
    // the scale factors are guarded so that -inf - (-inf) = NaN never reaches __expf.
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float m2 = __shfl_xor_sync(FULL_MASK, m, offset);
        const float s2 = __shfl_xor_sync(FULL_MASK, s, offset);
        const float best2 = __shfl_xor_sync(FULL_MASK, best, offset);
        const int best_a2 = __shfl_xor_sync(FULL_MASK, best_a, offset);
        const float mm = fmaxf(m, m2);
        s = (m == mm ? s : s * __expf(m - mm)) + (m2 == mm ? s2 : s2 * __expf(m2 - mm));
        m = mm;
        // Equal scores from different lanes: the lower action wins, whatever the merge order.
        if (best2 > best || (best2 == best && best_a2 < best_a)) {
            best = best2;
            best_a = best_a2;
        }
    }

    if (lane == 0) {
        actions[row] = best_a;
        // log softmax(x)[a] = (x[a] - m) - log(s); x[a] was just read, so this is an L2 hit.
        log_probs[row] = (x_row[best_a] - m) - logf(s);
    }
}

// logits, gumbel, actions, log_probs are device pointers
extern "C" void solve(const float* logits, const float* gumbel, int* actions, float* log_probs,
                      int B, int A) {
    const int threads = 256;  // 8 warps, so 8 rows per block
    const int rows_per_block = threads / 32;
    gumbel_max_kernel<<<(B + rows_per_block - 1) / rows_per_block, threads>>>(
        logits, gumbel, actions, log_probs, B, A);
}
