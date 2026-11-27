#include <cuda_runtime.h>

// One warp per row. Lane l holds elements l, l + 32, l + 64, ... of its row in registers (K per
// lane, a compile-time constant so the array stays in registers), so the row is read from memory
// once and its gradient written once. Consecutive lanes touch consecutive addresses: every load
// and store instruction of a warp moves one contiguous 128-byte segment.
template <int K>
__global__ void ppo_kernel(const float* __restrict__ logits, const int* __restrict__ actions,
                           const float* __restrict__ old_log_probs,
                           const float* __restrict__ advantages, float* __restrict__ loss,
                           float* __restrict__ grad_logits, float clip_eps, float ent_coef, int B,
                           int A) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= B) return;  // a whole warp leaves together, so the shuffles below stay full-warp
    const float* x_row = logits + (size_t)row * A;
    float* g_row = grad_logits + (size_t)row * A;

    float x[K];
    float m = -INFINITY;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int j = lane + 32 * k;
        x[k] = j < A ? x_row[j] : -INFINITY;
        m = fmaxf(m, x[k]);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));

    // s = sum e^z and t = sum e^z z with z = x - m, both from registers. Then
    // log p_j = z_j - log s and H = -sum p log p = log s - t / s.
    float s = 0.0f, t = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (lane + 32 * k < A) {
            const float z = x[k] - m;
            const float e = expf(z);
            s += e;
            t += e * z;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xffffffff, s, o);
        t += __shfl_xor_sync(0xffffffff, t, o);
    }
    const float log_s = logf(s);
    const float entropy = log_s - t / s;

    // The ratio in log space; x[a] is re-read (a cache hit) rather than fished out of a register
    // array with a dynamic index, which would force the array into local memory.
    const int a = actions[row];
    const float ratio = expf(x_row[a] - m - log_s - old_log_probs[row]);
    const float adv = advantages[row];
    const float clipped_ratio = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps);
    const float surrogate = fminf(ratio * adv, clipped_ratio * adv);
    // Gradient flows through the surrogate only where its unclipped term is the minimum.
    const bool clipped =
        (adv > 0.0f && ratio > 1.0f + clip_eps) || (adv < 0.0f && ratio < 1.0f - clip_eps);
    const float G = clipped ? 0.0f : adv * ratio;

    // grad_j = (p_j (G + ent_coef (log p_j + H)) - G [j == a]) / B
    const float inv_B = 1.0f / B, inv_s = 1.0f / s;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int j = lane + 32 * k;
        if (j < A) {
            const float z = x[k] - m;
            const float p = expf(z) * inv_s;
            const float g = p * (G + ent_coef * (z - log_s + entropy)) - (j == a ? G : 0.0f);
            g_row[j] = g * inv_B;
        }
    }
    // One atomic per row into the zeroed scalar. The summation order (and so the last bits of
    // the loss) varies from run to run; a deterministic version would write per-row losses and
    // sum them in a second pass, as the compiled PyTorch solution does.
    if (lane == 0) atomicAdd(loss, (-surrogate - ent_coef * entropy) * inv_B);
}

template <int K>
static void launch(const float* logits, const int* actions, const float* old_log_probs,
                   const float* advantages, float* loss, float* grad_logits, float clip_eps,
                   float ent_coef, int B, int A) {
    const int warps = 4;  // rows per block
    ppo_kernel<K><<<(B + warps - 1) / warps, 32 * warps>>>(
        logits, actions, old_log_probs, advantages, loss, grad_logits, clip_eps, ent_coef, B, A);
}

// logits, actions, old_log_probs, advantages, loss, grad_logits are device pointers
extern "C" void solve(const float* logits, const int* actions, const float* old_log_probs,
                      const float* advantages, float* loss, float* grad_logits, float clip_eps,
                      float ent_coef, int B, int A) {
    cudaMemsetAsync(loss, 0, sizeof(float));
    // Registers per lane for the row: the smallest power of two K with 32 K >= A.
    const int K = (A + 31) / 32;
    auto run = K <= 1    ? launch<1>
               : K <= 2  ? launch<2>
               : K <= 4  ? launch<4>
               : K <= 8  ? launch<8>
               : K <= 16 ? launch<16>
               : K <= 32 ? launch<32>
               : K <= 64 ? launch<64>
                         : launch<128>;
    run(logits, actions, old_log_probs, advantages, loss, grad_logits, clip_eps, ent_coef, B, A);
}
