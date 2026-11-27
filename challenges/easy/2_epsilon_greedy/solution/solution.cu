#include <cuda_runtime.h>
#include <stdint.h>

// Every Q-value is read exactly once, so its cache lines should be the first ones L2 drops when
// it needs room. Without that hint, the Q-value stream pushes out whatever L2 holds, typically
// data the caller has just written and that is not yet in DRAM, and those write-backs then cost
// DRAM time inside this kernel. createpolicy builds an L2 "evict first" policy, and the
// L2::cache_hint loads below apply it. L1 keeps its normal policy: thread_per_row relies on L1
// to serve the sectors that one load instruction brings in to the warp's next loads.
__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

// Loads VEC consecutive floats with one instruction (a 4-, 8- or 16-byte load). The caller
// guarantees that p is aligned to 4 * VEC bytes.
__device__ __forceinline__ void load(const float* p, float (&v)[1], uint64_t policy) {
    asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;"
                 : "=f"(v[0])
                 : "l"(p), "l"(policy));
}
__device__ __forceinline__ void load(const float* p, float (&v)[2], uint64_t policy) {
    asm volatile("ld.global.L2::cache_hint.v2.f32 {%0, %1}, [%2], %3;"
                 : "=f"(v[0]), "=f"(v[1])
                 : "l"(p), "l"(policy));
}
__device__ __forceinline__ void load(const float* p, float (&v)[4], uint64_t policy) {
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3])
                 : "l"(p), "l"(policy));
}

// Short rows (A <= 32, such as Atari's 18 actions): one thread per row. A warp would leave most
// of its lanes idle on 18 elements and then spend five shuffle rounds combining them; a thread
// scans its row in registers with no communication at all. The 32 threads of a warp read 32
// consecutive rows, one contiguous 32 * A * 4-byte span, so DRAM traffic stays efficient: the
// sectors a load brings into L1 serve the same warp's next loads.
template <int VEC>
__global__ void thread_per_row(const float* __restrict__ q_values,
                               const float* __restrict__ uniforms,
                               const int* __restrict__ random_actions, int* __restrict__ actions,
                               float epsilon, int B, int A) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    // The shortcut: an exploring row never touches its Q-values. Only the 32-byte sectors that
    // overlap at least one greedy row are fetched from DRAM.
    if (uniforms[b] < epsilon) {
        actions[b] = random_actions[b];
        return;
    }
    const float* row = q_values + (size_t)b * A;
    const uint64_t policy = evict_first_policy();
    float best = -INFINITY;  // any finite Q-value beats it, so best_a is always a real action
    int best_a = 0;
    // A % VEC == 0, so each row splits into A / VEC vector loads. Strictly greater keeps the
    // first maximum: the lowest index wins ties.
    for (int a = 0; a < A; a += VEC) {
        float v[VEC];
        load(row + a, v, policy);
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            if (v[k] > best) {
                best = v[k];
                best_a = a + k;
            }
        }
    }
    actions[b] = best_a;
}

// Long rows (A > 32): one warp per row. Lane l reads elements l, l + 32, l + 64, ..., so each
// load instruction of the warp covers 128 contiguous bytes, then a shuffle tree combines the 32
// partial maxima. The lanes hold interleaved indices, so on equal values the tree must keep the
// lower index explicitly: "keep my own candidate" would let lane 1's index 33 beat lane 2's 2.
__global__ void warp_per_row(const float* __restrict__ q_values,
                             const float* __restrict__ uniforms,
                             const int* __restrict__ random_actions, int* __restrict__ actions,
                             float epsilon, int B, int A) {
    int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (b >= B) return;  // the same for all 32 lanes of a warp, like the branch below
    if (uniforms[b] < epsilon) {
        if (lane == 0) actions[b] = random_actions[b];
        return;
    }
    const float* row = q_values + (size_t)b * A;
    const uint64_t policy = evict_first_policy();
    float best = -INFINITY;
    int best_a = A;
    for (int a = lane; a < A; a += 32) {
        float v[1];
        load(row + a, v, policy);
        if (v[0] > best) {
            best = v[0];
            best_a = a;
        }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffffu, best, offset);
        int other_a = __shfl_down_sync(0xffffffffu, best_a, offset);
        if (other > best || (other == best && other_a < best_a)) {
            best = other;
            best_a = other_a;
        }
    }
    if (lane == 0) actions[b] = best_a;
}

// q_values, uniforms, random_actions, actions are device pointers
extern "C" void solve(const float* q_values, const float* uniforms, const int* random_actions,
                      int* actions, float epsilon, int B, int A) {
    const int threads = 256;
    if (A > 32) {
        int rows_per_block = threads / 32;
        warp_per_row<<<(B + rows_per_block - 1) / rows_per_block, threads>>>(
            q_values, uniforms, random_actions, actions, epsilon, B, A);
        return;
    }
    // Row b starts at byte 4 * A * b, so with A even every row is 8-byte aligned (float2 loads,
    // half the load instructions for A = 18), and with A a multiple of 4, 16-byte aligned.
    // Checking the base pointer too keeps this safe for any allocation.
    uintptr_t base = reinterpret_cast<uintptr_t>(q_values);
    int blocks = (B + threads - 1) / threads;
    if (A % 4 == 0 && base % 16 == 0)
        thread_per_row<4><<<blocks, threads>>>(q_values, uniforms, random_actions, actions,
                                               epsilon, B, A);
    else if (A % 2 == 0 && base % 8 == 0)
        thread_per_row<2><<<blocks, threads>>>(q_values, uniforms, random_actions, actions,
                                               epsilon, B, A);
    else
        thread_per_row<1><<<blocks, threads>>>(q_values, uniforms, random_actions, actions,
                                               epsilon, B, A);
}
