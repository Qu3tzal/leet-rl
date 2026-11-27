#include <cuda_runtime.h>
#include <stdint.h>

// Groups are short rows (G = 16 rewards is 64 bytes), so a whole warp per group would leave most
// lanes idle. Instead each group gets a "team" of `team` consecutive lanes (a power of two, at
// most 32), and a warp handles 32 / team groups side by side. Lane j of a team keeps K vectors of
// VEC rewards in registers: vectors j, j + team, j + 2 team, ... of its group, so at every step
// the warp reads one contiguous, coalesced span. For G = 16 and VEC = 4, a team is 4 lanes, each
// holding one float4, and a warp covers 8 groups (512 contiguous bytes) per load.

template <int VEC> struct Vec;
template <> struct Vec<1> { using T = float; };
template <> struct Vec<2> { using T = float2; };
template <> struct Vec<4> { using T = float4; };

__device__ __forceinline__ void unpack(float v, float* x) { x[0] = v; }
__device__ __forceinline__ void unpack(float2 v, float* x) { x[0] = v.x; x[1] = v.y; }
__device__ __forceinline__ void unpack(float4 v, float* x) {
    x[0] = v.x; x[1] = v.y; x[2] = v.z; x[3] = v.w;
}
__device__ __forceinline__ void pack(const float* x, float& v) { v = x[0]; }
__device__ __forceinline__ void pack(const float* x, float2& v) { v = make_float2(x[0], x[1]); }
__device__ __forceinline__ void pack(const float* x, float4& v) {
    v = make_float4(x[0], x[1], x[2], x[3]);
}

// Sum over the lanes of one team. Teams are aligned on multiples of `team`, so XOR offsets below
// `team` never leave the team; after log2(team) butterfly steps every lane holds the total.
// All 32 lanes execute the shuffles (inactive lanes contribute zeros), hence the full mask.
__device__ __forceinline__ float team_sum(float x, int team) {
    for (int offset = team >> 1; offset > 0; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

template <int VEC, int K>
__global__ void __launch_bounds__(256)
group_advantages_kernel(const float* __restrict__ rewards, float* __restrict__ grpo,
                        float* __restrict__ rloo, float eps, int P, int G, int team) {
    using V = typename Vec<VEC>::T;
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int p = warp * (32 / team) + lane / team;  // this lane's group (prompt)
    const int j = lane & (team - 1);                 // its rank within the team
    const int nvec = G / VEC;                        // vectors per group
    // Lanes past the last group must not return early: their team-mates' shuffles need them.
    const bool active = p < P;
    const size_t row = (size_t)p * G;

    // Load once; everything below works on registers.
    float x[K][VEC];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int v = j + k * team;
        V val = {};
        if (active && v < nvec) val = reinterpret_cast<const V*>(rewards + row)[v];
        unpack(val, x[k]);
#pragma unroll
        for (int i = 0; i < VEC; ++i) sum += x[k][i];
    }
    // The sum of a constant group is exact, and IEEE division then returns that constant
    // exactly, so its deviations below are exactly 0 (nvcc divides exactly unless fast math is on).
    const float mean = team_sum(sum, team) / (float)G;

    // Second pass, over the registers: squared deviations from the mean. Unlike
    // E[r^2] - E[r]^2, this does not cancel when the spread is small next to the mean.
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const bool valid = active && (j + k * team) < nvec;
#pragma unroll
        for (int i = 0; i < VEC; ++i) {
            x[k][i] -= mean;
            if (valid) ss += x[k][i] * x[k][i];  // empty slots would add mean^2
        }
    }
    const float std = sqrtf(team_sum(ss, team) / (float)(G - 1));  // Bessel: divide by G - 1
    const float inv = 1.0f / (std + eps);
    // r_i minus the mean of the other G - 1 rewards is G / (G - 1) times its deviation.
    // Float division: in integers, G / (G - 1) would be 1 for every G > 2.
    const float scale = (float)G / (float)(G - 1);

#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int v = j + k * team;
        if (active && v < nvec) {
            float a[VEC], b[VEC];
#pragma unroll
            for (int i = 0; i < VEC; ++i) {
                a[i] = x[k][i] * inv;
                b[i] = x[k][i] * scale;
            }
            V va, vb;
            pack(a, va);
            pack(b, vb);
            // Streaming ("evict first") stores: the outputs are not read again here, so they
            // should not push other data out of L2. Worth a few percent.
            __stcs(reinterpret_cast<V*>(grpo + row) + v, va);
            __stcs(reinterpret_cast<V*>(rloo + row) + v, vb);
        }
    }
}

template <int VEC, int K>
static void launch(const float* rewards, float* grpo, float* rloo, float eps, int P, int G,
                   int team) {
    if constexpr (VEC * K <= 32) {  // at most 32 rewards per lane: G <= 1,024
        const int threads = 256;
        const int groups_per_block = (threads / 32) * (32 / team);
        const int blocks = (P + groups_per_block - 1) / groups_per_block;
        group_advantages_kernel<VEC, K>
            <<<blocks, threads>>>(rewards, grpo, rloo, eps, P, G, team);
    }
}

template <int VEC>
static void dispatch(const float* rewards, float* grpo, float* rloo, float eps, int P, int G) {
    const int nvec = G / VEC;
    int team = 1;  // lanes per group: the next power of two of the vector count, at most 32
    while (team < nvec && team < 32) team <<= 1;
    const int per_lane = (nvec + team - 1) / team;  // vectors per lane; K rounds it up
    if (per_lane <= 1) launch<VEC, 1>(rewards, grpo, rloo, eps, P, G, team);
    else if (per_lane <= 2) launch<VEC, 2>(rewards, grpo, rloo, eps, P, G, team);
    else if (per_lane <= 4) launch<VEC, 4>(rewards, grpo, rloo, eps, P, G, team);
    else if (per_lane <= 8) launch<VEC, 8>(rewards, grpo, rloo, eps, P, G, team);
    else if (per_lane <= 16) launch<VEC, 16>(rewards, grpo, rloo, eps, P, G, team);
    else launch<VEC, 32>(rewards, grpo, rloo, eps, P, G, team);
}

// rewards, grpo_advantages, rloo_advantages are device pointers
extern "C" void solve(const float* rewards, float* grpo_advantages, float* rloo_advantages,
                      float eps, int P, int G) {
    // A float4 access needs a 16-byte aligned address: every row starts on one only if G is a
    // multiple of 4 (and the buffers are aligned, as cudaMalloc's are). Otherwise fall back to
    // float2 or scalar accesses.
    const uintptr_t addr = (uintptr_t)rewards | (uintptr_t)grpo_advantages |
                           (uintptr_t)rloo_advantages;
    if (G % 4 == 0 && addr % 16 == 0)
        dispatch<4>(rewards, grpo_advantages, rloo_advantages, eps, P, G);
    else if (G % 2 == 0 && addr % 8 == 0)
        dispatch<2>(rewards, grpo_advantages, rloo_advantages, eps, P, G);
    else
        dispatch<1>(rewards, grpo_advantages, rloo_advantages, eps, P, G);
}
