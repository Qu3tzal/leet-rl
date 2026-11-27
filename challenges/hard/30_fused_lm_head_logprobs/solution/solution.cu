#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// Fused LM head + log-softmax + entropy. Each block computes 128 x 128 tiles of logits with bf16
// tensor-core MMAs (mma.sync m16n8k16, float32 accumulators) and folds every tile into per-token
// running statistics while the tile is still in registers. Nothing of size N x V ever reaches
// memory.
//
// A block has 4 warps and owns 128 tokens. Warp w owns tokens [32w, 32w + 32) against all 128
// columns of a vocabulary tile, so every row of a tile lives inside one warp: the softmax
// reductions need only shuffles between the 4 threads that share a row.

constexpr int BM = 128;  // tokens per block
constexpr int BN = 128;  // vocabulary columns per tile
constexpr int BK = 32;   // hidden (K) slice per pipeline stage
constexpr int STAGES = 3;
constexpr int THREADS = 128;
constexpr int TILE_BYTES = BM * BK * 2;      // one operand slice: 8 KB (BM == BN)
constexpr int STAGE_BYTES = 2 * TILE_BYTES;  // hidden slice + weight slice
// 3 stages x 16 KB = 48 KB of shared memory, so two blocks fit on an SM. While one block waits
// at its barrier or issues its copies, the other keeps the tensor cores busy; with 4 stages
// (64 KB, one block per SM) the kernel was at least 30% slower on an RTX 4090.
constexpr float NEG_BIG = -1e30f;  // a finite "-inf": 0 * NEG_BIG is 0, not NaN

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// A slice row holds 32 bf16 = 64 bytes = four 16-byte chunks. ldmatrix reads one chunk of 8
// consecutive rows at a time; unswizzled, those 8 addresses fall into only 2 of the 8 groups of
// 4 banks (4-way conflicts). XOR-ing the chunk index with (row / 2) % 4 spreads them over all 8.
__device__ __forceinline__ uint32_t swizzle(int row, int chunk) {
    return row * (BK * 2) + ((chunk ^ ((row >> 1) & 3)) << 4);
}

// 16-byte asynchronous copy global -> shared that bypasses registers. src_bytes = 0 zero-fills
// the destination: that is how rows past N or V and columns past H are padded.
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// Loads four 8 x 8 bf16 matrices; lane l supplies the address of row l % 8 of matrix l / 8.
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// c (16 x 8, float32) += a (16 x 16, bf16, row-major) * b (16 x 8, bf16, column-major).
__device__ __forceinline__ void mma_bf16(float c[4], const uint32_t a[4], uint32_t b0,
                                         uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A row of a tile is spread over the 4 threads of a quad (lanes 4g .. 4g + 3).
__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}
__device__ __forceinline__ float quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}

__global__ void __launch_bounds__(THREADS)
    lm_head_partial_kernel(const __nv_bfloat16* __restrict__ hidden,
                           const __nv_bfloat16* __restrict__ weight,
                           const int* __restrict__ tokens, float* __restrict__ part_max,
                           float* __restrict__ part_sum, float* __restrict__ part_u,
                           float* __restrict__ target, float inv_temp, int N, int H, int V,
                           int tiles_per_split) {
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;  // MMA fragment coordinates: row group, column pair
    const int row0 = blockIdx.x * BM;
    const int split = blockIdx.y;
    const int v_start = split * tiles_per_split * BN;
    const int v_end = min(v_start + tiles_per_split * BN, V);
    const int v_tiles = (v_end - v_start + BN - 1) / BN;
    const int k_tiles = (H + BK - 1) / BK;
    const int total = v_tiles * k_tiles;  // (vocabulary tile, K slice) pairs, in that order

    // ---- the copy pipeline ----
    // Thread tid copies chunk column ch of rows r0, r0 + 32, r0 + 64, r0 + 96 of both operand
    // slices. Those rows share one swizzle pattern (their difference is a multiple of 8), so
    // the shared offsets are precomputed and the copy loop only advances two pointers. H is a
    // multiple of 8, so a 16-byte chunk lies either entirely inside a row or entirely past it.
    constexpr int ROW_STEP = THREADS / 4;
    const int r0 = tid >> 2, ch = tid & 3;
    const uint32_t dst0 = swizzle(r0, ch);
    const __nv_bfloat16* a_src = hidden + (size_t)(row0 + r0) * H + ch * 8;
    const __nv_bfloat16* b_src = weight + (size_t)(v_start + r0) * H + ch * 8;
    int pf = 0, pf_kt = 0, pf_stage = 0, pf_v = v_start + r0;  // the next copy to issue
    // The prefetch runs STAGES - 1 slices ahead of the math, straight across vocabulary tile
    // boundaries, so the pipeline never drains between tiles.
    auto prefetch = [&]() {
        if (pf < total) {
            const uint32_t a_dst = smem_u32(smem + pf_stage * STAGE_BYTES) + dst0;
            const uint32_t b_dst = a_dst + TILE_BYTES;
            const bool k_ok = pf_kt * BK + ch * 8 < H;
#pragma unroll
            for (int i = 0; i < BM / ROW_STEP; ++i) {
                const bool a_ok = k_ok && row0 + r0 + i * ROW_STEP < N;
                const bool b_ok = k_ok && pf_v + i * ROW_STEP < V;
                const size_t step = (size_t)i * ROW_STEP * H;
                cp_async16(a_dst + i * ROW_STEP * BK * 2, a_ok ? a_src + step : hidden,
                           a_ok ? 16 : 0);
                cp_async16(b_dst + i * ROW_STEP * BK * 2, b_ok ? b_src + step : weight,
                           b_ok ? 16 : 0);
            }
        }
        cp_async_commit();  // possibly an empty group: keeps the group count uniform
        ++pf;
        if (++pf_stage == STAGES) pf_stage = 0;
        a_src += BK;
        b_src += BK;
        if (++pf_kt == k_tiles) {  // next vocabulary tile: rewind the hidden rows, and move
            pf_kt = 0;             // the weight pointer down to the next BN rows
            pf_v += BN;
            a_src -= (size_t)k_tiles * BK;
            b_src += (size_t)BN * H - (size_t)k_tiles * BK;
        }
    };

    // ---- per-token state ----
    // This thread's 4 rows are (mi, h) -> token row0 + 32 warp + 16 mi + 8 h + g. Running
    // statistics of z = logits / temperature over the columns seen so far:
    //   m = max z,  s = sum e^(z - m),  u = sum (z - m) e^(z - m),  tgt = z[token].
    int tok[2][2];
    float m[2][2], s[2][2], u[2][2], tgt[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = row0 + warp * 32 + mi * 16 + h * 8 + g;
            tok[mi][h] = n < N ? tokens[n] : -1;
            m[mi][h] = NEG_BIG;
            s[mi][h] = u[mi][h] = tgt[mi][h] = 0.0f;
        }

    // acc[mi][ni] is the 16 x 8 MMA tile (rows 16 mi .., columns 8 ni ..) of this warp. Thread
    // (g, t) holds its elements (g, 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1).
    float acc[2][16][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 16; ++ni)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[mi][ni][j] = 0.0f;

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) prefetch();

    int stage = 0;
    for (int vt = 0; vt < v_tiles; ++vt) {
        for (int kt = 0; kt < k_tiles; ++kt) {
            cp_async_wait<STAGES - 2>();  // this thread's copies for this slice have landed;
            __syncthreads();  // after the barrier everyone's have, and the oldest stage is free
            prefetch();

            const uint32_t a_base = smem_u32(smem + stage * STAGE_BYTES);
            const uint32_t b_base = a_base + TILE_BYTES;
            if (++stage == STAGES) stage = 0;
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) {
                // A fragments (16 x 16 per m tile): lane l points at row l % 16, chunk l / 16.
                uint32_t a[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    ldmatrix_x4(a[mi], a_base + swizzle(warp * 32 + mi * 16 + (lane & 15),
                                                        kk * 2 + (lane >> 4)));
                // B fragments of two 8-column tiles at once: matrix j = l / 8 covers columns
                // 8 (j / 2) .. and K half j % 2. The weight is stored [V, H], which is exactly
                // the column-major B operand the instruction expects: no transpose needed.
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    uint32_t b[4];
                    ldmatrix_x4(b, b_base + swizzle(np * 16 + ((lane >> 4) << 3) + (lane & 7),
                                                    kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        mma_bf16(acc[mi][2 * np], a[mi], b[0], b[1]);
                        mma_bf16(acc[mi][2 * np + 1], a[mi], b[2], b[3]);
                    }
                }
            }
        }

        // ---- a vocabulary tile is complete: fold it into the running statistics ----
        const int v0 = v_start + vt * BN;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float tile_max = NEG_BIG;
#pragma unroll
                for (int ni = 0; ni < 16; ++ni)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int col = v0 + ni * 8 + 2 * t + j;
                        // Columns past V come from zero-filled weight rows (logit 0): they
                        // must not count, so they become NEG_BIG, whose exp is 0.
                        const float z = col < V ? acc[mi][ni][2 * h + j] * inv_temp : NEG_BIG;
                        acc[mi][ni][2 * h + j] = z;
                        tile_max = fmaxf(tile_max, z);
                        if (col == tok[mi][h]) tgt[mi][h] = z;
                    }
                const float m_new = fmaxf(m[mi][h], quad_max(tile_max));
                float se = 0.0f, ue = 0.0f;
#pragma unroll
                for (int ni = 0; ni < 16; ++ni)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float d = acc[mi][ni][2 * h + j] - m_new;  // <= 0
                        const float e = __expf(d);
                        se += e;
                        ue = fmaf(d, e, ue);
                    }
                se = quad_sum(se);
                ue = quad_sum(ue);
                // Moving the reference point from m to m_new multiplies every old e^(z - m) by
                // alpha and shifts every old (z - m) by (m - m_new).
                const float alpha = __expf(m[mi][h] - m_new);
                u[mi][h] = alpha * fmaf(m[mi][h] - m_new, s[mi][h], u[mi][h]) + ue;
                s[mi][h] = fmaf(alpha, s[mi][h], se);
                m[mi][h] = m_new;
            }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 16; ++ni)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[mi][ni][j] = 0.0f;
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = row0 + warp * 32 + mi * 16 + h * 8 + g;
            // At most one thread of the quad saw the target column; the others hold 0.
            const float tg = quad_sum(tgt[mi][h]);
            if (t == 0 && n < N) {
                const size_t o = (size_t)split * N + n;
                part_max[o] = m[mi][h];
                part_sum[o] = s[mi][h];
                part_u[o] = u[mi][h];
                if (tok[mi][h] >= v_start && tok[mi][h] < v_end) target[n] = tg;
            }
        }
}

// One thread per token merges the statistics of all vocabulary splits, rescaled to the global
// max M, and writes the two outputs.
__global__ void combine_kernel(const float* __restrict__ part_max,
                               const float* __restrict__ part_sum,
                               const float* __restrict__ part_u, const float* __restrict__ target,
                               float* __restrict__ log_probs, float* __restrict__ entropy, int N,
                               int splits) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float M = NEG_BIG;
    for (int k = 0; k < splits; ++k) M = fmaxf(M, part_max[(size_t)k * N + n]);
    float S = 0.0f, U = 0.0f;
    for (int k = 0; k < splits; ++k) {
        const size_t o = (size_t)k * N + n;
        const float a = expf(part_max[o] - M);
        S = fmaf(a, part_sum[o], S);
        U += a * fmaf(part_max[o] - M, part_sum[o], part_u[o]);
    }
    const float log_s = logf(S);
    log_probs[n] = target[n] - M - log_s;  // z[token] - log Z
    entropy[n] = log_s - U / S;            // -sum p log p
}

static int cdiv(int a, int b) { return (a + b - 1) / b; }

// hidden, weight, tokens, log_probs, entropy are device pointers
extern "C" void solve(const __nv_bfloat16* hidden, const __nv_bfloat16* weight, const int* tokens,
                      float* log_probs, float* entropy, float temperature, int N, int H, int V) {
    static int sms = 0;
    static float* scratch = nullptr;
    static size_t capacity = 0;
    if (sms == 0) {
        int dev;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    const int n_tiles = cdiv(N, BM), v_tiles = cdiv(V, BN);
    // 4,096 tokens are only 32 token tiles for 128 SMs, so the vocabulary is split as well
    // (like split-K in a GEMM, or flash-decoding) to get about two blocks per SM. Recomputing
    // the count from the tiles per split guarantees that no split is empty.
    int splits = max(1, min(v_tiles, cdiv(2 * sms, n_tiles)));
    const int tiles_per_split = cdiv(v_tiles, splits);
    splits = cdiv(v_tiles, tiles_per_split);

    // Per-split statistics [3][splits][N] plus the target logits [N], kept between calls.
    const size_t need = (3 * (size_t)splits + 1) * N;
    if (need > capacity) {
        cudaFree(scratch);
        cudaMalloc(&scratch, need * sizeof(float));
        capacity = need;
    }
    float* part_max = scratch;
    float* part_sum = part_max + (size_t)splits * N;
    float* part_u = part_sum + (size_t)splits * N;
    float* target = part_u + (size_t)splits * N;

    // blockIdx.x (token tiles) varies fastest: blocks running at the same time work on the same
    // vocabulary split, so each weight tile comes from DRAM once and then from L2.
    lm_head_partial_kernel<<<dim3(n_tiles, splits), THREADS, STAGES * STAGE_BYTES>>>(
        hidden, weight, tokens, part_max, part_sum, part_u, target, 1.0f / temperature, N, H, V,
        tiles_per_split);
    combine_kernel<<<cdiv(N, 256), 256>>>(part_max, part_sum, part_u, target, log_probs, entropy,
                                          N, splits);
}
