#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <math.h>

// One PPO step in three kernels, no autograd, no host synchronization:
//
//   1. rows_kernel     each block takes BM rows of the minibatch and runs the whole forward and
//                      backward pass for them, writing the gradient of ITS rows' share of the loss
//                      (a full P-vector) to its own row of a scratch buffer. This is data
//                      parallelism inside one GPU: every block is a "worker" with a gradient shard.
//   2. reduce_kernel   sums the shards (the "all-reduce") and the squares of the result per block,
//                      for the clipping norm.
//   3. adam_kernel     finishes the norm, clips, and applies Adam to the flat parameter vector.
//
// params = [W1 (D x H) | b1 (H) | Wp (H x A) | bp (A) | wv (H) | bv (1)]. Sizes: D <= 128,
// H <= 256 (thread j of a block owns hidden column j), A <= 32.

constexpr int NT = 256;  // threads per rows_kernel block
constexpr int KD = 16;   // rows of W1 per shared-memory chunk

struct Layout {
    int b1, Wp, bp, wv, bv, P;
};

__host__ __device__ inline Layout layout(int D, int H, int A) {
    Layout L;
    L.b1 = D * H;
    L.Wp = L.b1 + H;
    L.bp = L.Wp + H * A;
    L.wv = L.bp + A;
    L.bv = L.wv + H;
    L.P = L.bv + 1;
    return L;
}

// Shared-memory geometry. Obs rows are padded to a multiple of 8 features (aligned float4 reads);
// the hidden rows and the rows of the staged head weights get an odd stride, so that a warp
// walking down a column (one row per lane) hits 32 different banks.
__host__ __device__ inline int obs_stride(int D) { return (D + 7) & ~7; }
__host__ __device__ inline int hid_stride(int H) { return H | 1; }
// The heads are one [BM, H] x [H, A + 1] product (the logits, then the value) whose output
// dimension is padded to a multiple of 4: AP outputs, computed 4 at a time.
__host__ __device__ inline int padded_heads(int A) { return (A + 1 + 3) & ~3; }

inline size_t rows_smem_floats(int BM, int D, int H, int A) {
    const int AP = padded_heads(A);
    return (size_t)BM * obs_stride(D) + (size_t)A * BM + (size_t)KD * NT + (size_t)H * (AP + 1) +
           (size_t)BM * hid_stride(H) + (size_t)A * BM + 6 * (size_t)BM;
}

template <int BM>
__global__ void __launch_bounds__(NT)
rows_kernel(const float* __restrict__ obs, const int* __restrict__ actions,
            const float* __restrict__ old_log_probs, const float* __restrict__ advantages,
            const float* __restrict__ returns, const float* __restrict__ params,
            float* __restrict__ partial, float* __restrict__ loss_partial, float clip_eps,
            float vf_coef, float ent_coef, int B, int D, int H, int A) {
    constexpr int RW = BM / 8;  // rows per warp in the trunk (8 warps cover the BM rows)
    const int DS = obs_stride(D), HS = hid_stride(H), AP = padded_heads(A), WS = AP + 1;
    extern __shared__ float4 smem4[];
    float* smem = reinterpret_cast<float*>(smem4);
    // The two buffers read as float4 come first; all sizes before them are multiples of 4.
    float* obs_s = smem;               // [BM][DS]  obs tile, zero-padded
    float* dz_s = obs_s + BM * DS;     // [A][BM]   dL/dlogits, transposed
    float* w1_s = dz_s + A * BM;       // [KD][NT]  a chunk of W1; later the heads' partial sums
    float* wh_s = w1_s + KD * NT;      // [H][WS]   row j = (Wp[j, :], wv[j], zero padding)
    float* h_s = wh_s + H * WS;        // [BM][HS]  h, later overwritten in place by dL/dpre
    float* z_s = h_s + BM * HS;        // [A][BM]   logits, transposed
    float* val_s = z_s + A * BM;       // [BM]      values
    float* dv_s = val_s + BM;          // [BM]      dL/dvalue
    float* adv_s = dv_s + BM;          // [BM]      per-row inputs
    float* old_s = adv_s + BM;
    float* ret_s = old_s + BM;
    int* act_s = reinterpret_cast<int*>(ret_s + BM);

    const Layout L = layout(D, H, A);
    const float* W1 = params;
    const float* b1 = params + L.b1;
    const float* Wp = params + L.Wp;
    const float* bp = params + L.bp;
    const float* wv = params + L.wv;
    const float bv = params[L.bv];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row0 = blockIdx.x * BM;
    const int rows = min(BM, B - row0);
    const float invB = 1.0f / B;

    // ---- Stage the inputs. The head weights are copied asynchronously (cp.async): they are
    // only needed after the trunk, so their latency hides behind it.
    for (int i = tid; i < H * A; i += NT)
        __pipeline_memcpy_async(&wh_s[(i / A) * WS + i % A], &Wp[i], sizeof(float));
    for (int j = tid; j < H; j += NT) {
        __pipeline_memcpy_async(&wh_s[j * WS + A], &wv[j], sizeof(float));
        for (int o = A + 1; o < WS; ++o) wh_s[j * WS + o] = 0.0f;
    }
    __pipeline_commit();
    for (int i = tid; i < BM * DS; i += NT) {  // rows past the batch and padding are zero
        const int r = i / DS, d = i % DS;
        obs_s[i] = r < rows && d < D ? obs[(size_t)(row0 + r) * D + d] : 0.0f;
    }
    if (tid < BM) {
        const bool valid = tid < rows;
        act_s[tid] = valid ? actions[row0 + tid] : 0;
        adv_s[tid] = valid ? advantages[row0 + tid] : 0.0f;
        old_s[tid] = valid ? old_log_probs[row0 + tid] : 0.0f;
        ret_s[tid] = valid ? returns[row0 + tid] : 0.0f;
    }

    // ---- Forward trunk, register-tiled: warp w computes rows RW*w .. RW*w + RW-1 and lane l the
    // columns l, l + 32, ..., l + 224. Per feature a thread reads RW obs values (broadcasts) and
    // 8 W1 values for 8 * RW FMAs. (One value per FMA would leave the kernel bound by the 128
    // bytes per clock that shared memory delivers to the registers, broadcasts included.)
    // W1 goes through shared memory KD rows at a time; thread t loads column t of the next chunk
    // into registers while the current chunk is being used.
    float pf[KD];
#pragma unroll
    for (int k = 0; k < KD; ++k) pf[k] = k < D && tid < H ? W1[(size_t)k * H + tid] : 0.0f;
    float acc[RW][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float bias = b1[min(lane + 32 * i, H - 1)];  // clamped: unused columns are dropped
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[r][i] = bias;
    }
    const float* xrow = obs_s + RW * warp * DS;
    for (int d0 = 0; d0 < D; d0 += KD) {
        __syncthreads();  // the previous chunk has been consumed (first pass: obs_s is staged)
#pragma unroll
        for (int k = 0; k < KD; ++k) w1_s[k * NT + tid] = pf[k];
        __syncthreads();
        if (d0 + KD < D) {
#pragma unroll
            for (int k = 0; k < KD; ++k) {
                const int d = d0 + KD + k;
                pf[k] = d < D && tid < H ? W1[(size_t)d * H + tid] : 0.0f;
            }
        }
        const int kd = min(KD, D - d0);
#pragma unroll 4
        for (int k = 0; k < kd; ++k) {
            float w[8], x[RW];
#pragma unroll
            for (int i = 0; i < 8; ++i) w[i] = w1_s[k * NT + lane + 32 * i];
#pragma unroll
            for (int r = 0; r < RW; ++r) x[r] = xrow[r * DS + d0 + k];
#pragma unroll
            for (int r = 0; r < RW; ++r)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r][i] += x[r] * w[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = lane + 32 * i;
        if (j < H)
#pragma unroll
            for (int r = 0; r < RW; ++r) h_s[(RW * warp + r) * HS + j] = tanhf(acc[r][i]);
    }
    __pipeline_wait_prior(0);
    __syncthreads();

    // ---- Heads: [BM, H] x [H, AP], register-tiled too. Thread (rg, g, s) computes 4 rows x 4
    // outputs over the s-th slice of the hidden units (16 FMAs per 8 shared loads); the S slices
    // keep all threads busy and are summed at the end.
    {
        const int RG = BM / 4, groups = AP / 4, S = NT / (RG * groups);
        const int rg = tid % RG, g = (tid / RG) % groups, sl = tid / (RG * groups);
        float* hp_s = w1_s;  // [S][BM][AP] partial sums (fits: S * BM * AP <= 16 * NT)
        if (sl < S) {
            const int chunk = (H + S - 1) / S;
            const int j_end = min(H, (sl + 1) * chunk);
            float acc4[4][4] = {};
#pragma unroll 4
            for (int j = sl * chunk; j < j_end; ++j) {
                float hv[4], w[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) hv[k] = h_s[(4 * rg + k) * HS + j];
#pragma unroll
                for (int o = 0; o < 4; ++o) w[o] = wh_s[j * WS + 4 * g + o];
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int o = 0; o < 4; ++o) acc4[k][o] += hv[k] * w[o];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k)
#pragma unroll
                for (int o = 0; o < 4; ++o) hp_s[(sl * BM + 4 * rg + k) * AP + 4 * g + o] = acc4[k][o];
        }
        __syncthreads();
        for (int i = tid; i < BM * (A + 1); i += NT) {
            const int r = i % BM, o = i / BM;
            float v = 0.0f;
            for (int k = 0; k < S; ++k) v += hp_s[(k * BM + r) * AP + o];
            if (o < A)
                z_s[o * BM + r] = v + bp[o];
            else
                val_s[r] = v + bv;
        }
        __syncthreads();
    }

    // ---- Loss, dL/dlogits and dL/dvalue: one thread (of warp 0) per row.
    if (warp == 0) {
        const int r = lane;
        float row_loss = 0.0f;
        if (r >= BM) {
        } else if (r >= rows) {  // padding rows contribute nothing
            for (int a = 0; a < A; ++a) dz_s[a * BM + r] = 0.0f;
            dv_s[r] = 0.0f;
        } else {
            float zmax = -INFINITY;
            for (int a = 0; a < A; ++a) zmax = fmaxf(zmax, z_s[a * BM + r]);
            float sum = 0.0f;
            for (int a = 0; a < A; ++a) sum += expf(z_s[a * BM + r] - zmax);
            const float lse = zmax + logf(sum);
            float ent = 0.0f;  // entropy = -sum p log p, with log p = z - lse (never log(0))
            for (int a = 0; a < A; ++a) {
                const float lp = z_s[a * BM + r] - lse;
                ent -= expf(lp) * lp;
            }
            const int act = act_s[r];
            const float adv = adv_s[r];
            const float ratio = expf(z_s[act * BM + r] - lse - old_s[r]);
            const float surr1 = ratio * adv;
            const float surr2 = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps) * adv;
            // d loss / d log pi(act): the surrogate only has a gradient where min() picks the
            // unclipped term, and there d(ratio * adv) / d log pi = ratio * adv.
            const float c = surr1 <= surr2 ? -surr1 * invB : 0.0f;
            const float k = ent_coef * invB;
            for (int a = 0; a < A; ++a) {
                const float lp = z_s[a * BM + r] - lse;
                const float p = expf(lp);
                // d/dz_a of  c * log pi(act) - (ent_coef / B) * entropy
                dz_s[a * BM + r] = (a == act ? c : 0.0f) - p * c + k * p * (lp + ent);
            }
            const float err = val_s[r] - ret_s[r];
            dv_s[r] = vf_coef * err * invB;
            row_loss = -fminf(surr1, surr2) + 0.5f * vf_coef * err * err - ent_coef * ent;
        }
        for (int s = 16; s; s >>= 1) row_loss += __shfl_xor_sync(0xffffffffu, row_loss, s);
        if (tid == 0) loss_partial[blockIdx.x] = row_loss * invB;
    }
    __syncthreads();

    // ---- Backward through the heads: thread j owns hidden column j. It forms
    // dh = dz @ Wp^T + dv * wv in registers, collects the heads' weight gradients on the way
    // (every dz value read serves two FMAs), and writes dpre = dh * (1 - h^2) over h.
    // This block's gradient shard has the params layout, except that Wp's gradient is stored
    // transposed ([A][H]) so that these stores are coalesced; reduce_kernel transposes it back.
    float* g = partial + (size_t)blockIdx.x * L.P;
    if (tid < H) {
        const int j = tid;
        float h[BM], dpre[BM];
        const float wvj = wh_s[j * WS + A];
        float gwv = 0.0f;
#pragma unroll
        for (int r = 0; r < BM; ++r) {
            h[r] = h_s[r * HS + j];
            dpre[r] = dv_s[r] * wvj;  // the value head's share of dh
            gwv += h[r] * dv_s[r];
        }
        g[L.wv + j] = gwv;
#pragma unroll 4
        for (int a = 0; a < A; ++a) {
            const float w = wh_s[j * WS + a];
            const float4* dz4 = reinterpret_cast<const float4*>(dz_s + a * BM);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;  // split chains for ILP
#pragma unroll
            for (int q = 0; q < BM / 4; ++q) {
                const float4 x = dz4[q];
                dpre[4 * q] += x.x * w;
                dpre[4 * q + 1] += x.y * w;
                dpre[4 * q + 2] += x.z * w;
                dpre[4 * q + 3] += x.w * w;
                s0 += h[4 * q] * x.x;
                s1 += h[4 * q + 1] * x.y;
                s2 += h[4 * q + 2] * x.z;
                s3 += h[4 * q + 3] * x.w;
            }
            g[L.Wp + a * H + j] = (s0 + s1) + (s2 + s3);
        }
        float gb1 = 0.0f;
#pragma unroll
        for (int r = 0; r < BM; ++r) {
            dpre[r] *= 1.0f - h[r] * h[r];  // through tanh
            gb1 += dpre[r];
            h_s[r * HS + j] = dpre[r];
        }
        g[L.b1 + j] = gb1;
    }
    // Bias gradients of the heads: column sums of dz and dv.
    if (tid >= NT - 32) {  // the last warp, usually idle above when H < NT
        for (int a = tid - (NT - 32); a <= A; a += 32) {
            const float* col = a < A ? dz_s + a * BM : dv_s;
            float s = 0.0f;
            for (int r = 0; r < BM; ++r) s += col[r];
            g[a < A ? L.bp + a : L.bv] = s;
        }
    }
    __syncthreads();

    // ---- dW1 = obs^T @ dpre, register-tiled: a warp covers 8 features, lane l the columns
    // l + 32 i. Per row a thread reads 8 obs values (two broadcast float4) and 8 dpre values for
    // 64 FMAs; the stores are coalesced along the columns.
    const float* dpre_s = h_s;
    int col[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) col[i] = min(lane + 32 * i, H - 1);
    for (int d0 = 8 * warp; d0 < D; d0 += 8 * (NT / 32)) {
        float acc8[8][8] = {};
#pragma unroll 4
        for (int r = 0; r < BM; ++r) {
            const float4 xa = *reinterpret_cast<const float4*>(obs_s + r * DS + d0);
            const float4 xb = *reinterpret_cast<const float4*>(obs_s + r * DS + d0 + 4);
            const float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float y[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = dpre_s[r * HS + col[i]];
#pragma unroll
            for (int k = 0; k < 8; ++k)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc8[k][i] += x[k] * y[i];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = d0 + k, j = lane + 32 * i;
                if (d < D && j < H) g[(size_t)d * H + j] = acc8[k][i];
            }
    }
}

constexpr int RT = 256;  // threads per block of the reduce and Adam kernels

__device__ inline float block_sum(float x, float* red_s) {
    for (int s = 16; s; s >>= 1) x += __shfl_xor_sync(0xffffffffu, x, s);
    if (threadIdx.x % 32 == 0) red_s[threadIdx.x / 32] = x;
    __syncthreads();
    x = threadIdx.x < RT / 32 ? red_s[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32)
        for (int s = 16; s; s >>= 1) x += __shfl_xor_sync(0xffffffffu, x, s);
    return x;  // valid in thread 0
}

// grad = the sum of the shards, and sumsq_partial[block] = the sum of grad^2 over this block's
// entries. Each thread block covers 32 consecutive shard entries (one coalesced 128-byte segment
// per warp and shard) and its 8 warps split the shards, so many loads are in flight at once.
// Shard entry i is written to grad in the params layout (Wp's gradient is transposed back).
__global__ void __launch_bounds__(RT)
reduce_kernel(const float* __restrict__ partial, float* __restrict__ grad,
              float* __restrict__ sumsq_partial, int nblk, int P, int wp_begin, int wp_end, int H,
              int A) {
    __shared__ float part_s[RT / 32][33];
    __shared__ float red_s[32];
    const int lane = threadIdx.x % 32, slice = threadIdx.x / 32;
    const int i = blockIdx.x * 32 + lane;
    float s = 0.0f;
    if (i < P) {
#pragma unroll 8
        for (int k = slice; k < nblk; k += RT / 32) s += partial[(size_t)k * P + i];
    }
    part_s[slice][lane] = s;
    __syncthreads();
    float gi = 0.0f;
    if (threadIdx.x < 32) {
        for (int k = 0; k < RT / 32; ++k) gi += part_s[k][lane];
        if (i < P) {
            int dst = i;
            if (i >= wp_begin && i < wp_end) {  // shard layout [A][H] -> params layout [H][A]
                const int a = (i - wp_begin) / H, j = (i - wp_begin) % H;
                dst = wp_begin + j * A + a;
            }
            grad[dst] = gi;
        }
    }
    gi = block_sum(gi * gi, red_s);
    if (threadIdx.x == 0) sumsq_partial[blockIdx.x] = gi;
}

// Global-norm clipping and Adam. Every block re-sums the (few) norm partials itself, so no other
// kernel or host round trip is needed; block 0 also finishes the loss.
__global__ void __launch_bounds__(RT)
adam_kernel(const float* __restrict__ grad, const float* __restrict__ sumsq_partial, int nred,
            const float* __restrict__ loss_partial, int nblk, float* __restrict__ params,
            float* __restrict__ m, float* __restrict__ v, float* __restrict__ loss, int P,
            float max_grad_norm, float beta1, float beta2, float adam_eps, float step_size,
            float inv_sqrt_bc2) {
    __shared__ float red_s[32];
    __shared__ float coef_s;
    float s = 0.0f;
    for (int k = threadIdx.x; k < nred; k += RT) s += sumsq_partial[k];
    s = block_sum(s, red_s);
    if (threadIdx.x == 0) coef_s = fminf(1.0f, max_grad_norm / (sqrtf(s) + 1e-6f));
    __syncthreads();
    if (blockIdx.x == 0) {
        float l = 0.0f;
        for (int k = threadIdx.x; k < nblk; k += RT) l += loss_partial[k];
        l = block_sum(l, red_s);
        if (threadIdx.x == 0) loss[0] = l;
    }
    const int i = blockIdx.x * RT + threadIdx.x;
    if (i >= P) return;
    const float gi = grad[i] * coef_s;
    const float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    const float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    params[i] -= step_size * mi / (sqrtf(vi) * inv_sqrt_bc2 + adam_eps);
}

// Scratch memory, grown on demand and reused across calls (cudaMalloc is far too slow to call
// on every step, and cudaFree synchronizes the device).
static float* scratch = nullptr;
static size_t scratch_floats = 0;

static float* get_scratch(size_t n) {
    if (n > scratch_floats) {
        if (scratch) cudaFree(scratch);
        cudaMalloc(&scratch, n * sizeof(float));
        scratch_floats = n;
    }
    return scratch;
}

template <int BM>
static void launch_rows(int nblk, size_t smem, const float* obs, const int* actions,
                        const float* old_log_probs, const float* advantages, const float* returns,
                        const float* params, float* partial, float* loss_partial, float clip_eps,
                        float vf_coef, float ent_coef, int B, int D, int H, int A) {
    static bool configured = false;
    if (!configured) {  // allow more than the default 48 KB of dynamic shared memory
        cudaFuncSetAttribute(rows_kernel<BM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             99 * 1024);
        configured = true;
    }
    rows_kernel<BM><<<nblk, NT, smem>>>(obs, actions, old_log_probs, advantages, returns, params,
                                        partial, loss_partial, clip_eps, vf_coef, ent_coef, B, D,
                                        H, A);
}

// obs, actions, old_log_probs, advantages, returns, params, adam_m, adam_v, loss are device pointers
extern "C" void solve(const float* obs, const int* actions, const float* old_log_probs,
                      const float* advantages, const float* returns, float* params, float* adam_m,
                      float* adam_v, float* loss, int step, float clip_eps, float vf_coef,
                      float ent_coef, float lr, float beta1, float beta2, float adam_eps,
                      float max_grad_norm, int B, int D, int H, int A) {
    const Layout L = layout(D, H, A);
    // 32 rows per block keeps 128 blocks busy at B = 4,096; the largest shapes need 16 to fit
    // in shared memory.
    const int BM = rows_smem_floats(32, D, H, A) * sizeof(float) <= 99 * 1024 ? 32 : 16;
    const int nblk = (B + BM - 1) / BM;
    const int nred = (L.P + 31) / 32;  // reduce_kernel blocks
    float* partial = get_scratch((size_t)nblk * L.P + nblk + L.P + nred);
    float* loss_partial = partial + (size_t)nblk * L.P;
    float* grad = loss_partial + nblk;
    float* sumsq_partial = grad + L.P;

    const size_t smem = rows_smem_floats(BM, D, H, A) * sizeof(float);
    if (BM == 32)
        launch_rows<32>(nblk, smem, obs, actions, old_log_probs, advantages, returns, params,
                        partial, loss_partial, clip_eps, vf_coef, ent_coef, B, D, H, A);
    else
        launch_rows<16>(nblk, smem, obs, actions, old_log_probs, advantages, returns, params,
                        partial, loss_partial, clip_eps, vf_coef, ent_coef, B, D, H, A);
    reduce_kernel<<<nred, RT>>>(partial, grad, sumsq_partial, nblk, L.P, L.Wp, L.bp, H, A);
    // Bias corrections in double on the host: 1 - beta2^t loses digits in float32 for small t.
    const double bc1 = 1.0 - pow((double)beta1, step);
    const double bc2 = 1.0 - pow((double)beta2, step);
    adam_kernel<<<(L.P + RT - 1) / RT, RT>>>(grad, sumsq_partial, nred, loss_partial, nblk,
                                             params, adam_m, adam_v, loss, L.P, max_grad_norm,
                                             beta1, beta2, adam_eps, (float)(lr / bc1),
                                             (float)(1.0 / sqrt(bc2)));
}
