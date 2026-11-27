#include <cuda_runtime.h>
#include <stdint.h>

constexpr int H = 210, W = 160, C = 3;  // raw frame: rows, columns, interleaved RGB
constexpr int OUT = 84, K = 4;          // processed frame size, frames per stack
constexpr int ROW_BYTES = W * C;        // 480 bytes per raw row = 30 aligned 16-byte chunks
constexpr int CHUNKS = ROW_BYTES / 16;
constexpr int FRAME_BYTES = H * ROW_BYTES;
constexpr int ROWS = 12;                           // output rows per block (must divide 84)
constexpr int QUADS = ROWS * OUT / 4;              // groups of 4 output pixels: 1 per thread
constexpr int THREADS = (QUADS + 31) / 32 * 32;    // 252 quads -> 256 threads
constexpr int ITEMS = 2 * ROWS * CHUNKS;           // 16-byte chunks of the staged rows
constexpr int ITERS = (ITEMS + THREADS - 1) / THREADS;

// Half-pixel-center bilinear taps along one axis, exactly as torch computes them in float32:
// src = (i + 0.5) * in / out - 0.5, clamped at 0; taps floor(src) and floor(src) + 1 (clamped).
__device__ __forceinline__ void taps(int i, int n_in, int& i0, int& i1, float& lam) {
    float src = fmaxf((i + 0.5f) * ((float)n_in / OUT) - 0.5f, 0.0f);
    i0 = (int)src;  // src >= 0, so truncation is floor
    i1 = min(i0 + 1, n_in - 1);
    lam = src - (float)i0;
}

__device__ __forceinline__ float luminance(const uint8_t* px) {
    return 0.299f * px[0] + 0.587f * px[1] + 0.114f * px[2];
}

// One block = ROWS output rows of one environment (7 blocks per environment). Rather than having
// every output pixel gather 24 scattered bytes, the block stages the 2 * ROWS raw rows its taps
// need (a downscale by 2.5 never touches 1 row in 5) with coalesced 16-byte loads, taking the
// max of the two frames on the way. Each thread then produces 4 adjacent output pixels and moves
// them through the stack as one 32-bit word per slot.
__global__ void __launch_bounds__(THREADS)
    atari_kernel(const uint8_t* __restrict__ frames, const uint8_t* __restrict__ dones,
                 uint8_t* __restrict__ stack) {
    __shared__ __align__(16) uint8_t rgb[2 * ROWS][ROW_BYTES];
    const int n = blockIdx.y, oy0 = blockIdx.x * ROWS;
    const uint8_t* frame0 = frames + (size_t)n * 2 * FRAME_BYTES;

    // This thread's 4 output pixels: row oy0 + r, columns ox0 .. ox0 + 3. 84 = 21 * 4 and every
    // slot starts at a multiple of 4 bytes, so each quad is one aligned 32-bit word.
    const int t = threadIdx.x, r = t / (OUT / 4), ox0 = 4 * (t % (OUT / 4));
    const bool active = t < QUADS;
    const bool done = dones[n];
    uint32_t* slots = reinterpret_cast<uint32_t*>(stack + (size_t)n * K * OUT * OUT);
    const int word = ((oy0 + r) * OUT + ox0) / 4;

    // 1. Issue the old-stack loads first: they do not depend on the frames, so their DRAM latency
    //    overlaps with the frame loads below instead of adding a second round trip at the end.
    //    A resetting environment does not need its old frames at all.
    uint32_t s1 = 0, s2 = 0, s3 = 0;
    if (active && !done) {
        s1 = slots[1 * OUT * OUT / 4 + word];
        s2 = slots[2 * OUT * OUT / 4 + word];
        s3 = slots[3 * OUT * OUT / 4 + word];
    }

    // 2. Stage the needed rows. Staged row s is the top (even s) or bottom (odd s) tap of output
    //    row oy0 + s / 2. Rows start at multiples of 480 bytes, so 16-byte loads are aligned, and
    //    __vmaxu4 takes the max of 4 packed bytes at once: the per-channel max needs no unpacking.
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int item = t + it * THREADS;
        if (item < ITEMS) {
            const int s = item / CHUNKS, chunk = item % CHUNKS;
            int y0, y1;
            float ly;
            taps(oy0 + s / 2, H, y0, y1, ly);
            const uint4* src =
                reinterpret_cast<const uint4*>(frame0 + (s & 1 ? y1 : y0) * ROW_BYTES) + chunk;
            const uint4 a = __ldg(src), b = __ldg(src + FRAME_BYTES / 16);
            reinterpret_cast<uint4*>(rgb[s])[chunk] = make_uint4(
                __vmaxu4(a.x, b.x), __vmaxu4(a.y, b.y), __vmaxu4(a.z, b.z), __vmaxu4(a.w, b.w));
        }
    }
    __syncthreads();
    if (!active) return;

    // 3. Four output pixels from shared memory: luminance at the 4 taps, bilinear blend, round to
    //    nearest, saturate, pack.
    int y0, y1;
    float ly;
    taps(oy0 + r, H, y0, y1, ly);
    const uint8_t* top = rgb[2 * r];
    const uint8_t* bottom = rgb[2 * r + 1];
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int x0, x1;
        float lx;
        taps(ox0 + j, W, x0, x1, lx);
        const float v =
            (1.0f - ly) * ((1.0f - lx) * luminance(top + C * x0) + lx * luminance(top + C * x1)) +
            ly * ((1.0f - lx) * luminance(bottom + C * x0) + lx * luminance(bottom + C * x1));
        packed |= (uint32_t)fminf(fmaxf(rintf(v), 0.0f), 255.0f) << (8 * j);
    }

    // 4. Stack update. This thread owns these 4 pixels in all K slots, so the in-place shift has
    //    no race: its old values are already in registers.
    if (done) {
        for (int k = 0; k < K; ++k) slots[k * OUT * OUT / 4 + word] = packed;
    } else {
        slots[0 * OUT * OUT / 4 + word] = s1;
        slots[1 * OUT * OUT / 4 + word] = s2;
        slots[2 * OUT * OUT / 4 + word] = s3;
        slots[3 * OUT * OUT / 4 + word] = packed;
    }
}

// frames, dones, stack are device pointers
extern "C" void solve(const unsigned char* frames, const unsigned char* dones, unsigned char* stack,
                      int N) {
    atari_kernel<<<dim3(OUT / ROWS, N), THREADS>>>(frames, dones, stack);
}
