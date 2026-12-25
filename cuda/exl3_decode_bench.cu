/* exl3_decode_bench.cu — Real EXL3 (mul1) decode-row GEMV baseline on DGX Spark (GB10 sm_121)
 *
 * Measures the EXL3 baseline kernel (M=1 decode GEMV, fp32 accum, Hadamard-128 input/output
 * rotations) on a real EXL3 quantized layer bundle produced by `scripts/exl3_dequant.py --exl3-bin`.
 *
 * Device math (`decode_lane`, `lane_states`, `mma16816`, `fwht128`, `rot_in_body`, `linear_body`
 * loop order, `plan()`) is adapted from TensorFold's EXL3 CUDA kernels (`zig/kernels/cuda/exl3_decode.cuh`,
 * `exl3_linear.cu`), Apache-2.0 (Copyright 2026 TensorFold contributors) with ExLlamaV3 MIT
 * decode logic (Copyright (c) 2025 Turboderp). Self-contained (no Zig runtime, no cuBLAS/CUB).
 *
 * Safety: queries cudaMemGetInfo() before allocating; skips with SKIP_VRAM_GUARD if required
 * bytes > max_vram_mib or free_bytes < required + headroom_mib.
 *
 * Bundle format (`EXL3LYR1`), little-endian:
 *   0..7   magic "EXL3LYR1"
 *   8..11  uint32 K
 *   12..15 uint32 N
 *   16..19 uint32 halves (2 * bits)
 *   20..23 uint32 codebook (0=3inst, 1=mcg, 2=mul1)
 *   24..27 uint32 mul1_multiplier
 *   28..31 uint32 reserved
 *   32..   fp16 suh[K] | fp16 svh[N] | int16 trellis[K/16, N/16, 8*halves]
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#include "exl3_decode.cuh"

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

namespace tf_exl3 {

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

enum DType : int { F16 = 0, BF16 = 1, F32 = 2 };

struct LinearArgs {
    const void* xh;          // fp16 [m, k], hadamard-rotated inputs
    const uint32_t* t;       // trellis words
    long long stride_k;      // words between k tiles
    long long stride_nb;     // words between 128-column blocks
    const half* svh;         // fp16 [n], output hadamard scales
    const half* bias;        // fp16 [n] or null
    void* y;                 // output
    float* z;                // fp32 split partials [sk, m, n] or null
    int* counters;           // per (pass, block) arrival counts
    int y_dtype;
    int n, sk, m, k;
};

struct RotInArgs {
    const void* x;           // f16 / bf16 / f32 [m, k]
    const half* suh;         // fp16 [k], input hadamard scales
    half* xh;                // fp16 [m, k] out
    int x_dtype;
    int m, k;
};

__device__ __forceinline__ void load4(const void* p, int dtype, size_t i, float (&v)[4]) {
    if (dtype == F32) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4(void* p, int dtype, size_t i, const float (&v)[4]) {
    if (dtype == F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + i) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (dtype == BF16) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + i) = u;
    } else {
        half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<half*>(p) + i) = u;
    }
}

__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
        const half bv = __ldg((bias ? bias : svh) + col + j);
        if (bias) v[j] += __half2float(bv);
    }
}

template <int K2>
__device__ __forceinline__ void load_step(const uint32_t* step, int lane, uint32_t (&raw)[8 * lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    int word, offset;
    lane_start<K2>(lane, word, offset);
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int q = 0; q < LW; ++q) raw[j * LW + q] = __ldg(step + j * TW + (word + q) % TW);
}

template <int K2>
__device__ __forceinline__ void step_lane_words(const uint32_t (&raw)[8 * lane_words<K2>()], int j,
                                                uint32_t (&w)[lane_words<K2>()]) {
#pragma unroll
    for (int q = 0; q < lane_words<K2>(); ++q) w[q] = raw[j * lane_words<K2>() + q];
}

__device__ __forceinline__ void pdl_wait() { qmm_frag::grid_wait(); }
__device__ __forceinline__ void pdl_trigger() { qmm_frag::grid_launch(); }

__device__ __forceinline__ void rot_in_body(const void* x, int x_dtype, const half* suh, half* xh, int kdim) {
    pdl_trigger();
    pdl_wait();
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 128 >= kdim) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(x, x_dtype, (size_t)row * kdim + k, v);
    load4(suh, F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, F16, (size_t)row * kdim + k, v);
}

extern "C" __global__ void __launch_bounds__(128) tf_exl3_rot_in(RotInArgs a) {
    rot_in_body(a.x, a.x_dtype, a.suh, a.xh, a.k);
}

template <int K2, int CB, int WK>
__device__ __forceinline__ void linear_body(const LinearArgs& a, int bid) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    constexpr bool PF = K2 <= 12;
    constexpr int SR = 8 * LW;
    extern __shared__ __align__(16) float red[];
    __shared__ int last;
    const int M = a.m, K = a.k, N = a.n, SK = a.sk, NB = N >> 7;
    const int RH = imin(M, 8);
    const int nb = bid % NB, split = bid / NB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / SK / WK;
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const uint32_t* tiles = a.t + nb * a.stride_nb;
    const int col0 = nb * 128;

    pdl_wait();

    for (int m0 = 0, pass = 0; m0 < M; m0 += 16, ++pass) {
        const int R = imin(16, M - m0);
        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

        const int r0 = m0 + (g < R ? g : R - 1), r1 = m0 + (g + 8 < R ? g + 8 : R - 1);
        const half* x0 = static_cast<const half*>(a.xh) + (size_t)r0 * K;
        const half* x1 = static_cast<const half*>(a.xh) + (size_t)r1 * K;
        const uint32_t* tile = tiles + (size_t)kt0 * a.stride_k;
        uint32_t cur[PF ? SR : 1], nxt[PF ? SR : 1];
        if constexpr (PF) load_step<K2>(tile, lane, cur);

        auto load_x = [&](int kt, uint32_t (&u)[4]) {
            u[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
            u[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
            u[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
            u[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));
        };
#pragma unroll 1
        for (int i = 0; i < per_warp; ++i) {
            uint32_t u[4];
            load_x(kt0 + i, u);
            if constexpr (PF) {
                if (i + 1 < per_warp) load_step<K2>(tile + (size_t)(i + 1) * a.stride_k, lane, nxt);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t w[LW];
                if constexpr (PF) step_lane_words<K2>(cur, j, w);
                else ldg_lane_words<K2>(tile + (size_t)i * a.stride_k + j * TW, lane, w);
                uint32_t b0[2], b1[2];
                decode_lane<K2, CB>(w, lane, b0, b1);
                mma16816(acc[j][0], u, b0);
                mma16816(acc[j][1], u, b1);
            }
            if constexpr (PF) {
#pragma unroll
                for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
            }
        }

        if (m0 == 0) pdl_trigger();
        for (int rlo = 0; rlo < R; rlo += 8) {
            const int rn = imin(R - rlo, 8);
            __syncthreads();
            if (g < RH) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = i * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(red + (warp * RH + g) * 128 + col) =
                            rlo ? make_float2(acc[i][h][2], acc[i][h][3])
                                : make_float2(acc[i][h][0], acc[i][h][1]);
                    }
            }
            __syncthreads();

            if (SK == 1) {
                for (int r = warp; r < rn; r += WK) {
                    float v[4];
                    const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                    v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                        v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                    }
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4(a.y, a.y_dtype, (size_t)(m0 + rlo + r) * N + col0 + 4 * lane, v);
                }
            } else {
                for (int idx = threadIdx.x; idx < rn * 32; idx += WK * 32) {
                    const int r = idx >> 5, c = 4 * (idx & 31);
                    float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + c);
                        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                    }
                    *reinterpret_cast<float4*>(a.z + ((size_t)split * M + m0 + rlo + r) * N + col0 + c) = s;
                }
            }
        }
        if (SK > 1) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(a.counters + pass * NB + nb, 1) == SK - 1;
            __syncthreads();
            if (last) {
                __threadfence();
                for (int r = warp; r < R; r += WK) {
                    const size_t at = ((size_t)m0 + r) * N + col0 + 4 * lane;
                    float4 s = __ldcg(reinterpret_cast<const float4*>(a.z + at));
                    for (int q = 1; q < SK; ++q) {
                        const float4 u = __ldcg(reinterpret_cast<const float4*>(a.z + (size_t)q * M * N + at));
                        s.x += u.x; s.y += u.y; s.z += u.z; s.w += u.w;
                    }
                    float v[4] = {s.x, s.y, s.z, s.w};
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4(a.y, a.y_dtype, (size_t)(m0 + r) * N + col0 + 4 * lane, v);
                }
                if (threadIdx.x == 0) a.counters[pass * NB + nb] = 0;
            }
        }
        __syncthreads();
    }
}

}  // namespace tf_exl3

#define DEFINE_EXL3_KERNEL(K2, CB, WK)                                                   \
    extern "C" __global__ void __launch_bounds__((WK) * 32)                              \
        tf_exl3_linear_##K2##_##CB##_##WK(tf_exl3::LinearArgs a) {                       \
        tf_exl3::linear_body<K2, CB, WK>(a, blockIdx.x);                                 \
    }

DEFINE_EXL3_KERNEL(6, 2, 4)
DEFINE_EXL3_KERNEL(6, 2, 8)
DEFINE_EXL3_KERNEL(8, 2, 4)
DEFINE_EXL3_KERNEL(8, 2, 8)
DEFINE_EXL3_KERNEL(10, 2, 4)
DEFINE_EXL3_KERNEL(10, 2, 8)
DEFINE_EXL3_KERNEL(12, 2, 4)
DEFINE_EXL3_KERNEL(12, 2, 8)
#undef DEFINE_EXL3_KERNEL

struct Exl3Plan { int sk, wk; };

static Exl3Plan exl3_plan(int k, int n, int blocks = 192, int min_tiles = 8) {
    int kt = k / 16;
    int nb = n / 128;
    int sk = 1;
    int wk = (nb >= 64) ? 8 : 4;
    if (nb < 64) {
        while (nb * sk < blocks && sk < 64) sk *= 2;
    }
    while ((wk > 4 || sk > 1) && (kt % (sk * wk) != 0 || kt / (sk * wk) < min_tiles)) {
        if (wk > 4) wk = 4;
        else if (sk > 1) sk /= 2;
        else break;
    }
    return {sk, wk};
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_u64(void) {
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float rng_u(void) { return (float)((rng_u64() >> 40) * (1.0 / 16777216.0)); }
static float rng_n(void) {
    float u = rng_u();
    if (u < 1e-6f) u = 1e-6f;
    return (float)(sqrt(-2.0 * log((double)u)) * cos(6.283185307179586 * (double)rng_u()));
}

template <typename Fn>
static float bench_loop_ms(cudaEvent_t ev0, cudaEvent_t ev1, int reps, int per_rep_median, Fn &&fn) {
    if (!per_rep_median) {
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int k = 0; k < reps; ++k) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ms / (float)reps;
    }
    std::vector<float> ts((size_t)reps);
    for (int k = 0; k < reps; ++k) {
        CUDA_CHECK(cudaEventRecord(ev0));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ts[(size_t)k], ev0, ev1));
    }
    std::sort(ts.begin(), ts.end());
    return ts[(size_t)(reps / 2)];
}

int main(int argc, char **argv) {
    int json_mode = 0;
    int reps = 10;
    int per_rep_median = 0;
    int max_vram_mib = 256;
    int headroom_mib = 128;
    const char *exl3_file = nullptr;
    const char *ref_bf16_file = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--json")) json_mode = 1;
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--per-rep-median")) per_rep_median = 1;
        else if (!strcmp(argv[i], "--max-vram-mib") && i + 1 < argc) max_vram_mib = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--headroom-mib") && i + 1 < argc) headroom_mib = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--exl3-file") && i + 1 < argc) exl3_file = argv[++i];
        else if (!strcmp(argv[i], "--ref-bf16-file") && i + 1 < argc) ref_bf16_file = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: %s --exl3-file bundle.exl3 [--ref-bf16-file ref.bin] [--json] [--reps N] [--per-rep-median] [--max-vram-mib N] [--headroom-mib N]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "ERROR: unknown arg %s\n", argv[i]);
            return 2;
        }
    }
    if (!exl3_file) {
        fprintf(stderr, "ERROR: --exl3-file is required\n");
        return 2;
    }
    if (reps < 1) reps = 1;

    FILE *f = fopen(exl3_file, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", exl3_file); return 1; }
    uint8_t magic[8];
    uint32_t hdr[6];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "EXL3LYR1", 8) != 0 ||
        fread(hdr, sizeof(uint32_t), 6, f) != 6) {
        fprintf(stderr, "ERROR: bad EXL3 bundle header\n");
        fclose(f);
        return 1;
    }
    int K = (int)hdr[0], N = (int)hdr[1], halves = (int)hdr[2];
    int cb_id = (int)hdr[3];
    uint32_t mul1_mul = hdr[4];
    if (K <= 0 || N <= 0 || (K % 128) != 0 || (N % 128) != 0 || halves < 2 || halves > 16 ||
        (halves % 2) != 0 || cb_id != 2) {
        fprintf(stderr, "ERROR: unsupported bundle shape K=%d N=%d halves=%d cb=%d\n", K, N, halves, cb_id);
        fclose(f);
        return 1;
    }
    size_t words = (size_t)halves * 4;
    size_t n_tiles = (size_t)(K / 16) * (size_t)(N / 16);
    size_t trellis_words = n_tiles * words;
    size_t trellis_bytes = trellis_words * 4u;
    uint16_t *suh_h = (uint16_t *)malloc((size_t)K * 2u);
    uint16_t *svh_h = (uint16_t *)malloc((size_t)N * 2u);
    uint32_t *trellis_h = (uint32_t *)malloc(trellis_bytes);
    if (!suh_h || !svh_h || !trellis_h) { fprintf(stderr, "ERROR: OOM host\n"); return 1; }
    if (fread(suh_h, 2, (size_t)K, f) != (size_t)K ||
        fread(svh_h, 2, (size_t)N, f) != (size_t)N ||
        fread(trellis_h, 1, trellis_bytes, f) != trellis_bytes) {
        fprintf(stderr, "ERROR: truncated EXL3 bundle\n");
        fclose(f);
        return 1;
    }
    fclose(f);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

    Exl3Plan plan = exl3_plan(K, N);
    size_t est_req = trellis_bytes + (size_t)(K + N) * 2u + (size_t)K * 4u + (size_t)K * 2u +
                     (size_t)N * 4u + (size_t)plan.sk * (size_t)N * 4u + 8u * (size_t)(N / 128) * 4u + 4096u;
    size_t max_vram_b = (size_t)max_vram_mib * 1024ULL * 1024ULL;
    size_t headroom_b = (size_t)headroom_mib * 1024ULL * 1024ULL;
    if (est_req > max_vram_b || free_b < est_req + headroom_b) {
        if (json_mode) {
            printf("{\"backend\":\"cuda_exl3\",\"gpu\":\"%s\",\"sm\":\"sm_%d%d\",\"rows\":%d,\"cols\":%d,"
                   "\"status\":\"SKIP_VRAM_GUARD\",\"est_mib\":%.2f,\"free_mib\":%.2f}\n",
                   prop.name, prop.major, prop.minor, K, N,
                   (double)est_req / 1048576.0, (double)free_b / 1048576.0);
        } else {
            printf("[EXL3 %dx%d] SKIP_VRAM_GUARD (est=%.2f MiB, free=%.2f MiB, limit=%d MiB)\n",
                   K, N, (double)est_req / 1048576.0, (double)free_b / 1048576.0, max_vram_mib);
        }
        free(suh_h); free(svh_h); free(trellis_h);
        return 0;
    }

    float *x_h = (float *)malloc((size_t)K * sizeof(float));
    float *y_h = (float *)malloc((size_t)N * sizeof(float));
    for (int k = 0; k < K; ++k) x_h[k] = rng_n();

    uint16_t *suh_d = nullptr, *svh_d = nullptr;
    uint32_t *trellis_d = nullptr;
    float *x_d = nullptr, *y_d = nullptr, *z_d = nullptr;
    half *xh_d = nullptr;
    int *counters_d = nullptr;
    CUDA_CHECK(cudaMalloc(&suh_d, (size_t)K * 2u));
    CUDA_CHECK(cudaMalloc(&svh_d, (size_t)N * 2u));
    CUDA_CHECK(cudaMalloc(&trellis_d, trellis_bytes));
    CUDA_CHECK(cudaMalloc(&x_d, (size_t)K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&xh_d, (size_t)K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&y_d, (size_t)N * sizeof(float)));
    size_t z_bytes = (size_t)plan.sk * (size_t)N * sizeof(float);
    CUDA_CHECK(cudaMalloc(&z_d, z_bytes));
    size_t counter_bytes = 8u * (size_t)(N / 128) * sizeof(int);
    CUDA_CHECK(cudaMalloc(&counters_d, counter_bytes));
    CUDA_CHECK(cudaMemset(counters_d, 0, counter_bytes));

    CUDA_CHECK(cudaMemcpy(suh_d, suh_h, (size_t)K * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(svh_d, svh_h, (size_t)N * 2u, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(trellis_d, trellis_h, trellis_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(x_d, x_h, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

    tf_exl3::RotInArgs rargs;
    rargs.x = x_d;
    rargs.suh = reinterpret_cast<const half *>(suh_d);
    rargs.xh = xh_d;
    rargs.x_dtype = tf_exl3::F32;
    rargs.m = 1;
    rargs.k = K;

    long long stride_k = (long long)(N / 16) * (long long)words;
    long long stride_nb = 8LL * (long long)words;

    tf_exl3::LinearArgs largs;
    largs.xh = xh_d;
    largs.t = trellis_d;
    largs.stride_k = stride_k;
    largs.stride_nb = stride_nb;
    largs.svh = reinterpret_cast<const half *>(svh_d);
    largs.bias = nullptr;
    largs.y = y_d;
    largs.z = (plan.sk > 1) ? z_d : nullptr;
    largs.counters = counters_d;
    largs.y_dtype = tf_exl3::F32;
    largs.n = N;
    largs.sk = plan.sk;
    largs.m = 1;
    largs.k = K;

    dim3 rot_grid((unsigned)((K / 128 + 3) / 4), 1u, 1u);
    int nb = N / 128;
    int grid_x = nb * plan.sk;
    int threads = plan.wk * 32;
    size_t smem = (size_t)plan.wk * 1u * 128u * sizeof(float);

    auto launch_linear = [&]() {
        if (halves == 6) {
            if (plan.wk == 8) tf_exl3_linear_6_2_8<<<grid_x, threads, smem>>>(largs);
            else tf_exl3_linear_6_2_4<<<grid_x, threads, smem>>>(largs);
        } else if (halves == 8) {
            if (plan.wk == 8) tf_exl3_linear_8_2_8<<<grid_x, threads, smem>>>(largs);
            else tf_exl3_linear_8_2_4<<<grid_x, threads, smem>>>(largs);
        } else if (halves == 10) {
            if (plan.wk == 8) tf_exl3_linear_10_2_8<<<grid_x, threads, smem>>>(largs);
            else tf_exl3_linear_10_2_4<<<grid_x, threads, smem>>>(largs);
        } else if (halves == 12) {
            if (plan.wk == 8) tf_exl3_linear_12_2_8<<<grid_x, threads, smem>>>(largs);
            else tf_exl3_linear_12_2_4<<<grid_x, threads, smem>>>(largs);
        }
    };

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    /* Warmup + accuracy check */
    tf_exl3_rot_in<<<rot_grid, 128>>>(rargs);
    launch_linear();
    CUDA_CHECK(cudaMemcpy(y_h, y_d, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Timed in 3 interleaved rounds to cancel co-resident load drift */
    float lin_rounds[3], e2e_rounds[3];
    for (int r = 0; r < 3; ++r) {
        if ((r & 1) == 0) {
            lin_rounds[r] = bench_loop_ms(ev0, ev1, reps, per_rep_median, [&]() { launch_linear(); });
            e2e_rounds[r] = bench_loop_ms(ev0, ev1, reps, per_rep_median, [&]() {
                tf_exl3_rot_in<<<rot_grid, 128>>>(rargs);
                launch_linear();
            });
        } else {
            e2e_rounds[r] = bench_loop_ms(ev0, ev1, reps, per_rep_median, [&]() {
                tf_exl3_rot_in<<<rot_grid, 128>>>(rargs);
                launch_linear();
            });
            lin_rounds[r] = bench_loop_ms(ev0, ev1, reps, per_rep_median, [&]() { launch_linear(); });
        }
    }
    std::sort(lin_rounds, lin_rounds + 3);
    std::sort(e2e_rounds, e2e_rounds + 3);
    float ms_linear = lin_rounds[1];
    float ms_e2e = e2e_rounds[1];

    double cos_ref = 0.0, rel_ref = 0.0, max_ref = 0.0;
    int has_ref = 0;
    if (ref_bf16_file) {
        FILE *rf = fopen(ref_bf16_file, "rb");
        if (!rf) { fprintf(stderr, "ERROR: cannot open ref %s\n", ref_bf16_file); return 1; }
        uint16_t *ref_h = (uint16_t *)malloc((size_t)N * (size_t)K * 2u);
        if (!ref_h) { fprintf(stderr, "ERROR: OOM ref\n"); return 1; }
        size_t got = fread(ref_h, 2, (size_t)N * (size_t)K, rf);
        fclose(rf);
        if (got != (size_t)N * (size_t)K) { fprintf(stderr, "ERROR: short ref file\n"); return 1; }
        double dot = 0.0, nr = 0.0, ng = 0.0, se = 0.0, mx = 0.0;
        for (int n = 0; n < N; ++n) {
            const uint16_t *row = ref_h + (size_t)n * (size_t)K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double)bf16_to_f32(row[k]) * (double)x_h[k];
            double g = (double)y_h[n];
            double d = fabs(acc - g);
            dot += acc * g; nr += acc * acc; ng += g * g; se += d * d;
            if (d > mx) mx = d;
        }
        cos_ref = (nr > 0.0 && ng > 0.0) ? (dot / sqrt(nr * ng)) : 0.0;
        rel_ref = (nr > 0.0) ? sqrt(se / nr) : 0.0;
        max_ref = mx;
        has_ref = 1;
        free(ref_h);
    }

    double n_weights = (double)K * (double)N;
    double bf16_bytes = n_weights * 2.0;
    double exl3_bytes = (double)trellis_bytes + (double)(K + N) * 2.0;
    double exl3_bpp = exl3_bytes * 8.0 / n_weights;
    double gbs_linear = (bf16_bytes / 1e9) / (ms_linear / 1e3);
    double gbs_e2e = (bf16_bytes / 1e9) / (ms_e2e / 1e3);

    if (json_mode) {
        printf("{\"backend\":\"cuda_exl3\",\"gpu\":\"%s\",\"sm\":\"sm_%d%d\",\"rows\":%d,\"cols\":%d,"
               "\"status\":\"OK\",\"halves\":%d,\"bits\":%.1f,\"codebook\":\"mul1\",\"mul1_mul\":%u,"
               "\"plan\":{\"sk\":%d,\"wk\":%d},\"trellis_bytes\":%zu,\"bpp\":%.4f,"
               "\"ms_linear\":%.4f,\"ms_e2e\":%.4f,\"eff_gbs_linear\":%.3f,\"eff_gbs_e2e\":%.3f",
               prop.name, prop.major, prop.minor, K, N, halves, (double)halves / 2.0, mul1_mul,
               plan.sk, plan.wk, trellis_bytes, exl3_bpp, ms_linear, ms_e2e, gbs_linear, gbs_e2e);
        if (has_ref) {
            printf(",\"ref_cos\":%.8f,\"ref_rel_l2\":%.4e,\"ref_max_err\":%.4e", cos_ref, rel_ref, max_ref);
        }
        printf("}\n");
    } else {
        printf("[EXL3 %dx%d %d-bit mul1 sk=%d wk=%d] linear %.4f ms (%.1f GB/s) | e2e %.4f ms (%.1f GB/s)",
               K, N, halves / 2, plan.sk, plan.wk, ms_linear, gbs_linear, ms_e2e, gbs_e2e);
        if (has_ref) printf(" | ref cos=%.6f rel_l2=%.2e max_err=%.2e", cos_ref, rel_ref, max_ref);
        printf("\n");
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    cudaFree(suh_d); cudaFree(svh_d); cudaFree(trellis_d);
    cudaFree(x_d); cudaFree(xh_d); cudaFree(y_d); cudaFree(z_d); cudaFree(counters_d);
    free(suh_h); free(svh_h); free(trellis_h); free(x_h); free(y_h);
    return 0;
}
