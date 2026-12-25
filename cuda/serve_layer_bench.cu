/* serve_layer_bench.cu — VRAM-guarded (<256 MiB) single-layer serving shootout
 *
 * Designed for safe dry-run execution alongside a resident TP=2 server (e.g. :8888 on GB10
 * at ~96% VRAM) with zero external dependencies (no cuBLAS/CUB/Thrust).
 *
 * Benchmarks:
 *   A. GEMV Shootout (BF16 16.0 bpp vs XBT1 bit-exact vs TCQ8 2.375 bpp pure & e2e FWHT-128)
 *      Shapes: 1024x1024, 4096x4096, 4096x11008, 8192x8192 (or --bf16-file + --shape)
 *   B. XPv4 Attention Shootout (D=128, C=16, FP16 K/V, peaked & uniform negative control)
 *      Seqs: 4096, 32768, 131072, 262144 (each allocated & freed sequentially)
 *
 * Safety:
 *   Queries cudaMemGetInfo() before EVERY shape/test; skips cleanly with SKIP_VRAM_GUARD
 *   if free_bytes < required_bytes + headroom_mib * 1 MiB, or required_bytes > max_vram_mib * 1 MiB.
 *
 * Build (GB10): nvcc -O3 -std=c++17 -arch=native -Xcompiler -Wall,-Wextra cuda/serve_layer_bench.cu -o serve_layer_bench
 * Build (CI):   nvcc -O3 -std=c++17 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 --ptxas-options=-v -Xcompiler -Wall,-Wextra cuda/serve_layer_bench.cu -o serve_layer_bench
 */
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#define CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                               \
    if (_err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                __FILE__, __LINE__, cudaGetErrorString(_err));               \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define XSB_MAX_SHAPES 8
#define XSB_MAX_SEQS   8
#define XSB_ATTN_D     128
#define XSB_CHUNK_C    16

static uint64_t g_rng = 0xD1B54A32D192ED03ULL;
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

__host__ __device__ static inline float u32_to_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
__host__ __device__ static inline uint32_t f32_to_u32(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
__host__ __device__ static inline float bf16_to_f32(uint16_t b) { return u32_to_f32(((uint32_t)b) << 16); }
static inline uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = f32_to_u32(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)(u >> 16);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
static inline void wr32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
__device__ static inline uint32_t d_rd32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
__device__ static uint32_t d_exc_lb(const uint8_t *exc, uint32_t n_exc, uint32_t target) {
    uint32_t lo = 0u, hi = n_exc;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (d_rd32_le(exc + (size_t)mid * 5u) < target) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

static void vec_metrics(const float *ref, const float *got, int n,
                        double *out_cos, double *out_rel_l2, double *out_max_err) {
    double dot = 0.0, nr = 0.0, ng = 0.0, se = 0.0, mx = 0.0;
    for (int i = 0; i < n; ++i) {
        double r = (double)ref[i], g = (double)got[i], d = fabs(r - g);
        dot += r * g; nr += r * r; ng += g * g; se += d * d;
        if (d > mx) mx = d;
    }
    *out_cos = (nr > 0.0 && ng > 0.0) ? (dot / sqrt(nr * ng)) : 0.0;
    *out_rel_l2 = (nr > 0.0) ? sqrt(se / nr) : 0.0;
    *out_max_err = mx;
}

/* ---------- Host TCQ8 & XBT1 packers ---------- */

static const float NF3_CENT[8] = {
    -1.7479f, -1.0500f, -0.5006f, -0.1748f, 0.1748f, 0.5006f, 1.0500f, 1.7479f
};
static float g_tcq8_vals_h[8][256][4];
static uint8_t g_tcq8_next_h[8][256];
static float4 *g_tcq8_vals_d = nullptr;
static uint8_t *g_tcq8_next_d = nullptr;
static int g_tcq8_ready = 0;

static void tcq8_init(void) {
    if (g_tcq8_ready) return;
    float4 vals_tmp[2048];
    uint8_t next_tmp[2048];
    for (int s0 = 0; s0 < 8; ++s0) {
        for (int b = 0; b < 256; ++b) {
            int s = s0;
            for (int k = 0; k < 4; ++k) {
                int u = (b >> (2 * k)) & 3;
                int sub = (s >> 2) & 1;
                g_tcq8_vals_h[s0][b][k] = NF3_CENT[(u << 1) | sub];
                s = ((s << 1) | (u & 1)) & 7;
            }
            g_tcq8_next_h[s0][b] = (uint8_t)s;
            int idx = (s0 << 8) | b;
            vals_tmp[idx] = make_float4(
                g_tcq8_vals_h[s0][b][0], g_tcq8_vals_h[s0][b][1],
                g_tcq8_vals_h[s0][b][2], g_tcq8_vals_h[s0][b][3]
            );
            next_tmp[idx] = (uint8_t)s;
        }
    }
    CUDA_CHECK(cudaMalloc(&g_tcq8_vals_d, 2048u * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&g_tcq8_next_d, 2048u * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemcpy(g_tcq8_vals_d, vals_tmp, 2048u * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_tcq8_next_d, next_tmp, 2048u * sizeof(uint8_t), cudaMemcpyHostToDevice));
    g_tcq8_ready = 1;
}

static void fwht128_host(float *b) {
    const float inv = 0.08838834764831845f;
    for (int h = 1; h < 128; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = i; j < i + h; ++j) {
                float u = b[j], v = b[j + h];
                b[j] = u + v; b[j + h] = u - v;
            }
        }
    }
    for (int i = 0; i < 128; ++i) b[i] *= inv;
}

static void tcq8_viterbi64(const float *w, float scale, uint8_t *out_b, uint8_t *out_s0) {
    float inv_s = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    float dp_p[8] = {0}, dp_c[8];
    uint8_t bps[64][8], bpy[64][8];
    for (int t = 0; t < 64; ++t) {
        float tgt = w[t] * inv_s;
        for (int ns = 0; ns < 8; ++ns) dp_c[ns] = 1e30f;
        for (int s = 0; s < 8; ++s) {
            int sub = (s >> 2) & 1;
            int ns0 = (s << 1) & 7, ns1 = ns0 | 1;
            float d0 = tgt - NF3_CENT[sub], d2 = tgt - NF3_CENT[4 | sub];
            float b0 = (d2 * d2 < d0 * d0) ? d2 * d2 : d0 * d0;
            uint8_t u0 = (d2 * d2 < d0 * d0) ? 2u : 0u;
            if (dp_p[s] + b0 < dp_c[ns0]) { dp_c[ns0] = dp_p[s] + b0; bps[t][ns0] = (uint8_t)s; bpy[t][ns0] = u0; }
            float d1 = tgt - NF3_CENT[2 | sub], d3 = tgt - NF3_CENT[6 | sub];
            float b1 = (d3 * d3 < d1 * d1) ? d3 * d3 : d1 * d1;
            uint8_t u1 = (d3 * d3 < d1 * d1) ? 3u : 1u;
            if (dp_p[s] + b1 < dp_c[ns1]) { dp_c[ns1] = dp_p[s] + b1; bps[t][ns1] = (uint8_t)s; bpy[t][ns1] = u1; }
        }
        memcpy(dp_p, dp_c, sizeof(dp_p));
    }
    int best = 0;
    for (int s = 1; s < 8; ++s) if (dp_p[s] < dp_p[best]) best = s;
    uint8_t syms[64];
    int cur = best;
    for (int t = 63; t >= 0; --t) { syms[t] = bpy[t][cur]; cur = bps[t][cur]; }
    *out_s0 = (uint8_t)cur;
    for (int i = 0; i < 16; ++i) {
        out_b[i] = (uint8_t)(syms[4*i] | (syms[4*i+1] << 2) | (syms[4*i+2] << 4) | (syms[4*i+3] << 6));
    }
}

static size_t pack_xbt1(const uint16_t *w, int rows, int cols,
                        uint8_t *sm, uint8_t *nib, uint8_t **exc_out, uint8_t *lut, uint32_t *n_exc_out) {
    size_t n = (size_t)rows * (size_t)cols;
    uint64_t hist[256] = {0};
    for (size_t i = 0; i < n; ++i) hist[(w[i] >> 7) & 0xFFu]++;
    uint8_t used[256] = {0};
    int e2slot[256];
    for (int e = 0; e < 256; ++e) e2slot[e] = 15;
    memset(lut, 0, 16);
    for (int s = 0; s < 15; ++s) {
        int best = -1; uint64_t bh = 0;
        for (int e = 0; e < 256; ++e) if (!used[e] && hist[e] > bh) { bh = hist[e]; best = e; }
        if (best < 0) break;
        used[best] = 1; lut[s] = (uint8_t)best; e2slot[best] = s;
    }
    uint32_t n_exc = 0;
    for (size_t i = 0; i < n; ++i) if (e2slot[(w[i] >> 7) & 0xFFu] == 15) n_exc++;
    uint8_t *exc = (n_exc > 0u) ? (uint8_t *)malloc((size_t)n_exc * 5u) : nullptr;
    memset(nib, 0, (n + 1u) >> 1);
    uint32_t ei = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t b = w[i];
        uint8_t sign = (uint8_t)((b >> 15) & 1u);
        uint8_t exp  = (uint8_t)((b >> 7) & 0xFFu);
        uint8_t mant = (uint8_t)(b & 0x7Fu);
        sm[i] = (uint8_t)((sign << 7) | mant);
        uint8_t slot = (uint8_t)e2slot[exp];
        if ((i & 1u) == 0u) nib[i >> 1] |= slot;
        else                nib[i >> 1] |= (uint8_t)(slot << 4);
        if (slot == 15u) {
            wr32_le(exc + (size_t)ei * 5u, (uint32_t)i);
            exc[(size_t)ei * 5u + 4u] = exp;
            ei++;
        }
    }
    *exc_out = exc;
    *n_exc_out = n_exc;
    return n + ((n + 1u) >> 1) + (size_t)n_exc * 5u + 16u;
}

static size_t pack_tcq8(const uint16_t *in_bf16, int rows, int cols,
                        uint8_t *sym_out, uint8_t *st_out, uint16_t *sc_out) {
    int bpr = cols >> 6;
    for (int r = 0; r < rows; ++r) {
        float buf[128];
        for (int c = 0; c < cols; c += 128) {
            for (int k = 0; k < 128; ++k) buf[k] = bf16_to_f32(in_bf16[(size_t)r * cols + c + k]);
            fwht128_host(buf);
            for (int sb = 0; sb < 2; ++sb) {
                const float *blk = buf + sb * 64;
                size_t bi = (size_t)r * (size_t)bpr + (size_t)(c >> 6) + (size_t)sb;
                uint8_t *ob = sym_out + bi * 16u;
                double ss = 0.0;
                for (int t = 0; t < 64; ++t) ss += (double)blk[t] * (double)blk[t];
                float rms = (float)sqrt(ss / 64.0);
                if (rms < 1e-12f) { memset(ob, 0, 16); st_out[bi] = 0; sc_out[bi] = 0; continue; }
                uint8_t s0 = 0;
                tcq8_viterbi64(blk, rms, ob, &s0);
                int s = s0; double dwq = 0.0, dqq = 0.0;
                for (int i = 0; i < 16; ++i) {
                    const float *v = g_tcq8_vals_h[s][ob[i]];
                    for (int k = 0; k < 4; ++k) { dwq += blk[4*i+k] * v[k]; dqq += v[k] * v[k]; }
                    s = g_tcq8_next_h[s][ob[i]];
                }
                uint16_t sc16 = f32_to_bf16_rn((dqq > 1e-12 && dwq > 0.0) ? (float)(dwq / dqq) : rms);
                float scq = bf16_to_f32(sc16);
                if (scq < 1e-12f) scq = rms;
                tcq8_viterbi64(blk, scq, ob, &s0);
                st_out[bi] = s0;
                sc_out[bi] = sc16;
            }
        }
    }
    return (size_t)rows * (size_t)bpr * 19u;
}

/* ---------- CUDA GEMV kernels ---------- */

__global__ void k_bf16_gemv_ref(float *__restrict__ out,
                                const uint16_t *__restrict__ w,
                                const float *__restrict__ x,
                                int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint16_t *wr = w + (size_t)row * (size_t)cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc = fmaf(bf16_to_f32(wr[c]), x[c], acc);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc;
}

__global__ void k_xbt1_gemv(float *__restrict__ out,
                            const uint8_t *__restrict__ sm,
                            const uint8_t *__restrict__ nib,
                            const uint8_t *__restrict__ exc,
                            const uint8_t *__restrict__ lut_g,
                            uint32_t n_exc,
                            const float *__restrict__ x,
                            int rows, int cols) {
    __shared__ uint32_t s_lut32[16];
    if (threadIdx.x < 16) s_lut32[threadIdx.x] = ((uint32_t)lut_g[threadIdx.x]) << 23;
    __syncthreads();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    size_t base = (size_t)row * (size_t)cols;
    const uint8_t *sm_row = sm + base;
    const uint8_t *nib_row = nib + (base >> 1);
    float acc = 0.0f;
    bool vec4_ok = ((cols & 3) == 0) && ((base & 1u) == 0u) &&
                   ((((uintptr_t)sm_row) & 3u) == 0u) &&
                   ((((uintptr_t)nib_row) & 1u) == 0u) &&
                   ((((uintptr_t)x) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t *sm4_ptr = reinterpret_cast<const uint32_t *>(sm_row);
        const uint16_t *nib4_ptr = reinterpret_cast<const uint16_t *>(nib_row);
        const float4 *x4_ptr = reinterpret_cast<const float4 *>(x);
        int ng = cols >> 2;
        for (int g = lane; g < ng; g += 32) {
            uint32_t sm4 = sm4_ptr[g];
            uint32_t nib4 = (uint32_t)nib4_ptr[g];
            float4 xv = x4_ptr[g];
            float xs[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t s = (sm4 >> (8 * k)) & 0xFFu;
                uint32_t slot = (nib4 >> (4 * k)) & 0x0Fu;
                float w = (slot != 15u) ? u32_to_f32(((s & 0x80u) << 24) | s_lut32[slot] | ((s & 0x7Fu) << 16)) : 0.0f;
                acc = fmaf(w, xs[k], acc);
            }
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            size_t idx = base + (size_t)c;
            uint8_t s = sm[idx];
            uint8_t slot = ((idx & 1u) == 0u) ? (nib[idx >> 1] & 0x0Fu) : ((nib[idx >> 1] >> 4) & 0x0Fu);
            if (slot != 15u) {
                uint32_t bits = (((uint32_t)(s & 0x80u)) << 24) | s_lut32[slot] | (((uint32_t)(s & 0x7Fu)) << 16);
                acc = fmaf(u32_to_f32(bits), x[c], acc);
            }
        }
    }
    if (n_exc > 0u) {
        uint32_t e0 = 0u, e1 = 0u;
        if (lane == 0) {
            e0 = d_exc_lb(exc, n_exc, (uint32_t)base);
            e1 = d_exc_lb(exc, n_exc, (uint32_t)(base + (size_t)cols));
        }
        e0 = __shfl_sync(0xFFFFFFFFu, e0, 0);
        e1 = __shfl_sync(0xFFFFFFFFu, e1, 0);
        for (uint32_t k = e0 + (uint32_t)lane; k < e1; k += 32u) {
            uint32_t idx = d_rd32_le(exc + (size_t)k * 5u);
            uint8_t exp = exc[(size_t)k * 5u + 4u];
            uint8_t s = sm[idx];
            uint32_t bits = (((uint32_t)(s & 0x80u)) << 24) | (((uint32_t)exp) << 23) | (((uint32_t)(s & 0x7Fu)) << 16);
            acc = fmaf(u32_to_f32(bits), x[idx - (uint32_t)base], acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc;
}

/* 1 block (128 threads) transforms one 128-element chunk in shared memory. */
__global__ void k_fwht128_vec(float *__restrict__ out, const float *__restrict__ in, int n) {
    __shared__ float smem[128];
    int base = blockIdx.x * 128;
    int tid = threadIdx.x;
    if (base + tid >= n) return;
    smem[tid] = in[base + tid];
    __syncthreads();
    for (int h = 1; h < 128; h <<= 1) {
        int i0 = (tid & ~(h - 1)) * 2 + (tid & (h - 1));
        if (tid < 64) {
            float u = smem[i0];
            float v = smem[i0 + h];
            smem[i0] = u + v;
            smem[i0 + h] = u - v;
        }
        __syncthreads();
    }
    out[base + tid] = smem[tid] * 0.08838834764831845f;
}

__global__ void k_tcq8_gemv(float *__restrict__ out,
                            const uint8_t *__restrict__ sym,
                            const uint8_t *__restrict__ init_st,
                            const uint16_t *__restrict__ scales,
                            const float4 *__restrict__ tcq_vals,
                            const uint8_t *__restrict__ tcq_next,
                            const float *__restrict__ xh,
                            int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int bpr = cols >> 6;
    float acc = 0.0f;
    for (int b = lane; b < bpr; b += 32) {
        size_t bi = (size_t)row * (size_t)bpr + (size_t)b;
        float sc = bf16_to_f32(scales[bi]);
        if (sc == 0.0f) continue;
        int s = init_st[bi] & 7;
        uint4 pack = *reinterpret_cast<const uint4 *>(sym + bi * 16u);
        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        const float4 *xb4 = reinterpret_cast<const float4 *>(xh + (size_t)b * 64u);
        float bacc = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t w = words[wi];
            #pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                uint8_t byte = (uint8_t)((w >> (8 * bb)) & 0xFFu);
                int lidx = (s << 8) | (int)byte;
                float4 tv = __ldg(&tcq_vals[lidx]);
                float4 xv = xb4[wi * 4 + bb];
                bacc = fmaf(tv.x, xv.x, bacc);
                bacc = fmaf(tv.y, xv.y, bacc);
                bacc = fmaf(tv.z, xv.z, bacc);
                bacc = fmaf(tv.w, xv.w, bacc);
                s = (int)__ldg(&tcq_next[lidx]);
            }
        }
        acc = fmaf(sc, bacc, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[row] = acc;
}

/* ---------- CUDA XPv4 Attention kernels (D=128, C=16, FP16 K/V) ---------- */

__global__ void k_attn_full_fp16(float *__restrict__ out,
                                 const float *__restrict__ q,
                                 const __half *__restrict__ K,
                                 const __half *__restrict__ V,
                                 int T) {
    /* 1 block of 128 threads computes full exact 2-pass softmax attention for D=128 */
    __shared__ float sq[XSB_ATTN_D];
    __shared__ float sred[4];
    int tid = threadIdx.x;
    sq[tid] = q[tid];
    __syncthreads();

    float m = -1e30f;
    float se = 0.0f;
    float acc_v = 0.0f;
    for (int t = 0; t < T; ++t) {
        float prod = sq[tid] * __half2float(K[(size_t)t * XSB_ATTN_D + (size_t)tid]);
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
        if ((tid & 31) == 0) sred[tid >> 5] = prod;
        __syncthreads();
        float s = sred[0] + sred[1] + sred[2] + sred[3];
        if (s > m) {
            float sc = expf(m - s);
            se = se * sc + 1.0f;
            acc_v = acc_v * sc + __half2float(V[(size_t)t * XSB_ATTN_D + (size_t)tid]);
            m = s;
        } else {
            float w = expf(s - m);
            se += w;
            acc_v += w * __half2float(V[(size_t)t * XSB_ATTN_D + (size_t)tid]);
        }
        __syncthreads();
    }
    out[tid] = (se > 0.0f) ? (acc_v / se) : 0.0f;
}

__global__ void k_attn_xpv4_fp16(float *__restrict__ out,
                                 int *__restrict__ pruned_out,
                                 const float *__restrict__ q,
                                 const __half *__restrict__ K,
                                 const __half *__restrict__ V,
                                 const __half *__restrict__ lo,
                                 const __half *__restrict__ hi,
                                 int T) {
    /* 1 block of 128 threads: chunk-AABB upper bound prunes chunks with ub < m - 18.0 */
    __shared__ float sq[XSB_ATTN_D];
    __shared__ float sred[4];
    int tid = threadIdx.x;
    sq[tid] = q[tid];
    __syncthreads();

    /* Seed lower bound on global max from token 0 (attention sink) */
    float p0 = sq[tid] * __half2float(K[tid]);
    for (int off = 16; off > 0; off >>= 1) p0 += __shfl_down_sync(0xFFFFFFFFu, p0, off);
    if ((tid & 31) == 0) sred[tid >> 5] = p0;
    __syncthreads();
    float m = sred[0] + sred[1] + sred[2] + sred[3];
    float tau = m - 18.0f;
    float se = 0.0f;
    float acc_v = 0.0f;
    int pruned = 0;
    int nch = T / XSB_CHUNK_C;

    for (int c = 0; c < nch; ++c) {
        size_t coff = (size_t)c * XSB_ATTN_D + (size_t)tid;
        float a = sq[tid] * __half2float(lo[coff]);
        float b = sq[tid] * __half2float(hi[coff]);
        float ubp = (a > b) ? a : b;
        for (int off = 16; off > 0; off >>= 1) ubp += __shfl_down_sync(0xFFFFFFFFu, ubp, off);
        if ((tid & 31) == 0) sred[tid >> 5] = ubp;
        __syncthreads();
        float ub = sred[0] + sred[1] + sred[2] + sred[3];
        if (ub < tau) {
            pruned++;
            continue;
        }
        int base = c * XSB_CHUNK_C;
        for (int t = base; t < base + XSB_CHUNK_C; ++t) {
            float prod = sq[tid] * __half2float(K[(size_t)t * XSB_ATTN_D + (size_t)tid]);
            for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
            if ((tid & 31) == 0) sred[tid >> 5] = prod;
            __syncthreads();
            float s = sred[0] + sred[1] + sred[2] + sred[3];
            if (s > m) {
                float sc = expf(m - s);
                se = se * sc + 1.0f;
                acc_v = acc_v * sc + __half2float(V[(size_t)t * XSB_ATTN_D + (size_t)tid]);
                m = s;
                tau = m - 18.0f;
            } else if (s >= tau) {
                float w = expf(s - m);
                se += w;
                acc_v += w * __half2float(V[(size_t)t * XSB_ATTN_D + (size_t)tid]);
            }
            __syncthreads();
        }
    }
    out[tid] = (se > 0.0f) ? (acc_v / se) : 0.0f;
    if (tid == 0) *pruned_out = pruned;
}

static uint16_t *load_bf16_file(const char *path, int rows, int cols) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); return nullptr; }
    size_t n = (size_t)rows * (size_t)cols;
    uint16_t *buf = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!buf) { fclose(f); return nullptr; }
    size_t got = fread(buf, sizeof(uint16_t), n, f);
    fclose(f);
    if (got != n) {
        fprintf(stderr, "ERROR: expected %zu BF16 elems, got %zu from %s\n", n, got, path);
        free(buf);
        return nullptr;
    }
    return buf;
}

static int parse_shape(const char *s, int *r, int *c) {
    if (sscanf(s, "%dx%d", r, c) != 2 && sscanf(s, "%d,%d", r, c) != 2) return -1;
    if (*r <= 0 || *c <= 0 || (*c % 128) != 0) return -1;
    return 0;
}

static float bench_ms(cudaEvent_t ev0, cudaEvent_t ev1, int reps) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms / (float)reps;
}

template <typename Fn>
static float bench_loop(cudaEvent_t ev0, cudaEvent_t ev1, int reps, int per_rep_median, Fn &&fn) {
    if (!per_rep_median) {
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int k = 0; k < reps; ++k) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        return bench_ms(ev0, ev1, reps);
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
    int skip_attn = 0;
    int max_vram_mib = 256;
    int headroom_mib = 128;
    double baseline_bpw = 2.9;
    const char *bf16_file = nullptr;
    int shapes_r[XSB_MAX_SHAPES], shapes_c[XSB_MAX_SHAPES], n_shapes = 0;
    int seqs[XSB_MAX_SEQS], n_seqs = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--json")) json_mode = 1;
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--per-rep-median")) per_rep_median = 1;
        else if (!strcmp(argv[i], "--skip-attn")) skip_attn = 1;
        else if (!strcmp(argv[i], "--max-vram-mib") && i + 1 < argc) max_vram_mib = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--headroom-mib") && i + 1 < argc) headroom_mib = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--baseline-bpw") && i + 1 < argc) baseline_bpw = atof(argv[++i]);
        else if (!strcmp(argv[i], "--bf16-file") && i + 1 < argc) bf16_file = argv[++i];
        else if (!strcmp(argv[i], "--shape") && i + 1 < argc) {
            if (n_shapes >= XSB_MAX_SHAPES || parse_shape(argv[++i], &shapes_r[n_shapes], &shapes_c[n_shapes]) != 0) {
                fprintf(stderr, "ERROR: invalid --shape (cols must be multiple of 128)\n"); return 2;
            }
            n_shapes++;
        } else if (!strcmp(argv[i], "--seq") && i + 1 < argc) {
            if (n_seqs >= XSB_MAX_SEQS) return 2;
            int t = atoi(argv[++i]);
            if (t <= 0 || (t % XSB_CHUNK_C) != 0) { fprintf(stderr, "ERROR: invalid --seq\n"); return 2; }
            seqs[n_seqs++] = t;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: %s [--json] [--max-vram-mib N] [--headroom-mib N] [--baseline-bpw F] [--reps N] [--per-rep-median] [--skip-attn] [--shape RxC] [--seq T] [--bf16-file path]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "ERROR: unknown arg %s\n", argv[i]); return 2;
        }
    }
    if (reps < 1) reps = 1;
    if (n_shapes == 0) {
        shapes_r[0] = 1024; shapes_c[0] = 1024;
        shapes_r[1] = 4096; shapes_c[1] = 4096;
        shapes_r[2] = 4096; shapes_c[2] = 11008;
        shapes_r[3] = 8192; shapes_c[3] = 8192;
        n_shapes = 4;
    }
    if (n_seqs == 0) {
        seqs[0] = 4096; seqs[1] = 32768; seqs[2] = 131072; seqs[3] = 262144;
        n_seqs = 4;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    tcq8_init();

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    int failed = 0;
    const size_t max_vram_b = (size_t)max_vram_mib * 1024ULL * 1024ULL;
    const size_t headroom_b = (size_t)headroom_mib * 1024ULL * 1024ULL;

    if (json_mode) {
        printf("{\"backend\":\"cuda\",\"gpu\":\"%s\",\"sm\":\"sm_%d%d\",\"free_mib\":%.1f,\"total_mib\":%.1f,"
               "\"max_vram_mib\":%d,\"headroom_mib\":%d,\"baseline_bpw\":%.4f,\"reps\":%d,\"gemv\":[",
               prop.name, prop.major, prop.minor,
               (double)free_b / (1024.0 * 1024.0), (double)total_b / (1024.0 * 1024.0),
               max_vram_mib, headroom_mib, baseline_bpw, reps);
    } else {
        printf("=== xeno-serve-bench CUDA | %s (sm_%d%d) | free=%.1f/%.1f MiB | guard=%d MiB (+%d headroom) ===\n",
               prop.name, prop.major, prop.minor,
               (double)free_b / (1024.0 * 1024.0), (double)total_b / (1024.0 * 1024.0),
               max_vram_mib, headroom_mib);
    }

    /* ---- Part A: GEMV Shootout (sequential alloc/free per shape) ---- */
    for (int si = 0; si < n_shapes; ++si) {
        int R = shapes_r[si], C = shapes_c[si];
        size_t n = (size_t)R * (size_t)C;
        size_t n_blk = n >> 6;
        /* Upper-bound device footprint: BF16 + XBT1(sm+nib+1% exc) + TCQ8 + x/xh/y */
        size_t est_req = n * 2u + n + ((n + 1u) >> 1) + (n / 100u + 16u) * 5u + n_blk * 19u + (size_t)(C * 2 + R * 3) * 4u;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if (est_req > max_vram_b || free_b < est_req + headroom_b) {
            if (json_mode) {
                printf("%s{\"rows\":%d,\"cols\":%d,\"status\":\"SKIP_VRAM_GUARD\",\"est_mib\":%.1f,\"free_mib\":%.1f}",
                       (si > 0) ? "," : "", R, C, (double)est_req / 1048576.0, (double)free_b / 1048576.0);
            } else {
                printf("[GEMV %dx%d] SKIP_VRAM_GUARD (est=%.1f MiB, free=%.1f MiB, limit=%d MiB)\n",
                       R, C, (double)est_req / 1048576.0, (double)free_b / 1048576.0, max_vram_mib);
            }
            continue;
        }

        const char *src = "synthetic_gauss";
        uint16_t *w_h = nullptr;
        if (bf16_file && si == 0) {
            w_h = load_bf16_file(bf16_file, R, C);
            if (!w_h) return 1;
            src = bf16_file;
        } else {
            w_h = (uint16_t *)malloc(n * sizeof(uint16_t));
            for (size_t i = 0; i < n; ++i) w_h[i] = f32_to_bf16_rn(rng_n() * 0.02f);
        }

        uint8_t *sm_h = (uint8_t *)malloc(n);
        uint8_t *nib_h = (uint8_t *)malloc((n + 1u) >> 1);
        uint8_t *exc_h = nullptr;
        uint8_t lut_h[16];
        uint32_t n_exc = 0;
        size_t xbt_bytes = pack_xbt1(w_h, R, C, sm_h, nib_h, &exc_h, lut_h, &n_exc);

        uint8_t *sym_h = (uint8_t *)malloc(n_blk * 16u);
        uint8_t *st_h = (uint8_t *)malloc(n_blk);
        uint16_t *sc_h = (uint16_t *)malloc(n_blk * sizeof(uint16_t));
        size_t tcq_bytes = pack_tcq8(w_h, R, C, sym_h, st_h, sc_h);

        float *x_h = (float *)malloc((size_t)C * sizeof(float));
        float *xh_h = (float *)malloc((size_t)C * sizeof(float));
        float *y_bf16_h = (float *)malloc((size_t)R * sizeof(float));
        float *y_xbt1_h = (float *)malloc((size_t)R * sizeof(float));
        float *y_tcq8_h = (float *)malloc((size_t)R * sizeof(float));
        for (int c = 0; c < C; ++c) x_h[c] = rng_n();
        memcpy(xh_h, x_h, (size_t)C * sizeof(float));
        for (int c = 0; c < C; c += 128) fwht128_host(xh_h + c);

        /* Allocate device buffers strictly for this shape */
        uint16_t *w_d = nullptr, *sc_d = nullptr;
        uint8_t *sm_d = nullptr, *nib_d = nullptr, *exc_d = nullptr, *lut_d = nullptr, *sym_d = nullptr, *st_d = nullptr;
        float *x_d = nullptr, *xh_d = nullptr, *y_d = nullptr;
        CUDA_CHECK(cudaMalloc(&w_d, n * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&sm_d, n));
        CUDA_CHECK(cudaMalloc(&nib_d, (n + 1u) >> 1));
        if (n_exc > 0u) CUDA_CHECK(cudaMalloc(&exc_d, (size_t)n_exc * 5u));
        CUDA_CHECK(cudaMalloc(&lut_d, 16));
        CUDA_CHECK(cudaMalloc(&sym_d, n_blk * 16u));
        CUDA_CHECK(cudaMalloc(&st_d, n_blk));
        CUDA_CHECK(cudaMalloc(&sc_d, n_blk * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&x_d, (size_t)C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&xh_d, (size_t)C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&y_d, (size_t)R * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(w_d, w_h, n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(sm_d, sm_h, n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(nib_d, nib_h, (n + 1u) >> 1, cudaMemcpyHostToDevice));
        if (n_exc > 0u) CUDA_CHECK(cudaMemcpy(exc_d, exc_h, (size_t)n_exc * 5u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(lut_d, lut_h, 16, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(sym_d, sym_h, n_blk * 16u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(st_d, st_h, n_blk, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(sc_d, sc_h, n_blk * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(x_d, x_h, (size_t)C * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(xh_d, xh_h, (size_t)C * sizeof(float), cudaMemcpyHostToDevice));

        int warps_per_block = 4;
        int threads = warps_per_block * 32;
        int grid = (R + warps_per_block - 1) / warps_per_block;

        /* Warmup & copy back outputs for accuracy verification */
        k_bf16_gemv_ref<<<grid, threads>>>(y_d, w_d, x_d, R, C);
        CUDA_CHECK(cudaMemcpy(y_bf16_h, y_d, (size_t)R * sizeof(float), cudaMemcpyDeviceToHost));
        k_xbt1_gemv<<<grid, threads>>>(y_d, sm_d, nib_d, exc_d, lut_d, n_exc, x_d, R, C);
        CUDA_CHECK(cudaMemcpy(y_xbt1_h, y_d, (size_t)R * sizeof(float), cudaMemcpyDeviceToHost));
        k_fwht128_vec<<<C / 128, 128>>>(xh_d, x_d, C);
        k_tcq8_gemv<<<grid, threads>>>(y_d, sym_d, st_d, sc_d, g_tcq8_vals_d, g_tcq8_next_d, xh_d, R, C);
        CUDA_CHECK(cudaMemcpy(y_tcq8_h, y_d, (size_t)R * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());

        /* Timed loops */
        float ms_bf16 = bench_loop(ev0, ev1, reps, per_rep_median, [&]() {
            k_bf16_gemv_ref<<<grid, threads>>>(y_d, w_d, x_d, R, C);
        });
        float ms_xbt1 = bench_loop(ev0, ev1, reps, per_rep_median, [&]() {
            k_xbt1_gemv<<<grid, threads>>>(y_d, sm_d, nib_d, exc_d, lut_d, n_exc, x_d, R, C);
        });
        float ms_tcq8_pure = bench_loop(ev0, ev1, reps, per_rep_median, [&]() {
            k_tcq8_gemv<<<grid, threads>>>(y_d, sym_d, st_d, sc_d, g_tcq8_vals_d, g_tcq8_next_d, xh_d, R, C);
        });
        float ms_tcq8_e2e = bench_loop(ev0, ev1, reps, per_rep_median, [&]() {
            k_fwht128_vec<<<C / 128, 128>>>(xh_d, x_d, C);
            k_tcq8_gemv<<<grid, threads>>>(y_d, sym_d, st_d, sc_d, g_tcq8_vals_d, g_tcq8_next_d, xh_d, R, C);
        });

        double xbt_cos, xbt_rel, xbt_max, tcq_cos, tcq_rel, tcq_max;
        vec_metrics(y_bf16_h, y_xbt1_h, R, &xbt_cos, &xbt_rel, &xbt_max);
        vec_metrics(y_bf16_h, y_tcq8_h, R, &tcq_cos, &tcq_rel, &tcq_max);
        if (xbt_max >= 1e-5) failed = 1;

        double bf16_bytes = (double)n * 2.0;
        double xbt_bpp = (double)xbt_bytes * 8.0 / (double)n;
        double tcq_bpp = (double)tcq_bytes * 8.0 / (double)n;
        double gbs_bf16 = (bf16_bytes / 1e9) / (ms_bf16 / 1e3);
        double gbs_xbt1 = (bf16_bytes / 1e9) / (ms_xbt1 / 1e3);
        double gbs_tcq8 = (bf16_bytes / 1e9) / (ms_tcq8_pure / 1e3);
        double gbs_tcq8_e2e = (bf16_bytes / 1e9) / (ms_tcq8_e2e / 1e3);

        if (json_mode) {
            printf("%s{\"rows\":%d,\"cols\":%d,\"source\":\"%s\",\"status\":\"OK\","
                   "\"bf16\":{\"bpp\":16.0,\"ms\":%.4f,\"eff_gbs\":%.3f},"
                   "\"xbt1\":{\"bpp\":%.4f,\"ms\":%.4f,\"eff_gbs\":%.3f,\"speedup_vs_bf16\":%.4f,\"cos\":%.6f,\"rel_l2\":%.3e,\"max_err\":%.3e},"
                   "\"tcq8\":{\"bpp\":%.4f,\"ms_pure\":%.4f,\"ms_e2e\":%.4f,\"eff_gbs_pure\":%.3f,\"eff_gbs_e2e\":%.3f,"
                   "\"speedup_vs_bf16\":%.4f,\"speedup_e2e_vs_bf16\":%.4f,\"cos\":%.6f,\"rel_l2\":%.3e,\"max_err\":%.3e}}",
                   (si > 0) ? "," : "", R, C, src,
                   ms_bf16, gbs_bf16,
                   xbt_bpp, ms_xbt1, gbs_xbt1, ms_bf16 / ms_xbt1, xbt_cos, xbt_rel, xbt_max,
                   tcq_bpp, ms_tcq8_pure, ms_tcq8_e2e, gbs_tcq8, gbs_tcq8_e2e,
                   ms_bf16 / ms_tcq8_pure, ms_bf16 / ms_tcq8_e2e, tcq_cos, tcq_rel, tcq_max);
        } else {
            printf("[GEMV %dx%d] BF16 %.3f ms (%.1f GB/s) | XBT1 %.3f ms (%.1f eff-GB/s, %.2fx, err=%.2e) | "
                   "TCQ8 pure %.3f ms / e2e %.3f ms (%.1f / %.1f eff-GB/s, %.2fx / %.2fx, cos=%.4f)\n",
                   R, C, ms_bf16, gbs_bf16,
                   ms_xbt1, gbs_xbt1, ms_bf16 / ms_xbt1, xbt_max,
                   ms_tcq8_pure, ms_tcq8_e2e, gbs_tcq8, gbs_tcq8_e2e,
                   ms_bf16 / ms_tcq8_pure, ms_bf16 / ms_tcq8_e2e, tcq_cos);
        }

        cudaFree(w_d); cudaFree(sm_d); cudaFree(nib_d); if (exc_d) cudaFree(exc_d);
        cudaFree(lut_d); cudaFree(sym_d); cudaFree(st_d); cudaFree(sc_d);
        cudaFree(x_d); cudaFree(xh_d); cudaFree(y_d);
        free(w_h); free(sm_h); free(nib_h); free(exc_h); free(sym_h); free(st_h); free(sc_h);
        free(x_h); free(xh_h); free(y_bf16_h); free(y_xbt1_h); free(y_tcq8_h);
    }

    if (json_mode) printf("],\"attention\":[");

    /* ---- Part B: XPv4 Attention Shootout (FP16 K/V, D=128, C=16) ---- */
    int attn_idx = 0;
    for (int ti = 0; ti < (skip_attn ? 0 : n_seqs); ++ti) {
        int T = seqs[ti];
        int nch = T / XSB_CHUNK_C;
        size_t est_req = (size_t)T * XSB_ATTN_D * 4u + (size_t)nch * XSB_ATTN_D * 4u + 4096u;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if (est_req > max_vram_b || free_b < est_req + headroom_b) {
            if (json_mode) {
                printf("%s{\"T\":%d,\"D\":%d,\"C\":%d,\"mode\":\"both\",\"status\":\"SKIP_VRAM_GUARD\",\"est_mib\":%.1f,\"free_mib\":%.1f}",
                       (attn_idx > 0) ? "," : "", T, XSB_ATTN_D, XSB_CHUNK_C,
                       (double)est_req / 1048576.0, (double)free_b / 1048576.0);
            } else {
                printf("[ATTN T=%6d] SKIP_VRAM_GUARD (est=%.1f MiB, free=%.1f MiB, limit=%d MiB)\n",
                       T, (double)est_req / 1048576.0, (double)free_b / 1048576.0, max_vram_mib);
            }
            attn_idx++;
            continue;
        }

        __half *K_h = (__half *)malloc((size_t)T * XSB_ATTN_D * sizeof(__half));
        __half *V_h = (__half *)malloc((size_t)T * XSB_ATTN_D * sizeof(__half));
        __half *lo_h = (__half *)malloc((size_t)nch * XSB_ATTN_D * sizeof(__half));
        __half *hi_h = (__half *)malloc((size_t)nch * XSB_ATTN_D * sizeof(__half));
        float q_h[XSB_ATTN_D], o_full_h[XSB_ATTN_D], o_pr_h[XSB_ATTN_D];

        __half *K_d = nullptr, *V_d = nullptr, *lo_d = nullptr, *hi_d = nullptr;
        float *q_d = nullptr, *out_d = nullptr;
        int *pruned_d = nullptr;
        CUDA_CHECK(cudaMalloc(&K_d, (size_t)T * XSB_ATTN_D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&V_d, (size_t)T * XSB_ATTN_D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&lo_d, (size_t)nch * XSB_ATTN_D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&hi_d, (size_t)nch * XSB_ATTN_D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&q_d, XSB_ATTN_D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&out_d, XSB_ATTN_D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&pruned_d, sizeof(int)));

        for (int mode = 0; mode < 2; ++mode) {
            const char *mname = (mode == 0) ? "peaked" : "uniform";
            for (int d = 0; d < XSB_ATTN_D; ++d) q_h[d] = rng_u() * 2.0f - 1.0f;
            for (size_t i = 0; i < (size_t)T * XSB_ATTN_D; ++i) {
                K_h[i] = __float2half((rng_u() * 2.0f - 1.0f) * (mode == 0 ? 0.35f : 0.25f));
                V_h[i] = __float2half(rng_u() * 2.0f - 1.0f);
            }
            if (mode == 0) {
                int spikes[5] = {0, 17, T / 4, T / 2, T - 3};
                for (int k = 0; k < 5; ++k) {
                    float amp = (k == 0) ? 4.0f : 3.0f;
                    for (int d = 0; d < XSB_ATTN_D; ++d) {
                        K_h[(size_t)spikes[k] * XSB_ATTN_D + (size_t)d] = __float2half(q_h[d] * amp);
                    }
                }
            }
            for (int c = 0; c < nch; ++c) {
                for (int d = 0; d < XSB_ATTN_D; ++d) {
                    float l = 1e30f, h = -1e30f;
                    for (int t = c * XSB_CHUNK_C; t < (c + 1) * XSB_CHUNK_C; ++t) {
                        float v = __half2float(K_h[(size_t)t * XSB_ATTN_D + (size_t)d]);
                        if (v < l) l = v;
                        if (v > h) h = v;
                    }
                    lo_h[(size_t)c * XSB_ATTN_D + (size_t)d] = __float2half(l);
                    hi_h[(size_t)c * XSB_ATTN_D + (size_t)d] = __float2half(h);
                }
            }
            CUDA_CHECK(cudaMemcpy(K_d, K_h, (size_t)T * XSB_ATTN_D * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(V_d, V_h, (size_t)T * XSB_ATTN_D * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(lo_d, lo_h, (size_t)nch * XSB_ATTN_D * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(hi_d, hi_h, (size_t)nch * XSB_ATTN_D * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(q_d, q_h, XSB_ATTN_D * sizeof(float), cudaMemcpyHostToDevice));

            k_attn_full_fp16<<<1, XSB_ATTN_D>>>(out_d, q_d, K_d, V_d, T);
            CUDA_CHECK(cudaMemcpy(o_full_h, out_d, XSB_ATTN_D * sizeof(float), cudaMemcpyDeviceToHost));
            int pruned_h = 0;
            k_attn_xpv4_fp16<<<1, XSB_ATTN_D>>>(out_d, pruned_d, q_d, K_d, V_d, lo_d, hi_d, T);
            CUDA_CHECK(cudaMemcpy(o_pr_h, out_d, XSB_ATTN_D * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&pruned_h, pruned_d, sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());

            int areps = (reps < 5) ? reps : 5;
            float ms_full = bench_loop(ev0, ev1, areps, per_rep_median, [&]() {
                k_attn_full_fp16<<<1, XSB_ATTN_D>>>(out_d, q_d, K_d, V_d, T);
            });
            float ms_pr = bench_loop(ev0, ev1, areps, per_rep_median, [&]() {
                k_attn_xpv4_fp16<<<1, XSB_ATTN_D>>>(out_d, pruned_d, q_d, K_d, V_d, lo_d, hi_d, T);
            });

            double a_cos, a_rel, a_max;
            vec_metrics(o_full_h, o_pr_h, XSB_ATTN_D, &a_cos, &a_rel, &a_max);
            double pruned_pct = 100.0 * (double)pruned_h / (double)nch;
            if (a_max >= 5e-3) failed = 1;

            if (json_mode) {
                printf("%s{\"T\":%d,\"D\":%d,\"C\":%d,\"mode\":\"%s\",\"status\":\"OK\","
                       "\"ms_full\":%.4f,\"ms_pruned\":%.4f,\"speedup\":%.4f,"
                       "\"chunks_pruned_pct\":%.2f,\"max_err\":%.3e,\"cos\":%.8f}",
                       (attn_idx > 0) ? "," : "", T, XSB_ATTN_D, XSB_CHUNK_C, mname,
                       ms_full, ms_pr, ms_full / ms_pr, pruned_pct, a_max, a_cos);
            } else {
                printf("[ATTN T=%6d %-7s] full %.3f ms | XPv4 %.3f ms (%.2fx, pruned=%.2f%%, max_err=%.2e)\n",
                       T, mname, ms_full, ms_pr, ms_full / ms_pr, pruned_pct, a_max);
            }
            attn_idx++;
        }

        cudaFree(K_d); cudaFree(V_d); cudaFree(lo_d); cudaFree(hi_d);
        cudaFree(q_d); cudaFree(out_d); cudaFree(pruned_d);
        free(K_h); free(V_h); free(lo_h); free(hi_h);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    if (g_tcq8_vals_d) CUDA_CHECK(cudaFree(g_tcq8_vals_d));
    if (g_tcq8_next_d) CUDA_CHECK(cudaFree(g_tcq8_next_d));

    if (json_mode) printf("],\"pass\":%s}\n", failed ? "false" : "true");
    else printf("RESULT: %s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
