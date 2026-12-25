/* serve_bridge_manifest.c — Pure-C99 reference for TP=2 shard planning and
 * XPv4 paged KV chunk-AABB sidecar (see include/xeno_tp2_bridge.h). */
#include "xeno_tp2_bridge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t xtb_u32_from_f32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float xtb_f32_from_u32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static float xtb_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            /* subnormal: normalize */
            exp = 113u; /* 127 - 14 */
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return xtb_f32_from_u32(bits);
}

static uint16_t xtb_f32_to_fp16(float x) {
    uint32_t u = xtb_u32_from_f32(x);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) {
        /* overflow or inf/nan */
        if (abs_u > 0x7F800000u) return (uint16_t)(sign | 0x7E00u); /* NaN */
        return (uint16_t)(sign | 0x7C00u); /* Inf */
    }
    if (abs_u < 0x38800000u) {
        /* subnormal or zero */
        if (abs_u < 0x33000000u) return (uint16_t)sign;
        uint32_t exp = (abs_u >> 23);
        uint32_t shift = 126u - exp;
        uint32_t mant = ((abs_u & 0x7FFFFFu) | 0x800000u) >> shift;
        /* round to nearest even */
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem = ((abs_u & 0x7FFFFFu) | 0x800000u) & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (mant & 1u))) mant++;
        return (uint16_t)(sign | (mant & 0x03FFu));
    }
    uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    uint32_t mant = (abs_u >> 13) & 0x03FFu;
    uint32_t rem = abs_u & 0x1FFFu;
    uint32_t half = 0x1000u;
    uint32_t res = exp | mant;
    if (rem > half || (rem == half && (res & 1u))) res++;
    return (uint16_t)(sign | res);
}

int xtb_plan_shard(int rows, int cols, int world_size, int rank, int split_axis,
                   xtb_shard_plan_t *out) {
    if (!out || rows <= 0 || cols <= 0 || world_size <= 0 || rank < 0 || rank >= world_size) {
        return -1;
    }
    if (split_axis != XTB_SPLIT_OUTPUT_COL && split_axis != XTB_SPLIT_INPUT_ROW) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->world_size = world_size;
    out->rank = rank;
    out->rows = rows;
    out->cols = cols;
    out->split_axis = split_axis;
    if (split_axis == XTB_SPLIT_OUTPUT_COL) {
        if (rows % world_size != 0) return -1;
        out->rows_local = rows / world_size;
        out->cols_local = cols;
        out->row_offset = rank * out->rows_local;
        out->col_offset = 0;
        out->allreduce = 0;
        out->elem_offset = (size_t)out->row_offset * (size_t)cols;
    } else {
        if (cols % world_size != 0) return -1;
        out->rows_local = rows;
        out->cols_local = cols / world_size;
        out->row_offset = 0;
        out->col_offset = rank * out->cols_local;
        out->allreduce = 1;
        out->elem_offset = (size_t)out->col_offset;
    }
    return 0;
}

int xtb_manifest_find_shard(const char *manifest_tsv, const char *tensor_name,
                            int world_size, int rank, xtb_shard_plan_t *out) {
    if (!manifest_tsv || !tensor_name || !out) return -1;
    const char *p = manifest_tsv;
    while (*p) {
        const char *line_end = strchr(p, '\n');
        size_t len = line_end ? (size_t)(line_end - p) : strlen(p);
        while (len > 0 && (p[len - 1] == '\r' || p[len - 1] == ' ')) len--;
        if (len > 0 && p[0] != '#') {
            char line[1024];
            if (len >= sizeof(line)) len = sizeof(line) - 1;
            memcpy(line, p, len);
            line[len] = '\0';
            char *fields[6];
            int nf = 0;
            char *cur = line;
            while (*cur && nf < 6) {
                fields[nf++] = cur;
                char *tab = strchr(cur, '\t');
                if (!tab) break;
                *tab = '\0';
                cur = tab + 1;
            }
            if (nf >= 5 && strcmp(fields[0], tensor_name) == 0) {
                int rows = atoi(fields[2]);
                int cols = atoi(fields[3]);
                int axis = atoi(fields[4]);
                return xtb_plan_shard(rows, cols, world_size, rank, axis, out);
            }
        }
        if (!line_end) break;
        p = line_end + 1;
    }
    return -1;
}

size_t xtb_kv_aabb_sidecar_bytes(int head_dim, int n_chunks) {
    if (head_dim <= 0 || n_chunks <= 0) return 0;
    return (size_t)n_chunks * (size_t)head_dim * 2u * sizeof(uint16_t);
}

int xtb_kv_aabb_init(xtb_kv_aabb_t *aabb, int head_dim, int n_chunks) {
    if (!aabb || head_dim <= 0 || n_chunks <= 0) return -1;
    memset(aabb, 0, sizeof(*aabb));
    aabb->head_dim = head_dim;
    aabb->n_chunks = n_chunks;
    aabb->chunk_tokens = XTB_KV_CHUNK_C;
    size_t n = (size_t)head_dim * (size_t)n_chunks;
    aabb->lo = (uint16_t *)calloc(n, sizeof(uint16_t));
    aabb->hi = (uint16_t *)calloc(n, sizeof(uint16_t));
    if (!aabb->lo || !aabb->hi) {
        free(aabb->lo);
        free(aabb->hi);
        aabb->lo = NULL;
        aabb->hi = NULL;
        return -1;
    }
    return 0;
}

void xtb_kv_aabb_free(xtb_kv_aabb_t *aabb) {
    if (!aabb) return;
    free(aabb->lo);
    free(aabb->hi);
    aabb->lo = NULL;
    aabb->hi = NULL;
    aabb->head_dim = 0;
    aabb->n_chunks = 0;
}

int xtb_kv_aabb_update(xtb_kv_aabb_t *aabb, int chunk, const uint16_t *k_chunk_fp16) {
    if (!aabb || !aabb->lo || !aabb->hi || !k_chunk_fp16 ||
        chunk < 0 || chunk >= aabb->n_chunks || aabb->chunk_tokens <= 0) {
        return -1;
    }
    int D = aabb->head_dim;
    int C = aabb->chunk_tokens;
    for (int d = 0; d < D; ++d) {
        float lo = 1e30f, hi = -1e30f;
        for (int t = 0; t < C; ++t) {
            float v = xtb_fp16_to_f32(k_chunk_fp16[(size_t)t * (size_t)D + (size_t)d]);
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        size_t idx = (size_t)chunk * (size_t)D + (size_t)d;
        aabb->lo[idx] = xtb_f32_to_fp16(lo);
        aabb->hi[idx] = xtb_f32_to_fp16(hi);
    }
    return 0;
}

int xtb_kv_aabb_upper_bound(const xtb_kv_aabb_t *aabb, int chunk,
                            const float *q, float *out_ub) {
    if (!aabb || !aabb->lo || !aabb->hi || !q || !out_ub ||
        chunk < 0 || chunk >= aabb->n_chunks) {
        return -1;
    }
    int D = aabb->head_dim;
    size_t base = (size_t)chunk * (size_t)D;
    double ub = 0.0;
    for (int d = 0; d < D; ++d) {
        float qd = q[d];
        float lo = xtb_fp16_to_f32(aabb->lo[base + (size_t)d]);
        float hi = xtb_fp16_to_f32(aabb->hi[base + (size_t)d]);
        float a = qd * lo, b = qd * hi;
        ub += (double)(a > b ? a : b);
    }
    *out_ub = (float)ub;
    return 0;
}

int xtb_kv_aabb_prune_chunks(const xtb_kv_aabb_t *aabb, const float *q, float tau,
                             uint8_t *pruned_flags, int max_chunks) {
    if (!aabb || !pruned_flags || max_chunks < aabb->n_chunks) return -1;
    int pruned = 0;
    for (int c = 0; c < aabb->n_chunks; ++c) {
        float ub = 0.0f;
        if (xtb_kv_aabb_upper_bound(aabb, c, q, &ub) != 0) return -1;
        int p = (ub < tau) ? 1 : 0;
        pruned_flags[c] = (uint8_t)p;
        pruned += p;
    }
    return pruned;
}
