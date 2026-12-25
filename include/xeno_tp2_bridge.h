/* xeno_tp2_bridge.h — Minimal TP=2 streaming serving bridge ABI (v0x00010000)
 *
 * Pure-C99 host-side reference for:
 *   1. Row/column shard planning (TP=2 rank 0/1 manifest sharding)
 *   2. Paged KV-cache XPv4 chunk-AABB sidecar (C=16 tokens per chunk)
 *
 * NCCL collective launch and the HTTP/SSE OpenAI loop are intentionally left
 * to the integration layer; this header and its C99 implementation cover the
 * deterministic tensor-shard math and exact branch-and-bound bounds.
 */
#ifndef XENO_TP2_BRIDGE_H
#define XENO_TP2_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XTB_ABI_VERSION 0x00010000u
#define XTB_KV_CHUNK_C 16

typedef enum {
    XTB_WEIGHT_EXL3 = 0, /* existing baseline (2.90 or 1.55 bpw) */
    XTB_WEIGHT_XBT1 = 1, /* bit-exact BF16 replacement */
    XTB_WEIGHT_TCQ8 = 2  /* lossy 2.375 bpp trellis */
} xtb_weight_kind_t;

typedef enum {
    XTB_SPLIT_OUTPUT_COL = 0, /* rows split across ranks; no allreduce */
    XTB_SPLIT_INPUT_ROW = 1   /* cols split across ranks; allreduce sum */
} xtb_split_axis_t;

typedef struct {
    int rank;          /* 0 or 1 */
    int world_size;    /* 2 */
    int max_ctx;       /* e.g. 1048576 */
    int kv_chunk;      /* 16 tokens per AABB summary */
    float xpv4_margin; /* 18.0f -> exp(-18) ~= 1.52e-8 tail bound */
    void *nccl_comm;   /* opaque ncclComm_t */
    void *stream;      /* opaque cudaStream_t */
} xtb_ctx_t;

typedef struct {
    int world_size;
    int rank;
    int rows;
    int cols;
    int rows_local;
    int cols_local;
    int row_offset;
    int col_offset;
    int split_axis;   /* xtb_split_axis_t */
    int allreduce;    /* 0 = none, 1 = sum across ranks */
    size_t elem_offset; /* element offset into the row-major [rows, cols] tensor */
} xtb_shard_plan_t;

/* Paged KV AABB sidecar: lo/hi fp16 arrays of shape [n_chunks, head_dim] */
typedef struct {
    int head_dim;
    int n_chunks;
    int chunk_tokens;
    uint16_t *lo; /* fp16 bit patterns, [n_chunks * head_dim] */
    uint16_t *hi; /* fp16 bit patterns, [n_chunks * head_dim] */
} xtb_kv_aabb_t;

/* ---- 1. Tensor-parallel shard planning ---- */

/* Compute rank-local slice for a [rows, cols] weight matrix.
 * Output split (axis=0): splits rows evenly (requires rows % world_size == 0).
 * Input split  (axis=1): splits cols evenly (requires cols % world_size == 0).
 * Returns 0 on success, negative on invalid arguments. */
int xtb_plan_shard(int rows, int cols, int world_size, int rank, int split_axis,
                   xtb_shard_plan_t *out);

/* Parse a TSV manifest line "<name>\t<kind>\t<rows>\t<cols>\t<axis>\t<path>"
 * and return the shard plan for `rank`. Returns 0 on match, -1 if not found,
 * -2 on malformed line. */
int xtb_manifest_find_shard(const char *manifest_tsv, const char *tensor_name,
                            int world_size, int rank, xtb_shard_plan_t *out);

/* ---- 2. XPv4 paged KV chunk-AABB sidecar ---- */

/* Bytes required for lo+hi sidecar of shape [n_chunks, head_dim] fp16. */
size_t xtb_kv_aabb_sidecar_bytes(int head_dim, int n_chunks);

/* Allocate zeroed lo/hi buffers. Returns 0 on success, -1 on allocation failure. */
int xtb_kv_aabb_init(xtb_kv_aabb_t *aabb, int head_dim, int n_chunks);
void xtb_kv_aabb_free(xtb_kv_aabb_t *aabb);

/* Compute elementwise min/max over C tokens of one chunk.
 * k_chunk_fp16 points to C * head_dim fp16 bit patterns. */
int xtb_kv_aabb_update(xtb_kv_aabb_t *aabb, int chunk, const uint16_t *k_chunk_fp16);

/* Exact upper bound UB_c = sum_d max(q_d * lo[c,d], q_d * hi[c,d]). */
int xtb_kv_aabb_upper_bound(const xtb_kv_aabb_t *aabb, int chunk,
                            const float *q, float *out_ub);

/* Mark chunks where UB_c < tau for pruning (1 = pruned, 0 = keep).
 * Returns number of pruned chunks, or negative on invalid arguments. */
int xtb_kv_aabb_prune_chunks(const xtb_kv_aabb_t *aabb, const float *q, float tau,
                             uint8_t *pruned_flags, int max_chunks);

/* ---- 3. Draft ABI hooks (implemented by CUDA/NCCL integration) ---- */

int xtb_linear_gemv(xtb_ctx_t *ctx, xtb_weight_kind_t kind,
                    const void *w_packed, const float *x, float *y,
                    int rows_local, int cols_local, int allreduce_sum);

int xtb_kv_append(xtb_ctx_t *ctx, int layer, int pos,
                  const void *k_fp16, const void *v_fp16,
                  void *lo_fp16, void *hi_fp16);

int xtb_attn_decode(xtb_ctx_t *ctx, int layer, int seq_len,
                    const float *q, const void *K_fp16, const void *V_fp16,
                    const void *lo_fp16, const void *hi_fp16,
                    float *out, int *out_chunks_pruned);

#ifdef __cplusplus
}
#endif

#endif /* XENO_TP2_BRIDGE_H */
