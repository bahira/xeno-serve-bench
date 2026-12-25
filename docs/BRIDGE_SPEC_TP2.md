# TP=2 Streaming Serving Bridge Specification (`xeno-serve-bench`)

This document specifies the minimal C/CUDA ABI and tensor pipeline required to chain existing `bahira/*` primitives into a streaming Tensor-Parallel (`TP=2`) inference backend on dual NVIDIA DGX Spark (`GB10 sm_121`, `2 × 121 GiB` unified LPDDR5X).

---

## 1. Existing Building Blocks vs Missing Glue

| Layer | Existing Component | Repo | Missing Glue for `TP=2` Serving |
| :--- | :--- | :--- | :--- |
| Weight storage & cold boot | `XNT1` mode 3 (`v7e4`, `38.59 GB/s` `sm_121`) + `XNF8` Engram (`O_DIRECT`) | `bahira/xeno` | Rank-sharded tensor manifest loader (`rank ∈ {0, 1}`) |
| Bit-exact BF16 GEMV | `XBT1` (`k_xbt1_gemv`, `1.29×` vs BF16, `err < 1e-6`) | `bahira/xeno-osfs` | Row/column sharding wrapper for `lm_head` & MoE routers |
| Lossy trellis GEMV | `TCQ8` (`2.375 bpp`, `k_tcq8_gemv`, `cos ≈ 0.947`) | `bahira/xeno-osfs` | Hessian/GPTQ-calibrated packer + fused `FWHT-128` epilogue |
| Long-ctx exact KV pruning | `XPv4` chunk-AABB (`C=16`, `τ = m - 18`) | `bahira/xeno` | Paged KV-cache sidecar (`lo_fp16[page]`, `hi_fp16[page]`) |
| Real EXL3 baseline | `tf_exl3_linear_*` decode-row GEMV (`mul1` codebook, Hadamard-128) | `TensorFold` (Apache-2.0, vendored in `cuda/exl3_decode.cuh`) | Benchmark reference in `cuda/exl3_decode_bench.cu` + `scripts/exl3_dequant.py` |
| Collective sync | — (none in `bahira/*` yet) | *new* | `NCCL` `ncclAllReduce` over dual-Spark 200GbE / RoCEv2 |
| HTTP/SSE streaming API | OpenAI-compatible loop (`TensorFold` is MLX/Zig) | *new* | Continuous batching scheduler + SSE token emitter |

**Implemented in this repo (C99 host reference, unit-tested in CI):**
- `include/xeno_tp2_bridge.h` + `src/serve_bridge_manifest.c`: rank-local shard planner (`xtb_plan_shard`), TSV manifest lookup (`xtb_manifest_find_shard`), and paged KV chunk-AABB sidecar (`xtb_kv_aabb_update`, `xtb_kv_aabb_upper_bound`, `xtb_kv_aabb_prune_chunks`).
- `scripts/exl3_dequant.py`: numpy reference EXL3 decoder (all 3 codebooks, bit-exact against `exl3_oracle.bin`) + raw BF16 / `EXL3LYR1` bundle export for single real layers.
- `cuda/exl3_decode_bench.cu`: standalone real EXL3 decode-row GEMV baseline (`mul1`, `K2 ∈ {6,8,10,12}`, `WK ∈ {4,8}`, `<256 MiB` VRAM guard) matching `scripts/exl3_dequant.py` within `rel_l2 ≈ 1.6e-3` (`cos ≈ 0.999999`).

---

## 2. Proposed Minimal C/CUDA Bridge ABI

```c
/* xeno_tp2_bridge.h — draft ABI (version 0x00010000u) */
typedef enum {
    XTB_WEIGHT_EXL3  = 0,  /* existing baseline (2.90 or 1.55 bpw) */
    XTB_WEIGHT_XBT1  = 1,  /* bit-exact BF16 replacement (lm_head, routers, >=4096^2) */
    XTB_WEIGHT_TCQ8  = 2,  /* CONDITIONAL: only calibrated dense layers >=4096^2 vs >2.375 bpw */
} xtb_weight_kind_t;

typedef struct {
    int rank;              /* 0 or 1 */
    int world_size;        /* 2 */
    int max_ctx;           /* e.g. 524288 or 1048576 */
    int kv_chunk;          /* 16 tokens per AABB summary */
    float xpv4_margin;     /* 18.0f -> exp(-18) ~= 1.52e-8 tail bound */
    void *nccl_comm;       /* ncclComm_t */
    void *stream;          /* cudaStream_t */
} xtb_ctx_t;

/* 1. Layer projection (column- or row-parallel) */
int xtb_linear_gemv(xtb_ctx_t *ctx, xtb_weight_kind_t kind,
                    const void *w_packed, const float *x, float *y,
                    int rows_local, int cols_local, int allreduce_sum);

/* 2. Paged KV append + incremental AABB update (zero extra DRAM pass) */
int xtb_kv_append(xtb_ctx_t *ctx, int layer, int pos,
                  const void *k_fp16, const void *v_fp16,
                  void *lo_fp16, void *hi_fp16);

/* 3. Exact chunk-AABB pruned attention decode */
int xtb_attn_decode(xtb_ctx_t *ctx, int layer, int seq_len,
                    const float *q, const void *K_fp16, const void *V_fp16,
                    const void *lo_fp16, const void *hi_fp16,
                    float *out, int *out_chunks_pruned);
```

### Memory Overhead of `XPv4` Sidecar

For `C = 16` tokens per chunk and `D = 128` (`FP16`):
- Raw K cache per chunk: `16 × 128 × 2 B = 4,096 B`
- AABB sidecar (`lo` + `hi`): `2 × 128 × 2 B = 512 B`
- **Overhead = `512 / (4096 + 4096) = 6.25%` of total K+V cache** (or `12.5%` of K alone)
- Updated incrementally on every 16-token boundary (`min`/`max` reduction inside `xtb_kv_append`).

---

## 3. Co-Resident `GB10` Safety Rules

- Never use `cudaHostRegisterMapped` (RW) on Grace/Blackwell unified memory (`0.16 GB/s` penalty documented in `RESULTS_DGX_SPARK_GB10.md`).
- Never call `cudaHostRegisterReadOnly` on CUDA `13.0.2` GB10 (unsupported).
- Always run `scripts/run_gb10_dryrun.sh` with `--max-vram-mib 256 --headroom-mib 128` before modifying a live `:8888` instance.

---

## 4. Integration Acceptance Gates

| Stage | Metric | Required Threshold |
| :--- | :--- | :--- |
| `XPv4` KV-page | `L_inf` vs dense FlashDecoding | `< 5e-3` (FP16) on both peaked & uniform controls |
| `XPv4` KV-page | Long-context decode (`T >= 131K`) | `>= 1.5×` layer speedup on real prompt KV |
| `XBT1` linear | `max_abs_err` vs BF16 | `< 1e-5` (bit-exact exponent lookup) |
| `XBT1` linear | End-to-end layer latency | `>= 1.15×` faster than BF16 baseline |
| `TCQ8` linear | Byte ratio vs serving baseline | `baseline_bpw > 2.375` (NO-GO vs `1.55 bpw`; real EXL3 `2.9 bpw` ceiling `1.22×` theoretical) |
| `TCQ8` linear | End-to-end (`+FWHT-128`) vs real EXL3 & quality | Beats real EXL3 kernel AND `cos >= 0.99` / PPL drift `< 0.5%` (measured `0.33×–0.83×` slower e2e, `cos=0.947–0.953` → NO-GO as drop-in) |
