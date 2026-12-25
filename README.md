# `xeno-serve-bench`

[![CI](https://github.com/bahira/xeno-serve-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/xeno-serve-bench/actions/workflows/ci.yml)
[![CUDA Compile](https://github.com/bahira/xeno-serve-bench/actions/workflows/cuda-compile.yml/badge.svg)](https://github.com/bahira/xeno-serve-bench/actions/workflows/cuda-compile.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0d5c54.svg)](LICENSE)

> **VRAM-guarded (`< 256 MiB`) single-layer GEMV (`BF16` / `XBT1` / `TCQ8` + real EXL3 decode-row baseline) & `XPv4` attention micro-benchmark + technical paper + `TP=2` streaming serving bridge spec for NVIDIA DGX Spark (`GB10 sm_121`).**

Answers a concrete engineering question *before* building or patching a live `TP=2` serving backend (e.g., `:8888` running at `~96%` VRAM):
1. **Where does `TCQ8 (2.66× / 432.9 eff-GB/s)` come from?** Clean-room lineage from `xeno-arch` (`xeno_soma_quant.c` → `B5 TCQ8-AVX512-Direct`) through `xeno-osfs` (`XVM v6` `94d49a8`, vectorized CUDA `4dcaf96`, GB10 `b38b0cc`).
2. **Does it actually pay off against the serving baseline?** Evaluates `TCQ8` (`2.375 bpp`, lossy `cos ≈ 0.947–0.953`) against `16.0 bpp` BF16 (`6.737×` BW ceiling), `2.90 bpw` Mode C `TP=2` (`1.221×` ceiling), and `1.55 bpw` One-Spark (`0.653×` — **byte regression**), plus `XBT1` bit-exact, real EXL3 decode-row GEMV (`cuda/exl3_decode_bench.cu`, TensorFold/ExLlamaV3 math, `mul1` codebook), and `XPv4` chunk-AABB attention (peaked vs uniform adversarial control). **Measured against real DeepSeek-V4.1 layer-0 EXL3 weights (`results/gb10_real_layers_receipt.json`), `TCQ8` is `0.33×–0.83×` of EXL3 e2e on all 9 tested layers (`cos < 0.99`) → `NO-GO` as a drop-in replacement for EXL3.**

---

## Architecture & Provenance Flow

```mermaid
flowchart LR
    A["xeno-arch<br/>xeno_soma_quant.c → B5 AVX-512F<br/>(2.375 bpp TCQ8, Had128+NF3)"] --> B["xeno-osfs<br/>XVM v6 (94d49a8) + CUDA (4dcaf96)<br/>GB10 432.9 eff-GB/s (2.66× BF16)"]
    C["xeno<br/>XPv4 chunk-AABB (C=16, τ=m-18)<br/>XNT1 mode 3 (38.59 GB/s)"] --> D["xeno-serve-bench<br/>&lt;256 MiB VRAM dry-run"]
    B --> D
    D --> E["scripts/go_nogo_eval.py<br/>GO / CONDITIONAL / NO-GO"]
    E --> F["docs/BRIDGE_SPEC_TP2.md<br/>NCCL TP=2 + SSE bridge ABI"]
```

---

## Quick Start

### 1. Safe DGX Spark (`GB10`) Dry-Run (`≤ 256 MiB` VRAM, safe alongside `:8888`)

```bash
git clone https://github.com/bahira/xeno-serve-bench && cd xeno-serve-bench
bash scripts/run_gb10_dryrun.sh
```

Override guard/baseline or point to a real dumped BF16 layer:

```bash
MAX_VRAM_MIB=256 HEADROOM_MIB=128 BASELINE_BPW=2.9 bash scripts/run_gb10_dryrun.sh
# Or directly on a real layer dump:
/tmp/serve_layer_bench --json --bf16-file /path/to/layer_bf16.bin --shape 4096x4096 --max-vram-mib 256
```

### 2. Local CPU Reference (`AVX2-FMA` + portable `scalar`)

```bash
gcc -std=c99 -O3 -mavx2 -mfma -DNDEBUG -Wall -Wextra -Werror src/serve_bench_cpu.c -lm -o /tmp/serve_bench_cpu_avx2
gcc -std=c99 -O3 -DXSB_SCALAR_ONLY -DNDEBUG -Wall -Wextra -Werror src/serve_bench_cpu.c -lm -o /tmp/serve_bench_cpu_scalar
/tmp/serve_bench_cpu_avx2 --json > results/cpu_avx2.json
python3 scripts/go_nogo_eval.py results/cpu_avx2.json --baseline-bpw 2.9
```

---

## Measured Results

### Local CPU (`src/serve_bench_cpu.c`, `AVX2-FMA`, [`results/cpu_avx2_sample.json`](results/cpu_avx2_sample.json))

| Test | Shape / `T` | Baseline | `XBT1` (`12.01 bpp`) | `TCQ8` (`2.375 bpp`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| GEMV | `1024×1024` | `1.6318 ms` | `2.0983 ms` (`0.78×`, `err=1.19e-07`) | `0.8733 ms` pure / `0.9756 ms` e2e (`1.87×` / `1.67×`) | `cos=0.9463`, `rel_l2=0.3234` |
| GEMV | `4096×4096` | `27.1421 ms` | `36.3138 ms` (`0.75×`, `err=9.54e-07`) | `16.1053 ms` pure / `15.9785 ms` e2e (`1.69×` / `1.70×`) | `cos=0.9500`, `rel_l2=0.3122` |
| `XPv4` Attn | `T=4096` peaked | `0.2497 ms` | — | `0.0157 ms` (**`15.93×`**) | `99.61%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=16384` peaked | `1.7432 ms` | — | `0.0552 ms` (**`31.56×`**) | `99.90%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=65536` peaked | `7.3173 ms` | — | `0.3224 ms` (**`22.69×`**) | `99.98%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=65536` uniform | `7.3880 ms` | — | `8.0890 ms` (`0.91×`) | `0.00%` pruned, `max_err=3.91e-08` (negative control) |

### Live Co-Resident DGX Spark `GB10 sm_121` Dry-Run ([`results/gb10_dryrun_sample.json`](results/gb10_dryrun_sample.json))

Measured on `NVIDIA GB10` (`sm_121`, CUDA `13.0.88`, `free_mib=4740.9/124608.0`, `max_vram_mib=256`, `headroom_mib=128`, `reps=3`, synthetic Gaussian weights, co-resident at `96%` GPU utilization). A second co-resident receipt ([`results/gb10_dryrun_reps10.json`](results/gb10_dryrun_reps10.json), `reps=10`, `free_mib=4599.9/124608.0`) reproduces the same qualitative split: `XBT1` `0.80×`/`2.06×`/`1.57×`/`1.17×`, `TCQ8` e2e `0.50×`/`1.41×`/`1.84×`/`1.96×` on `1024²`/`4096²`/`4096×11008`/`8192²`, and `XPv4` peaked `10.85×`/`9.32×`/`12.40×`/`11.10×` (`0.34×–0.45×` uniform, `max_err = 0.00e+00`).

| Test | Shape / `T` | `BF16` (`16.0 bpp`) | `XBT1` (`12.01 bpp`) | `TCQ8` (`2.375 bpp`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| GEMV | `1024×1024` | `0.0096 ms` (`219.2 GB/s`) | `0.0097 ms` (`0.99×`, `err=3.87e-07`) | `0.0108 ms` / `0.0142 ms` (`0.88×` / `0.67×`) | `cos=0.9463` |
| GEMV | `4096×4096` | `0.1352 ms` (`248.1 GB/s`) | `0.0721 ms` (`1.88×`, `err=1.31e-06`) | `0.0792 ms` / `0.0819 ms` (`1.71×` / `1.65×`) | `cos=0.9500` |
| GEMV | `4096×11008` | `0.3985 ms` (`226.3 GB/s`) | `0.2555 ms` (`1.56×`, `err=3.34e-06`) | `0.2057 ms` / `0.2069 ms` (`1.94×` / `1.93×`) | `cos=0.9502` |
| GEMV | `8192×8192` | `0.5820 ms` (`230.6 GB/s`) | `0.4026 ms` (`1.45×`, `err=2.86e-06`) | `0.2917 ms` / `0.2948 ms` (`2.00×` / `1.97×`) | `cos=0.9502` |
| `XPv4` Attn | `T=4096` peaked | `1.2402 ms` | — | `0.1072 ms` (**`11.57×`**) | `99.61%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=32768` peaked | `8.6998 ms` | — | `0.7860 ms` (**`11.07×`**) | `99.95%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=131072` peaked | `52.8079 ms` | — | `3.9404 ms` (**`13.40×`**) | `99.99%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=262144` peaked | `210.2911 ms` | — | `21.4339 ms` (**`9.81×`**) | `99.99%` pruned, `max_err=0.00e+00` |
| `XPv4` Attn | `T=262144` uniform | `210.7753 ms` | — | `637.9353 ms` (`0.33×`) | `0.00%` pruned, `max_err=0.00e+00` (control) |

### Real EXL3 Layer-0 Shootout on DGX Spark `GB10 sm_121` ([`results/gb10_real_layers_receipt.json`](results/gb10_real_layers_receipt.json))

Real `DeepSeek-V4.1-Flash-EXL3` layer-0 weights (`~2.9 bpw`, `mul1` codebook, `suh`/`svh` + Hadamard-128), `max_vram_mib=256`, `headroom_mib=128`, batched `reps=100` × 3 trials (median), co-resident at `96%` GPU occupancy:

| Layer (`K×N` / `R×C`) | `EXL3` lin / e2e | `BF16` | `XBT1` | `TCQ8` pure / e2e | `EXL3` / `TCQ8` | `EXL3 ref cos` | `TCQ8 cos` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layers.0.attn.wq_a` (`K=5120, N=1280`, 6b) | `16.3 / 20.4 µs` (`642 GB/s`) | `16.7 µs` | `22.9 µs` | `34.8 / 38.9 µs` | `0.52×` | `0.999999` | `0.9473` |
| `layers.0.attn.wkv` (`K=5120, N=512`, 6b) | `12.3 / 16.3 µs` (`321 GB/s`) | `10.5 µs` | `19.1 µs` | `18.5 / 22.5 µs` | `0.72×` | `0.999999` | `0.9513` |
| `layers.0.attn.wq_b` (`K=1280, N=32768`, 5b) | `86.7 / 90.8 µs` (`923 GB/s`) | `358.0 µs` | `307.7 µs` | `192.1 / 194.5 µs` | `0.47×` | `0.999999` | `0.9469` |
| `layers.0.attn.wo_a.slice.0` (`K=4096, N=1024`, 5b) | `13.5 / 17.9 µs` (`469 GB/s`) | `12.5 µs` | `18.6 µs` | `24.6 / 28.7 µs` | `0.62×` | `0.999999` | `0.9488` |
| `layers.0.attn.wo_b` (`K=8192, N=5120`, 5b) | `180.1 / 186.6 µs` (`449 GB/s`) | `776.8 µs` | `595.0 µs` | `384.9 / 361.5 µs` | `0.52×` | `0.999999` | `0.9512` |
| `layers.0.ffn.experts.0.w1` (`K=5120, N=2304`, 3b) | `18.4 / 46.0 µs` (`513 GB/s`) | `49.0 µs` | `63.5 µs` | `134.9 / 137.8 µs` | `0.33×` | `0.999999` | `0.9486` |
| `layers.0.ffn.experts.0.w2` (`K=2304, N=5120`, 3b) | `47.4 / 50.9 µs` (`463 GB/s`) | `42.4 µs` | `41.4 µs` | `60.3 / 61.5 µs` | `0.83×` | `0.999999` | `0.9491` |
| `layers.0.ffn.shared_experts.w1` (`K=5120, N=2304`, 5b) | `18.4 / 22.5 µs` (`1049 GB/s`) | `39.8 µs` | `39.2 µs` | `63.6 / 68.0 µs` | `0.33×` | `0.999999` | `0.9528` |
| `layers.0.ffn.shared_experts.w2` (`K=2304, N=5120`, 5b) | `23.3 / 27.3 µs` (`864 GB/s`) | `40.5 µs` | `41.7 µs` | `57.4 / 61.4 µs` | `0.44×` | `0.999999` | `0.9517` |

Key measured takeaway: the real EXL3 decode-row kernel runs at **`321–1049 eff-GB/s`** (e2e, BF16-byte equivalent) and matches the dequantized BF16 reference at **`cos = 0.9999986–0.9999989`**. `TCQ8` (`2.375 bpp`, `19 B / 64 w`) is **slower than EXL3 on every tested layer** (`EXL3/TCQ8 = 0.33×–0.83×`, i.e. `TCQ8` is `1.2×–3.0×` slower e2e) despite its `1.27×–2.54×` byte-ratio ceiling, because EXL3 already uses tensor-core `mma.m16n8k16` with `mul1` codebook + Hadamard-128 and keeps weight bandwidth near LPDDR5X practical peak. `TCQ8` still beats naive BF16 GEMV on the large layers (`1.84×` on `wq_b`, `2.15×` on `wo_b`), but it does **not** beat real EXL3.

### Archived DGX Spark `GB10 sm_121` Baseline (source: [`xeno-osfs` `b38b0cc`](https://github.com/bahira/xeno-osfs))

- `1024²`: BF16 `340.1 GB/s` | XBT1 `208.2 eff-GB/s` (`0.61×`, `err 5.96e-08`) | TCQ8 `204.4 eff-GB/s` (`0.60×`, `cos 0.9501`)
- `4096²`: XBT1 `199.8 eff-GB/s` (**`1.26×`**) | TCQ8 `425.8 eff-GB/s` (**`2.68×`**, `cos 0.9482`)
- `8192²`: XBT1 `209.4 eff-GB/s` (**`1.29×`**) | TCQ8 `432.9 eff-GB/s` (**`2.66×`**, `cos 0.9466`)

---

## Go/No-Go Summary (`baseline = 2.90 bpw` Mode C `TP=2`)

| Candidate | BW Ceiling vs `2.90 bpw` | BW Ceiling vs `1.55 bpw` | Recommendation |
| :--- | ---: | ---: | :--- |
| **`XPv4` Attention** | Exact (KV-bound) | Exact (KV-bound) | **GO** at `T ≥ 16K` (exact `τ=m-18`, safe uniform fallback) |
| **`XBT1` (`12.01 bpp`)** | n/a (BF16 only) | n/a (BF16 only) | **GO** only for unquantized BF16 layers (`lm_head`, routers, `≥ 4096²`) |
| **`TCQ8` (`2.375 bpp`)** | **`1.221×`** | **`0.653×`** | **CONDITIONAL** vs naive BF16 GEMV (`≥ 4096²`); **NO-GO** vs real EXL3 `2.90 bpw` (`0.33×–0.83×` slower e2e on 9 real layers); **NO-GO** vs `1.55 bpw` |

---

## Documents

- **[`PAPER.md`](PAPER.md)** — Full technical paper: provenance, analytical falsification model, CPU results, GB10 baseline, real EXL3 layer results, honest limits.
- **[`docs/BRIDGE_SPEC_TP2.md`](docs/BRIDGE_SPEC_TP2.md)** — C/CUDA ABI & memory overhead for chaining `XNT1`/`XBT1`/`TCQ8`/`XPv4` + `NCCL` `TP=2`; implemented C99 reference in [`include/xeno_tp2_bridge.h`](include/xeno_tp2_bridge.h) + [`src/serve_bridge_manifest.c`](src/serve_bridge_manifest.c).
- **[`docs/index.html`](docs/index.html)** — Zero-CDN Swiss Monograph landing page.

## License

Released under the **[MIT License](LICENSE)** · Part of [`bahira/xeno`](https://github.com/bahira/xeno).
