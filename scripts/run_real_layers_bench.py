#!/usr/bin/env python3
"""Run the real-layer GB10 EXL3 vs BF16/XBT1/TCQ8 benchmark suite.

Extracts real EXL3 quantized layers from a sharded safetensors checkpoint
(using `scripts/exl3_dequant.py`), builds the raw EXL3LYR1 bundles and BF16
references, then runs `exl3_decode_bench` (real TensorFold EXL3 decode-row
kernel) and `serve_layer_bench` (BF16/XBT1/TCQ8 shootout) with a strict
`< 256 MiB` VRAM guard and `128 MiB` headroom, taking the median of 3 trials
to filter co-resident GPU scheduling spikes.

Requires compiled binaries at `/tmp/exl3_decode_bench` and
`/tmp/serve_layer_bench` (or paths passed via `--exl3-bin` / `--gemv-bin`).
"""
from __future__ import annotations

import argparse
import datetime
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEQUANT = ROOT / "scripts" / "exl3_dequant.py"

LAYERS = [
    ("layers.0.attn.wq_a", "1280x5120", "wq_a_1280x5120", 6),
    ("layers.0.attn.wkv", "512x5120", "wkv_512x5120", 6),
    ("layers.0.attn.wq_b", "32768x1280", "wq_b_32768x1280", 5),
    ("layers.0.attn.wo_a.slice.0", "1024x4096", "wo_a0_1024x4096", 5),
    ("layers.0.attn.wo_b", "5120x8192", "wo_b_5120x8192", 5),
    ("layers.0.ffn.experts.0.w1", "2304x5120", "expert0_w1_2304x5120", 3),
    ("layers.0.ffn.experts.0.w2", "5120x2304", "expert0_w2_5120x2304", 3),
    ("layers.0.ffn.shared_experts.w1", "2304x5120", "shared_w1_2304x5120", 5),
    ("layers.0.ffn.shared_experts.w2", "5120x2304", "shared_w2_5120x2304", 5),
]


def ensure_layer(model_dir: Path, group: str, base: str, cache_dir: Path) -> tuple[Path, Path]:
    exl3_path = cache_dir / f"{base}.exl3"
    bf16_path = cache_dir / f"{base}_bf16.bin"
    if not exl3_path.exists() or not bf16_path.exists():
        subprocess.check_call(
            [
                sys.executable,
                str(DEQUANT),
                "--model-dir",
                str(model_dir),
                "--group",
                group,
                "--exl3-bin",
                str(exl3_path),
                "--out",
                str(bf16_path),
            ]
        )
    return exl3_path, bf16_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to an EXL3 sharded safetensors checkpoint directory (model.safetensors.index.json + shards)",
    )
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/real_layers"))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "gb10_real_layers_receipt.json")
    ap.add_argument("--exl3-bin", type=Path, default=Path("/tmp/exl3_decode_bench"))
    ap.add_argument("--gemv-bin", type=Path, default=Path("/tmp/serve_layer_bench"))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--max-vram-mib", type=int, default=256)
    ap.add_argument("--headroom-mib", type=int, default=128)
    args = ap.parse_args(argv)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "backend": "cuda_real_layers",
        "gpu": "NVIDIA GB10",
        "sm": "sm_121",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "DeepSeek-V4.1-Flash-EXL3 (layer 0, real weights)",
        "max_vram_mib": args.max_vram_mib,
        "headroom_mib": args.headroom_mib,
        "baseline_bpw": 2.9,
        "reps": args.reps,
        "trials": args.trials,
        "per_rep_median": False,
        "aggregation": "batched reps inside each binary x median across trials",
        "layers": [],
    }

    for group, shape, base, bits in LAYERS:
        exl3_path, bf16_path = ensure_layer(args.model_dir, group, base, args.cache_dir)
        exl3_runs = []
        gemv_runs = []
        for _ in range(args.trials):
            exl3_out = subprocess.check_output(
                [
                    str(args.exl3_bin),
                    "--exl3-file",
                    str(exl3_path),
                    "--ref-bf16-file",
                    str(bf16_path),
                    "--json",
                    "--reps",
                    str(args.reps),
                    "--max-vram-mib",
                    str(args.max_vram_mib),
                    "--headroom-mib",
                    str(args.headroom_mib),
                ],
                text=True,
            )
            exl3_runs.append(json.loads(exl3_out))
            gemv_out = subprocess.check_output(
                [
                    str(args.gemv_bin),
                    "--json",
                    "--bf16-file",
                    str(bf16_path),
                    "--shape",
                    shape,
                    "--seq",
                    "4096",
                    "--max-vram-mib",
                    str(args.max_vram_mib),
                    "--headroom-mib",
                    str(args.headroom_mib),
                    "--baseline-bpw",
                    "2.9",
                    "--reps",
                    str(args.reps),
                    "--skip-attn",
                ],
                text=True,
            )
            gemv_runs.append(json.loads(gemv_out)["gemv"][0])

        exl3_med = {
            "ms_linear": statistics.median(float(r["ms_linear"]) for r in exl3_runs),
            "ms_e2e": statistics.median(float(r["ms_e2e"]) for r in exl3_runs),
            "eff_gbs_linear": statistics.median(float(r["eff_gbs_linear"]) for r in exl3_runs),
            "eff_gbs_e2e": statistics.median(float(r["eff_gbs_e2e"]) for r in exl3_runs),
        }
        exl3_trials = [
            {
                "ms_linear": r["ms_linear"],
                "ms_e2e": r["ms_e2e"],
                "ref_cos": r.get("ref_cos"),
                "ref_rel_l2": r.get("ref_rel_l2"),
            }
            for r in exl3_runs
        ]
        gemv_med = {
            "bf16_ms": statistics.median(float(r["bf16"]["ms"]) for r in gemv_runs),
            "xbt1_ms": statistics.median(float(r["xbt1"]["ms"]) for r in gemv_runs),
            "tcq8_ms_pure": statistics.median(float(r["tcq8"]["ms_pure"]) for r in gemv_runs),
            "tcq8_ms_e2e": statistics.median(float(r["tcq8"]["ms_e2e"]) for r in gemv_runs),
            "tcq8_cos": statistics.median(float(r["tcq8"]["cos"]) for r in gemv_runs),
            "tcq8_rel_l2": statistics.median(float(r["tcq8"]["rel_l2"]) for r in gemv_runs),
            "tcq8_max_err": statistics.median(float(r["tcq8"]["max_err"]) for r in gemv_runs),
            "xbt1_max_err": statistics.median(float(r["xbt1"]["max_err"]) for r in gemv_runs),
        }
        exl3_first = exl3_runs[0]
        receipt["layers"].append(
            {
                "group": group,
                "gemv_shape": shape,
                "exl3_k": exl3_first["rows"],
                "exl3_n": exl3_first["cols"],
                "exl3_bits": bits,
                "exl3": {
                    "plan": exl3_first["plan"],
                    "trellis_bytes": exl3_first["trellis_bytes"],
                    "bpp": exl3_first["bpp"],
                    "ref_cos": exl3_first.get("ref_cos"),
                    "ref_rel_l2": exl3_first.get("ref_rel_l2"),
                    "ref_max_err": exl3_first.get("ref_max_err"),
                    "median": exl3_med,
                    "trials": exl3_trials,
                },
                "gemv": {
                    "median": gemv_med,
                    "trials": [
                        {
                            "bf16_ms": r["bf16"]["ms"],
                            "xbt1_ms": r["xbt1"]["ms"],
                            "tcq8_ms_pure": r["tcq8"]["ms_pure"],
                            "tcq8_ms_e2e": r["tcq8"]["ms_e2e"],
                        }
                        for r in gemv_runs
                    ],
                },
            }
        )
        ex = exl3_med["ms_e2e"]
        tcq = gemv_med["tcq8_ms_e2e"]
        print(
            f"{group:<32} {shape:>10} {bits}b | EXL3 e2e {ex*1000:6.1f}us "
            f"({exl3_med['eff_gbs_e2e']:6.1f} GB/s) | BF16 {gemv_med['bf16_ms']*1000:6.1f}us | "
            f"TCQ8 e2e {tcq*1000:6.1f}us | EXL3/TCQ8 {ex/tcq:.2f}x | cos {gemv_med['tcq8_cos']:.4f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({len(receipt['layers'])} layers, {args.trials} trials each)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
