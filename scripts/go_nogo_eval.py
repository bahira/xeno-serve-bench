#!/usr/bin/env python3
"""Analytical Go/No-Go evaluator for xeno-serve-bench JSON receipts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def eval_receipt(data: dict, baseline_bpw: float | None = None) -> dict:
    bpw = float(baseline_bpw if baseline_bpw is not None else data.get("baseline_bpw", 2.9))
    tcq8_bpp = 2.375
    tcq8_bw_ceil = bpw / tcq8_bpp
    gemv_verdicts = []
    attn_verdicts = []

    for g in data.get("gemv", []):
        shape = f"{g['rows']}x{g['cols']}"
        if g.get("status") != "OK":
            gemv_verdicts.append({
                "shape": shape,
                "status": g.get("status", "UNKNOWN"),
                "xbt1": "SKIP",
                "tcq8": "SKIP",
                "tcq8_bw_ceiling_vs_baseline": round(tcq8_bw_ceil, 3),
            })
            continue

        xbt = g["xbt1"]
        tcq = g["tcq8"]
        xbt_max = float(xbt["max_err"])
        xbt_sp = float(xbt["speedup_vs_bf16"])
        if xbt_max >= 1e-5:
            xbt_v = "NO-GO (error >= 1e-5)"
        elif xbt_sp >= 1.15:
            xbt_v = "GO (bit-exact BF16 replacement)"
        else:
            xbt_v = "NO-GO (below 1.15x BF16 speedup on this backend/shape)"

        tcq_sp = float(tcq["speedup_vs_bf16"])
        tcq_sp_e2e = float(tcq.get("speedup_e2e_vs_bf16", tcq_sp))
        tcq_cos = float(tcq["cos"])
        if bpw < tcq8_bpp:
            tcq_v = f"NO-GO (byte regression: {tcq8_bpp:.3f} bpp > {bpw:.2f} bpw baseline)"
        elif tcq_sp < 1.0:
            tcq_v = f"NO-GO (L2-hot / slower than BF16: {tcq_sp:.2f}x)"
        elif tcq_cos < 0.99:
            tcq_v = (
                f"CONDITIONAL (speedup {tcq_sp:.2f}x / e2e {tcq_sp_e2e:.2f}x vs BF16, "
                f"ceil {tcq8_bw_ceil:.2f}x vs {bpw:.2f} bpw; cos={tcq_cos:.4f} < 0.99 — "
                "requires Hessian/GPTQ calibration)"
            )
        else:
            tcq_v = f"GO (ceil {tcq8_bw_ceil:.2f}x vs {bpw:.2f} bpw, cos={tcq_cos:.4f})"

        gemv_verdicts.append({
            "shape": shape,
            "status": "OK",
            "xbt1": xbt_v,
            "tcq8": tcq_v,
            "tcq8_bw_ceiling_vs_baseline": round(tcq8_bw_ceil, 3),
        })

    # Pair peaked and uniform attention entries by sequence length T
    by_t: dict[int, dict[str, dict]] = {}
    for a in data.get("attention", []):
        if a.get("status") != "OK":
            attn_verdicts.append({
                "T": a.get("T"),
                "verdict": f"SKIP ({a.get('status')})",
            })
            continue
        by_t.setdefault(int(a["T"]), {})[a["mode"]] = a

    for T in sorted(by_t):
        pair = by_t[T]
        pk = pair.get("peaked")
        un = pair.get("uniform")
        if not pk or not un:
            attn_verdicts.append({"T": T, "verdict": "INCOMPLETE (missing peaked or uniform control)"})
            continue
        pk_sp = float(pk["speedup"])
        pk_err = float(pk["max_err"])
        un_err = float(un["max_err"])
        if pk_err >= 5e-3 or un_err >= 5e-3:
            v = f"NO-GO (exactness violation: peaked={pk_err:.2e}, uniform={un_err:.2e})"
        elif T >= 16384 and pk_sp > 1.5:
            v = f"GO (long-ctx peaked {pk_sp:.2f}x, uniform fallback safe max_err={un_err:.2e})"
        elif pk_sp > 1.5:
            v = f"CONDITIONAL (short-ctx peaked {pk_sp:.2f}x; primary payoff at T>=16K)"
        else:
            v = f"NO-GO (peaked speedup {pk_sp:.2f}x <= 1.5x)"
        attn_verdicts.append({
            "T": T,
            "peaked_speedup": round(pk_sp, 3),
            "peaked_pruned_pct": pk.get("chunks_pruned_pct"),
            "uniform_max_err": un_err,
            "verdict": v,
        })

    real_layer_verdicts = []
    for layer in data.get("layers", []):
        if layer.get("exl3", {}).get("median") is None or layer.get("gemv", {}).get("median") is None:
            continue
        shape = layer.get("gemv_shape") or f"{layer.get('exl3_k')}x{layer.get('exl3_n')}"
        exl3_med = layer["exl3"]["median"]
        gemv_med = layer["gemv"]["median"]
        exl3_e2e_ms = float(exl3_med["ms_e2e"])
        tcq8_e2e_ms = float(gemv_med["tcq8_ms_e2e"])
        tcq8_cos = float(gemv_med["tcq8_cos"])
        exl3_bpp = float(layer["exl3"]["bpp"])
        ratio_exl3_over_tcq8 = exl3_e2e_ms / tcq8_e2e_ms if tcq8_e2e_ms > 0 else 0.0
        bw_ceil = exl3_bpp / tcq8_bpp
        if tcq8_cos < 0.99:
            verdict = (
                f"NO-GO vs real EXL3 ({ratio_exl3_over_tcq8:.2f}x slower e2e, "
                f"ceil {bw_ceil:.2f}x; cos={tcq8_cos:.4f} < 0.99)"
            )
        elif ratio_exl3_over_tcq8 < 1.0:
            verdict = (
                f"NO-GO vs real EXL3 ({ratio_exl3_over_tcq8:.2f}x slower e2e, "
                f"ceil {bw_ceil:.2f}x; cos={tcq8_cos:.4f})"
            )
        else:
            verdict = (
                f"CONDITIONAL (faster than real EXL3 {ratio_exl3_over_tcq8:.2f}x, "
                f"ceil {bw_ceil:.2f}x; cos={tcq8_cos:.4f})"
            )
        real_layer_verdicts.append({
            "group": layer.get("group"),
            "shape": shape,
            "exl3_bits": layer.get("exl3_bits"),
            "exl3_ms_e2e": round(exl3_e2e_ms, 4),
            "tcq8_ms_e2e": round(tcq8_e2e_ms, 4),
            "exl3_over_tcq8": round(ratio_exl3_over_tcq8, 3),
            "tcq8_bw_ceiling": round(bw_ceil, 3),
            "tcq8_cos": round(tcq8_cos, 6),
            "verdict": verdict,
        })

    result = {
        "backend": data.get("backend"),
        "baseline_bpw": bpw,
        "tcq8_bw_ceiling": {
            "vs_16_0_bf16": round(16.0 / tcq8_bpp, 3),
            "vs_2_9_exl3": round(2.9 / tcq8_bpp, 3),
            "vs_1_55_exl3": round(1.55 / tcq8_bpp, 3),
            "vs_selected": round(tcq8_bw_ceil, 3),
        },
        "gemv_verdicts": gemv_verdicts,
        "attention_verdicts": attn_verdicts,
    }
    if real_layer_verdicts:
        result["real_layer_verdicts"] = real_layer_verdicts
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate xeno-serve-bench JSON receipt")
    ap.add_argument("receipt", type=Path)
    ap.add_argument("--baseline-bpw", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    data = json.loads(args.receipt.read_text(encoding="utf-8"))
    report = eval_receipt(data, baseline_bpw=args.baseline_bpw)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"=== Go/No-Go Evaluation ({report['backend']}, baseline={report['baseline_bpw']:.2f} bpw) ===")
        c = report["tcq8_bw_ceiling"]
        print(
            f"TCQ8 (2.375 bpp) BW ceiling: vs 16.0 BF16 = {c['vs_16_0_bf16']}x | "
            f"vs 2.90 bpw = {c['vs_2_9_exl3']}x | vs 1.55 bpw = {c['vs_1_55_exl3']}x"
        )
        print("-- GEMV --")
        for v in report["gemv_verdicts"]:
            print(f"  {v['shape']:<10} | XBT1: {v['xbt1']} | TCQ8: {v['tcq8']}")
        print("-- XPv4 Attention --")
        for v in report["attention_verdicts"]:
            print(f"  T={v['T']:<7} | {v['verdict']}")
        if report.get("real_layer_verdicts"):
            print("-- Real EXL3 vs TCQ8 --")
            for v in report["real_layer_verdicts"]:
                print(
                    f"  {v['group']:<32} {v['shape']:<10} | "
                    f"EXL3 {v['exl3_ms_e2e']:.4f} ms | TCQ8 {v['tcq8_ms_e2e']:.4f} ms | {v['verdict']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
