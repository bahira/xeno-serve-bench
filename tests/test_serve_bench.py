from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "serve_bench_cpu.c"
EVAL = ROOT / "scripts" / "go_nogo_eval.py"


def _compile(tmp_path: Path, name: str, extra_flags: list[str]) -> Path:
    out = tmp_path / name
    cmd = [
        "gcc",
        "-std=c99",
        "-O3",
        "-DNDEBUG",
        "-Wall",
        "-Wextra",
        "-Werror",
        *extra_flags,
        str(SRC),
        "-lm",
        "-o",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Compile failed ({name}):\n{res.stderr}"
    return out


def _run_bench(binary: Path) -> dict:
    res = subprocess.run(
        [
            str(binary),
            "--json",
            "--reps",
            "2",
            "--shape",
            "512x512",
            "--shape",
            "1024x1024",
            "--seq",
            "4096",
            "--seq",
            "16384",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Run failed ({binary.name}):\n{res.stderr}\n{res.stdout}"
    data = json.loads(res.stdout)
    assert data["pass"] is True
    return data


def test_dual_avx2_and_scalar_parity(tmp_path: Path) -> None:
    is_x86 = platform.machine().lower() in ("x86_64", "amd64")
    bin_scalar = _compile(tmp_path, "bench_scalar", ["-DXSB_SCALAR_ONLY"])
    d_scalar = _run_bench(bin_scalar)
    assert d_scalar["isa"] == "scalar"
    assert len(d_scalar["gemv"]) == 2
    assert len(d_scalar["attention"]) == 4

    if is_x86:
        bin_avx2 = _compile(tmp_path, "bench_avx2", ["-mavx2", "-mfma"])
        d_avx2 = _run_bench(bin_avx2)
        assert d_avx2["isa"] == "avx2-fma"
        assert len(d_avx2["gemv"]) == 2
        assert len(d_avx2["attention"]) == 4
        for ga, gs in zip(d_avx2["gemv"], d_scalar["gemv"]):
            assert ga["rows"] == gs["rows"] and ga["cols"] == gs["cols"]
            assert abs(ga["tcq8"]["bpp"] - 2.375) < 1e-6
            assert abs(ga["tcq8"]["cos"] - gs["tcq8"]["cos"]) < 1e-5

    for g in d_scalar["gemv"]:
        assert g["xbt1"]["max_err"] < 1e-5
        assert abs(g["tcq8"]["bpp"] - 2.375) < 1e-6

    for a in d_scalar["attention"]:
        assert a["max_err"] < 1e-5
        if a["mode"] == "peaked":
            assert a["chunks_pruned_pct"] > 95.0
            assert a["speedup"] > 1.5
        else:
            assert a["chunks_pruned_pct"] == 0.0


def test_go_nogo_evaluator_baselines(tmp_path: Path) -> None:
    receipt = tmp_path / "sample.json"
    sample = {
        "backend": "cuda",
        "baseline_bpw": 2.9,
        "gemv": [
            {
                "rows": 1024,
                "cols": 1024,
                "status": "OK",
                "bf16": {"bpp": 16.0, "ms": 0.006, "eff_gbs": 340.1},
                "xbt1": {"bpp": 12.01, "ms": 0.010, "eff_gbs": 208.2, "speedup_vs_bf16": 0.61, "cos": 1.0, "rel_l2": 1e-8, "max_err": 5.96e-8},
                "tcq8": {"bpp": 2.375, "ms_pure": 0.010, "ms_e2e": 0.011, "speedup_vs_bf16": 0.60, "speedup_e2e_vs_bf16": 0.55, "cos": 0.9501},
            },
            {
                "rows": 8192,
                "cols": 8192,
                "status": "OK",
                "bf16": {"bpp": 16.0, "ms": 0.824, "eff_gbs": 162.8},
                "xbt1": {"bpp": 12.01, "ms": 0.641, "eff_gbs": 209.4, "speedup_vs_bf16": 1.29, "cos": 1.0, "rel_l2": 1e-8, "max_err": 2.38e-7},
                "tcq8": {"bpp": 2.375, "ms_pure": 0.310, "ms_e2e": 0.316, "speedup_vs_bf16": 2.66, "speedup_e2e_vs_bf16": 2.61, "cos": 0.9466},
            },
        ],
        "attention": [
            {"T": 32768, "mode": "peaked", "status": "OK", "speedup": 12.4, "chunks_pruned_pct": 99.8, "max_err": 1e-4},
            {"T": 32768, "mode": "uniform", "status": "OK", "speedup": 0.92, "chunks_pruned_pct": 0.0, "max_err": 1e-4},
        ],
    }
    receipt.write_text(json.dumps(sample), encoding="utf-8")

    # 2.9 bpw baseline (Mode C TP=2)
    r29 = json.loads(subprocess.check_output([sys.executable, str(EVAL), str(receipt), "--baseline-bpw", "2.9", "--json"], text=True))
    assert r29["tcq8_bw_ceiling"]["vs_2_9_exl3"] == 1.221
    assert r29["gemv_verdicts"][0]["tcq8"].startswith("NO-GO")
    assert r29["gemv_verdicts"][1]["xbt1"].startswith("GO")
    assert r29["gemv_verdicts"][1]["tcq8"].startswith("CONDITIONAL")
    assert r29["attention_verdicts"][0]["verdict"].startswith("GO")

    # 1.55 bpw baseline (One-Spark) -> byte regression NO-GO
    r155 = json.loads(subprocess.check_output([sys.executable, str(EVAL), str(receipt), "--baseline-bpw", "1.55", "--json"], text=True))
    assert r155["tcq8_bw_ceiling"]["vs_1_55_exl3"] == 0.653
    assert "byte regression" in r155["gemv_verdicts"][1]["tcq8"]

    # 16.0 bpw baseline (BF16) -> 6.737x BW ceiling
    r16 = json.loads(subprocess.check_output([sys.executable, str(EVAL), str(receipt), "--baseline-bpw", "16.0", "--json"], text=True))
    assert r16["tcq8_bw_ceiling"]["vs_16_0_bf16"] == 6.737
