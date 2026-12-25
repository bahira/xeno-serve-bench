from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "serve_bench_cpu.c"
BRIDGE_SRC = ROOT / "src" / "serve_bridge_manifest.c"
BRIDGE_INC = ROOT / "include"
DEQUANT = ROOT / "scripts" / "exl3_dequant.py"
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


def test_exl3_dequant_synthetic_tile() -> None:
    """Validate the numpy EXL3 dequantizer on a synthetic mul1 tile (no external fixture)."""
    np = pytest.importorskip("numpy")
    sys.path.insert(0, str(ROOT / "scripts"))
    import exl3_dequant as ex

    # 1 tile (16x16), 3-bit mul1 -> halves=6, words=48
    rng = np.random.default_rng(1234)
    tr = rng.integers(-32768, 32768, size=(1, 1, 48), dtype=np.int16)
    wq = ex.unpack_wq(tr, 6, "mul1")
    assert wq.shape == (16, 16) and wq.dtype == np.float16
    assert np.all(np.isfinite(wq.astype(np.float32)))
    assert np.max(np.abs(wq.astype(np.float32))) < 64.0

    # FWHT-128 orthogonality check on a 128x128 block
    probe = rng.standard_normal((128, 128)).astype(np.float32)
    back = ex.fwht128_blocks(ex.fwht128_blocks(probe, axis=0), axis=0)
    assert float(np.max(np.abs(back - probe))) < 1e-4


def test_exl3_oracle_roundtrip() -> None:
    """Validate the numpy EXL3 dequantizer against an exl3_oracle.bin via XENO_EXL3_ORACLE."""
    oracle_env = os.environ.get("XENO_EXL3_ORACLE")
    if not oracle_env or not Path(oracle_env).exists():
        pytest.skip("set XENO_EXL3_ORACLE to exl3_oracle.bin to run this test")
    pytest.importorskip("numpy")
    out = subprocess.check_output(
        [sys.executable, str(DEQUANT), "--verify-oracle", oracle_env],
        text=True,
    )
    assert "162 tiles bit-exact" in out
    assert "384 values bit-exact" in out
    assert "W_q bit-exact" in out


def test_bridge_manifest_shard_and_aabb(tmp_path: Path) -> None:
    """Compile and exercise the C99 TP=2 bridge shard planner and XPv4 AABB sidecar."""
    harness = tmp_path / "bridge_test.c"
    harness.write_text(
        r'''
#include "xeno_tp2_bridge.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    xtb_shard_plan_t p;
    assert(xtb_plan_shard(32768, 1280, 2, 0, XTB_SPLIT_OUTPUT_COL, &p) == 0);
    assert(p.rows_local == 16384 && p.cols_local == 1280 && p.row_offset == 0 && p.allreduce == 0);
    assert(xtb_plan_shard(32768, 1280, 2, 1, XTB_SPLIT_OUTPUT_COL, &p) == 0);
    assert(p.row_offset == 16384 && p.elem_offset == (size_t)16384 * 1280);
    assert(xtb_plan_shard(5120, 8192, 2, 1, XTB_SPLIT_INPUT_ROW, &p) == 0);
    assert(p.cols_local == 4096 && p.col_offset == 4096 && p.allreduce == 1);
    assert(xtb_plan_shard(5120, 512, 2, 0, XTB_SPLIT_OUTPUT_COL, &p) == 0);
    assert(xtb_plan_shard(3, 128, 2, 0, XTB_SPLIT_OUTPUT_COL, &p) != 0);

    const char *manifest =
        "# name\tkind\trows\tcols\taxis\tpath\n"
        "layers.0.attn.wq_b\texl3\t32768\t1280\t0\tshard0.bin\n"
        "layers.0.attn.wo_b\texl3\t5120\t8192\t1\tshard0.bin\n";
    assert(xtb_manifest_find_shard(manifest, "layers.0.attn.wq_b", 2, 1, &p) == 0);
    assert(p.rows_local == 16384 && p.row_offset == 16384);
    assert(xtb_manifest_find_shard(manifest, "layers.0.attn.wo_b", 2, 0, &p) == 0);
    assert(p.cols_local == 4096 && p.allreduce == 1);
    assert(xtb_manifest_find_shard(manifest, "missing", 2, 0, &p) != 0);

    /* AABB sidecar: 2 chunks, D=128; chunk 0 constant fp16 0x3C00 (=1.0), chunk 1 constant 0x4000 (=2.0) */
    xtb_kv_aabb_t aabb;
    assert(xtb_kv_aabb_init(&aabb, 128, 2) == 0);
    uint16_t k0[16 * 128], k1[16 * 128];
    for (int i = 0; i < 16 * 128; ++i) { k0[i] = 0x3C00u; k1[i] = 0x4000u; }
    assert(xtb_kv_aabb_update(&aabb, 0, k0) == 0);
    assert(xtb_kv_aabb_update(&aabb, 1, k1) == 0);
    float q[128];
    for (int i = 0; i < 128; ++i) q[i] = 1.0f / 128.0f;
    float ub0 = 0.0f, ub1 = 0.0f;
    assert(xtb_kv_aabb_upper_bound(&aabb, 0, q, &ub0) == 0);
    assert(xtb_kv_aabb_upper_bound(&aabb, 1, q, &ub1) == 0);
    assert(fabsf(ub0 - 1.0f) < 1e-4f);
    assert(fabsf(ub1 - 2.0f) < 1e-4f);
    uint8_t flags[2];
    int pruned = xtb_kv_aabb_prune_chunks(&aabb, q, 1.5f, flags, 2);
    assert(pruned == 1 && flags[0] == 1 && flags[1] == 0);
    xtb_kv_aabb_free(&aabb);
    printf("BRIDGE_OK\n");
    return 0;
}
''',
        encoding="utf-8",
    )
    binary = tmp_path / "bridge_test"
    res = subprocess.run(
        ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(BRIDGE_INC), str(BRIDGE_SRC), str(harness), "-lm", "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    out = subprocess.check_output([str(binary)], text=True)
    assert "BRIDGE_OK" in out
