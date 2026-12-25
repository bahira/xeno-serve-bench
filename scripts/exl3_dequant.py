#!/usr/bin/env python3
"""EXL3 (ExLlamaV3 trellis) -> BF16 reference dequantizer for single layers.

Implements the scalar specification (bitstream tile unpack, mul1/mcg/3inst
codebooks, 16x16 MMA tile placement, and normalized 128-point Sylvester
Hadamard rotations along K and N) using only numpy, reading only the byte
ranges of one tensor group from a sharded safetensors checkpoint.

Formula (from EXL3 / TensorFold docs):
    y = x @ W + bias
    W[K, N] = diag(suh) @ H_K @ W_q @ H_N @ diag(svh)

The exported raw BF16 file is row-major [N, K] (W^T), matching the
`serve_layer_bench --bf16-file` GEMV convention y[n] = sum_k W_bf16[n, k] * x[k].
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

INST3_MUL = 89226354
INST3_ADD = 64248484
MCG_MUL = 0xCBAC1FED
MUL1_MUL = 0x83DCD12D
MASK32 = 0x8FFF8FFF
FLIP32 = 0x3B603B60
MUL1_SCALE_BITS = 0x1EEE
MUL1_BIAS_BITS = 0xC931
HADAMARD_DIM = 128


def _fp16_from_bits(bits: int) -> np.float16:
    return np.frombuffer(struct.pack("<H", bits), dtype="<f2")[0]


def _codebook_lut(codebook: str, mul1_mul: int = MUL1_MUL) -> np.ndarray:
    """Map all 65536 16-bit states -> fp16 codebook values."""
    states = np.arange(65536, dtype=np.uint64)
    if codebook == "mul1":
        x = ((states * np.uint64(mul1_mul)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        byte_sum = (
            (x & 0xFF).astype(np.int64)
            + ((x >> 8) & 0xFF).astype(np.int64)
            + ((x >> 16) & 0xFF).astype(np.int64)
            + ((x >> 24) & 0xFF).astype(np.int64)
        )
        h = (1024 + byte_sum).astype(np.float64)
        scale = np.float64(_fp16_from_bits(MUL1_SCALE_BITS))
        bias = np.float64(_fp16_from_bits(MUL1_BIAS_BITS))
        return (h * scale + bias).astype(np.float16)
    if codebook == "mcg":
        x = ((states * np.uint64(MCG_MUL)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    elif codebook == "inst3":
        x = (
            (states * np.uint64(INST3_MUL) + np.uint64(INST3_ADD)) & np.uint64(0xFFFFFFFF)
        ).astype(np.uint32)
    else:
        raise ValueError(f"unknown EXL3 codebook: {codebook}")
    masked = ((x & np.uint32(MASK32)) ^ np.uint32(FLIP32)).astype(np.uint32)
    lo_bits = (masked & np.uint32(0xFFFF)).astype(np.uint16)
    hi_bits = (masked >> np.uint16(16)).astype(np.uint16)
    lo = lo_bits.view("<f2").astype(np.float64)
    hi = hi_bits.view("<f2").astype(np.float64)
    return (lo + hi).astype(np.float16)


def _stream_ends(halves: int) -> np.ndarray:
    p1 = np.arange(1, 257, dtype=np.int64)
    if halves % 2 == 0:
        return (p1 * halves) // 2
    return ((p1 * halves) - (p1 % 2)) // 2


def _placement_table() -> tuple[np.ndarray, np.ndarray]:
    p = np.arange(256, dtype=np.int64)
    lane = p // 8
    j = p % 8
    row = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    col = lane // 4 + 8 * (j >> 2)
    return row, col


def unpack_tile_states(trellis: np.ndarray, halves: int, chunk_tiles: int = 512) -> np.ndarray:
    """trellis int16 [TK, TN, 8*halves] -> states uint32 [TK, TN, 256]."""
    if trellis.dtype != np.int16:
        raise ValueError(f"trellis must be int16, got {trellis.dtype}")
    tk, tn, words = trellis.shape
    if words != 8 * halves:
        raise ValueError(f"tile words {words} != 8*halves ({8 * halves})")
    n_tiles = tk * tn
    flat = trellis.reshape(n_tiles, words)
    ring = 128 * halves
    ends = _stream_ends(halves)
    starts = (ends + ring - 16) % ring
    offsets = np.arange(16, dtype=np.int64)[None, :]
    bit_idx = (starts[:, None] + offsets) % ring  # (256, 16)
    wi = (bit_idx // 32).astype(np.int64)
    shift = (31 - (bit_idx % 32)).astype(np.uint32)
    weights = (np.uint32(1) << np.arange(15, -1, -1, dtype=np.uint32))[None, :]

    out = np.empty((n_tiles, 256), dtype=np.uint32)
    for s0 in range(0, n_tiles, chunk_tiles):
        s1 = min(n_tiles, s0 + chunk_tiles)
        chunk = flat[s0:s1]
        u16 = chunk.view(np.uint16)
        lo = u16[:, 0::2].astype(np.uint32)
        hi = u16[:, 1::2].astype(np.uint32)
        w32 = lo | (hi << np.uint32(16))  # (T, 4*halves)
        bits = (w32[:, wi] >> shift) & np.uint32(1)  # (T, 256, 16)
        out[s0:s1] = (bits * weights[None, :, :]).sum(axis=-1, dtype=np.uint32)
    return out.reshape(tk, tn, 256)


def unpack_wq(trellis: np.ndarray, halves: int, codebook: str, mul1_mul: int = MUL1_MUL) -> np.ndarray:
    """Return W_q as fp16 [K, N] in the rotated domain."""
    tk, tn, _ = trellis.shape
    k, n = tk * 16, tn * 16
    lut = _codebook_lut(codebook, mul1_mul=mul1_mul)
    states = unpack_tile_states(trellis, halves)  # (tk, tn, 256)
    row, col = _placement_table()
    vals = lut[states]  # (tk, tn, 256) fp16
    wq = np.empty((tk, tn, 16, 16), dtype=np.float16)
    # vals[tk, tn, p] -> wq[tk, tn, row[p], col[p]]
    wq[:, :, row, col] = vals.reshape(tk, tn, 256)
    return wq.transpose(0, 2, 1, 3).reshape(k, n)


def _fwht128_axis1(x: np.ndarray) -> None:
    """In-place unnormalized FWHT-128 along the last axis (must be a multiple of 128)."""
    if x.shape[-1] % 128 != 0:
        raise ValueError("last axis must be a multiple of 128")
    v = x.reshape(-1, 128)
    h = 1
    while h < 128:
        v = v.reshape(-1, 128 // (2 * h), 2, h)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        v = v.reshape(-1, 128)
        h <<= 1
    x[...] = v.reshape(x.shape)


def fwht128_blocks(x: np.ndarray, axis: int) -> np.ndarray:
    """Apply H_128 / sqrt(128) to 128-element blocks along `axis` (0 or 1) of 2-D array."""
    if axis == 0:
        return fwht128_blocks(x.T, axis=1).T
    out = np.ascontiguousarray(x, dtype=np.float32).copy()
    _fwht128_axis1(out)
    out *= np.float32(1.0 / np.sqrt(np.float32(HADAMARD_DIM)))
    return out


def dequantize_wq(wq_fp16: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """Compute W = diag(suh) @ H_K @ W_q @ H_N @ diag(svh) as fp32 [K, N]."""
    k, n = wq_fp16.shape
    if suh.shape != (k,) or svh.shape != (n,):
        raise ValueError(f"scale shapes suh={suh.shape}, svh={svh.shape} vs K={k}, N={n}")
    w = wq_fp16.astype(np.float32)
    w = fwht128_blocks(w, axis=0)
    w *= suh.astype(np.float32)[:, None]
    w = fwht128_blocks(w, axis=1)
    w *= svh.astype(np.float32)[None, :]
    return w


def f32_to_bf16_rn(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even fp32 -> raw uint16 BF16 bit patterns."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint32)
    exp_mask = np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    nan_mask = (u & exp_mask) == exp_mask
    rounded = np.where(nan_mask, u >> np.uint32(16), rounded)
    return rounded.astype(np.uint16)


def read_safetensors_tensor(shard_path: Path, header: dict, name: str) -> tuple[np.ndarray, dict]:
    meta = header[name]
    start, end = meta["data_offsets"]
    data_start = 8 + header["__header_len__"]
    dtype = meta["dtype"]
    dtype_map = {
        "F16": "<f2",
        "BF16": "<u2",
        "I16": "<i2",
        "U16": "<u2",
        "I32": "<i4",
        "U32": "<u4",
        "F32": "<f4",
        "I8": "<i1",
        "U8": "<u1",
        "F64": "<f8",
    }
    if dtype not in dtype_map:
        raise ValueError(f"unsupported dtype {dtype} for {name}")
    dt = np.dtype(dtype_map[dtype])
    shape = tuple(meta["shape"])
    n_elem = int(np.prod(shape)) if shape else 1
    expected = n_elem * dt.itemsize
    if end - start != expected:
        raise ValueError(f"{name}: byte size {end - start} != {expected}")
    with open(shard_path, "rb") as f:
        f.seek(data_start + start)
        raw = f.read(end - start)
    arr = np.frombuffer(raw, dtype=dt).copy()
    if shape:
        arr = arr.reshape(shape)
    return arr, meta


def load_exl3_group(
    model_dir: Path, group: str, index: dict | None = None
) -> dict:
    """Load one EXL3 quantized linear group's tensors from sharded safetensors."""
    model_dir = Path(model_dir)
    if index is None:
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            index = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            index = None

    names = [f"{group}.trellis", f"{group}.suh", f"{group}.svh", f"{group}.mul1", f"{group}.mcg", f"{group}.3inst"]
    # Fallback: single safetensors file or sharded via index
    if index is not None:
        shards = {n: index[n] for n in names if n in index}
    else:
        shards = None

    def _find_shard(name: str) -> Path:
        if shards is not None:
            if name not in shards:
                raise KeyError(f"{name} not found in model.safetensors.index.json")
            return model_dir / shards[name]
        for p in sorted(model_dir.glob("*.safetensors")):
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            if name in hdr:
                return p
        raise KeyError(f"{name} not found in {model_dir}")

    # Cache parsed headers per shard
    headers: dict[Path, dict] = {}

    def _header_for(p: Path) -> dict:
        if p not in headers:
            with open(p, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            hdr["__header_len__"] = hlen
            headers[p] = hdr
        return headers[p]

    trellis_name = f"{group}.trellis"
    p = _find_shard(trellis_name)
    hdr = _header_for(p)
    trellis, meta_t = read_safetensors_tensor(p, hdr, trellis_name)

    suh_name = f"{group}.suh"
    svh_name = f"{group}.svh"
    if suh_name in hdr or (shards is not None and suh_name in shards):
        p_s = _find_shard(suh_name)
        suh, _ = read_safetensors_tensor(p_s, _header_for(p_s), suh_name)
    else:
        su_name = f"{group}.su"
        p_s = _find_shard(su_name)
        su_words, _ = read_safetensors_tensor(p_s, _header_for(p_s), su_name)
        bits = ((su_words.astype(np.uint16)[:, None] >> np.arange(16, dtype=np.uint16)) & 1).reshape(-1)
        suh = np.where(bits == 1, np.float16(-1.0), np.float16(1.0))

    if svh_name in hdr or (shards is not None and svh_name in shards):
        p_v = _find_shard(svh_name)
        svh, _ = read_safetensors_tensor(p_v, _header_for(p_v), svh_name)
    else:
        sv_name = f"{group}.sv"
        p_v = _find_shard(sv_name)
        sv_words, _ = read_safetensors_tensor(p_v, _header_for(p_v), sv_name)
        bits = ((sv_words.astype(np.uint16)[:, None] >> np.arange(16, dtype=np.uint16)) & 1).reshape(-1)
        svh = np.where(bits == 1, np.float16(-1.0), np.float16(1.0))

    codebook = "3inst"
    mul1_mul = MUL1_MUL
    for cb in ("mul1", "mcg", "3inst"):
        cb_name = f"{group}.{cb}"
        try:
            p_cb = _find_shard(cb_name)
        except KeyError:
            continue
        if cb_name in _header_for(p_cb):
            codebook = cb
            if cb == "mul1":
                mval, _ = read_safetensors_tensor(p_cb, _header_for(p_cb), cb_name)
                if mval.size == 1:
                    mul1_mul = int(mval.reshape(-1)[0]) & 0xFFFFFFFF
            break

    return {
        "group": group,
        "trellis": trellis,
        "suh": suh,
        "svh": svh,
        "codebook": codebook,
        "mul1_mul": mul1_mul,
        "meta": meta_t,
    }


def dequantize_group(group_data: dict, verify: bool = False) -> np.ndarray:
    trellis = group_data["trellis"]
    tk, tn, words = trellis.shape
    halves = words // 8
    if halves * 8 != words or halves < 2 or halves > 16:
        raise ValueError(f"invalid EXL3 tile words {words}")
    wq = unpack_wq(trellis, halves, group_data["codebook"], group_data["mul1_mul"])
    w = dequantize_wq(wq, group_data["suh"], group_data["svh"])
    if verify:
        k, n = w.shape
        kt, nt = k // 16, n // 16
        # Round-trip check on the first 16x16 tile: unpack states -> W_q -> forward/inverse FWHT
        # (orthogonality check: H^T H = I)
        probe = wq[:128, :128].astype(np.float32)
        rot = fwht128_blocks(probe, axis=0)
        back = fwht128_blocks(rot, axis=0)
        err = float(np.max(np.abs(back - probe)))
        if err > 1e-3:
            raise RuntimeError(f"FWHT orthogonality check failed: max err {err}")
    return w


def _run_oracle(oracle_path: Path) -> None:
    """Validate Python decoder against TensorFold's exl3_oracle.bin vectors."""
    buf = oracle_path.read_bytes()
    assert buf[:8] == b"EXL3ORAC", "bad oracle magic"
    (count,) = struct.unpack_from("<Q", buf, 8)
    at = 16
    cb_names = {0: "inst3", 1: "mcg", 2: "mul1"}
    tiles_checked = 0
    for _ in range(count):
        halves = struct.unpack_from("<H", buf, at)[0]
        cb_id = buf[at + 2]
        kt = struct.unpack_from("<I", buf, at + 4)[0]
        nt = struct.unpack_from("<I", buf, at + 8)[0]
        words = 8 * halves
        trellis_base = at + 12
        states_base = trellis_base + kt * nt * words * 2
        tr = np.frombuffer(buf, dtype="<i2", count=kt * nt * words, offset=trellis_base).reshape(kt, nt, words)
        got = unpack_tile_states(tr, halves)
        want = np.frombuffer(buf, dtype="<u4", count=kt * nt * 256, offset=states_base).reshape(kt, nt, 256)
        if not np.array_equal(got, want):
            diff = np.argwhere(got != want)[0]
            raise AssertionError(
                f"oracle states mismatch halves={halves} cb={cb_names[cb_id]} at {diff}: "
                f"got={got[tuple(diff)]} want={want[tuple(diff)]}"
            )
        tiles_checked += kt * nt
        at = at + 12 + kt * nt * (words * 2 + 256 * 4)
    print(f"oracle tile states: {tiles_checked} tiles bit-exact across {count} codebook/width records")

    (spots,) = struct.unpack_from("<I", buf, at)
    at += 4
    for _ in range(spots):
        cb_id, state, want_bits = struct.unpack_from("<HHH", buf, at)
        at += 6
        lut = _codebook_lut(cb_names[cb_id])
        got_bits = int(lut[state].view("<u2"))
        if got_bits != want_bits:
            raise AssertionError(
                f"oracle codebook mismatch cb={cb_names[cb_id]} state={state}: got={got_bits:#x} want={want_bits:#x}"
            )
    print(f"oracle codebook spots: {spots} values bit-exact")

    halves = struct.unpack_from("<H", buf, at)[0]
    kt = struct.unpack_from("<I", buf, at + 2)[0]
    nt = struct.unpack_from("<I", buf, at + 6)[0]
    trellis_len = struct.unpack_from("<I", buf, at + 10)[0]
    at += 14
    tr = np.frombuffer(buf, dtype="<i2", count=trellis_len // 2, offset=at).reshape(kt, nt, -1)
    at += trellis_len
    (suh_len,) = struct.unpack_from("<I", buf, at)
    at += 4
    suh = np.frombuffer(buf, dtype="<f2", count=suh_len // 2, offset=at).copy()
    at += suh_len
    (svh_len,) = struct.unpack_from("<I", buf, at)
    at += 4
    svh = np.frombuffer(buf, dtype="<f2", count=svh_len // 2, offset=at).copy()
    at += svh_len
    (wq_len,) = struct.unpack_from("<I", buf, at)
    at += 4
    wq_want = np.frombuffer(buf, dtype="<u2", count=wq_len // 2, offset=at).copy()
    at += wq_len
    (dq_len,) = struct.unpack_from("<I", buf, at)
    at += 4
    dq_want = np.frombuffer(buf, dtype="<f8", count=dq_len // 8, offset=at).copy()

    wq = unpack_wq(tr, halves, "mcg")
    wq_bits = np.ascontiguousarray(wq, dtype=np.float16).view("<u2").reshape(-1)
    if not np.array_equal(wq_bits, wq_want):
        raise AssertionError(f"oracle W_q mismatch ({wq.shape})")
    wq_f64 = wq.astype(np.float64)
    # fp64 reference path for oracle comparison
    def _fwht128_f64(x):
        out = np.ascontiguousarray(x, dtype=np.float64).copy()
        v = out.reshape(-1, 128)
        h = 1
        while h < 128:
            v = v.reshape(-1, 128 // (2 * h), 2, h)
            a = v[:, :, 0, :].copy(); b = v[:, :, 1, :].copy()
            v[:, :, 0, :] = a + b; v[:, :, 1, :] = a - b
            v = v.reshape(-1, 128); h <<= 1
        out[...] = v.reshape(out.shape) * (1.0 / np.sqrt(128.0))
        return out
    w64 = _fwht128_f64(wq_f64.T).T
    w64 *= suh.astype(np.float64)[:, None]
    w64 = _fwht128_f64(w64)
    w64 *= svh.astype(np.float64)[None, :]
    want = dq_want.reshape(kt * 16, nt * 16)
    max_diff = float(np.max(np.abs(w64 - want)))
    max_mag = float(np.max(np.abs(want)))
    assert max_diff <= 1e-9 * (1.0 + max_mag), f"oracle dequant mismatch: {max_diff}"
    print(f"oracle real mcg 8-bit block: W_q bit-exact, dequant fp64 max_diff={max_diff:.3e}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-oracle", type=Path, default=None, help="run exl3_oracle.bin validation")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--group", type=str, default=None, help="e.g. layers.0.attn.wq_a")
    ap.add_argument("--out", type=Path, default=None, help="raw BF16 [N, K] output path")
    ap.add_argument("--exl3-bin", type=Path, default=None, help="raw EXL3LYR1 bundle output path for exl3_decode_bench")
    ap.add_argument("--no-transpose", action="store_true", help="write [K, N] instead of [N, K]")
    ap.add_argument("--check", action="store_true", help="run internal FWHT round-trip check")
    args = ap.parse_args(argv)

    if args.verify_oracle:
        _run_oracle(args.verify_oracle)
        return 0
    if not args.model_dir or not args.group:
        ap.error("--model-dir and --group are required unless --verify-oracle is used")

    gd = load_exl3_group(args.model_dir, args.group)
    trellis = gd["trellis"]
    tk, tn, words = trellis.shape
    halves = words // 8
    k, n = tk * 16, tn * 16
    cb_id = {"3inst": 0, "mcg": 1, "mul1": 2}[gd["codebook"]]

    if args.exl3_bin:
        args.exl3_bin.parent.mkdir(parents=True, exist_ok=True)
        with open(args.exl3_bin, "wb") as f:
            f.write(b"EXL3LYR1")
            f.write(struct.pack("<6I", k, n, halves, cb_id, gd["mul1_mul"], 0))
            f.write(np.ascontiguousarray(gd["suh"], dtype="<f2").tobytes())
            f.write(np.ascontiguousarray(gd["svh"], dtype="<f2").tobytes())
            f.write(np.ascontiguousarray(trellis, dtype="<i2").tobytes())
        sz = args.exl3_bin.stat().st_size
        print(f"wrote EXL3 bundle {args.exl3_bin} ({sz} bytes, K={k}, N={n}, bits={halves/2:g}, cb={gd['codebook']})")

    if args.out:
        w = dequantize_group(gd, verify=args.check)
        bf16 = f32_to_bf16_rn(w.T if not args.no_transpose else w)
        print(
            f"group={args.group} trellis={tuple(trellis.shape)} bits={halves / 2:g} "
            f"codebook={gd['codebook']} mul1_mul={gd['mul1_mul']:#x} W={w.shape} "
            f"mean={float(w.mean()):.5f} std={float(w.std()):.5f} max_abs={float(np.max(np.abs(w))):.5f}"
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        bf16.tofile(args.out)
        print(f"wrote {args.out} ({bf16.size * 2} bytes, shape {bf16.shape})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
