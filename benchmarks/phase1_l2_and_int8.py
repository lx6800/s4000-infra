#!/usr/bin/env python3
"""Phase 1 Supplemental: Exact mp_22 L2 Cache Size/BW (Graph-Batched), INT8 GEMM Roofline, & Exhaustive 65536 BF16/FP16 Kernel Audit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def bench_l2_graph_batched(device: str = "musa:0") -> list[dict]:
    """Use uniform MUSA Graph batching (reps=20) to eliminate launch overhead and expose true L2 plateau + overflow cliff."""
    # Sizes in KB (buffer size; copy working set = 2 * buffer size)
    sizes_kb = [
        32, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 6144,
        8192, 12288, 16384, 24576, 32768, 49152, 65536, 131072, 262144,
    ]
    rows = []
    for kb in sizes_kb:
        n_bytes = kb * 1024
        n_elems = n_bytes // 4
        src = torch.ones(n_elems, dtype=torch.float32, device=device)
        dst = torch.empty_like(src)
        reps = 40 if kb <= 8192 else (20 if kb <= 65536 else 8)

        # Warmup on capture stream
        s = torch.musa.Stream(device=device)
        with torch.musa.stream(s):
            for _ in range(3):
                dst.copy_(src)
        s.synchronize()

        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            for _ in range(reps):
                dst.copy_(src)
        torch.musa.synchronize(device)

        for _ in range(5):
            g.replay()
        torch.musa.synchronize(device)

        ev_s = torch.musa.Event(enable_timing=True)
        ev_e = torch.musa.Event(enable_timing=True)
        iters = 25 if kb <= 65536 else 10
        times_ms = []
        for _ in range(iters):
            ev_s.record()
            g.replay()
            ev_e.record()
            ev_e.synchronize()
            times_ms.append(ev_s.elapsed_time(ev_e) / reps)
        times_ms.sort()
        med_ms = times_ms[len(times_ms) // 2]
        bw_gbs = (2.0 * n_bytes) / (med_ms * 1e-3) / 1e9
        row = {
            "buffer_kb": kb,
            "working_set_mb": round(2.0 * n_bytes / (1024**2), 3),
            "latency_us": round(med_ms * 1000.0, 2),
            "bandwidth_gbs": round(bw_gbs, 2),
        }
        rows.append(row)
        print(f"  ws={row['working_set_mb']:7.3f} MB (buf={kb:6d} KB): {row['bandwidth_gbs']:7.2f} GB/s ({row['latency_us']:8.2f} us)", flush=True)
        del g, src, dst
        torch.musa.empty_cache()
    return rows


def bench_int8_gemm(device: str = "musa:0") -> dict:
    """Probe INT8 GEMM paths on mp_22 (torch._int_mm and vllm scaled_mm if available)."""
    res = {"torch_int_mm": [], "vllm_cutlass_scaled_mm": [], "notes": []}
    dims = [1024, 2048, 4096, 8192]

    # 1. torch._int_mm
    for d in dims:
        try:
            a = torch.randint(-64, 64, (d, d), dtype=torch.int8, device=device)
            b = torch.randint(-64, 64, (d, d), dtype=torch.int8, device=device)
            for _ in range(5):
                _ = torch._int_mm(a, b)
            torch.musa.synchronize(device)
            ev_s = torch.musa.Event(enable_timing=True)
            ev_e = torch.musa.Event(enable_timing=True)
            vals = []
            iters = 15 if d >= 8192 else 30
            for _ in range(iters):
                ev_s.record()
                _ = torch._int_mm(a, b)
                ev_e.record()
                ev_e.synchronize()
                vals.append(ev_s.elapsed_time(ev_e))
            vals.sort()
            ms = vals[len(vals) // 2]
            tops = (2.0 * d * d * d) / (ms * 1e-3) / 1e12
            res["torch_int_mm"].append({"M": d, "N": d, "K": d, "ms": round(ms, 4), "tops": round(tops, 2)})
            print(f"  [torch._int_mm] {d}x{d}x{d}: {tops:7.2f} TOPS ({ms:.3f} ms)", flush=True)
            del a, b
            torch.musa.empty_cache()
        except Exception as exc:
            msg = f"torch._int_mm failed at {d}: {type(exc).__name__}: {exc}"
            res["notes"].append(msg)
            print(" ", msg, flush=True)
            break

    # 2. vllm._custom_ops.cutlass_scaled_mm (W8A8 INT8)
    try:
        from vllm import _custom_ops as ops
        for d in dims:
            a = torch.randint(-64, 64, (d, d), dtype=torch.int8, device=device)
            b = torch.randint(-64, 64, (d, d), dtype=torch.int8, device=device).t()  # col-major
            scale_a = torch.ones((d, 1), dtype=torch.float32, device=device) * 0.01
            scale_b = torch.ones((1, d), dtype=torch.float32, device=device) * 0.01
            for _ in range(5):
                _ = ops.cutlass_scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)
            torch.musa.synchronize(device)
            ev_s = torch.musa.Event(enable_timing=True)
            ev_e = torch.musa.Event(enable_timing=True)
            vals = []
            iters = 15 if d >= 8192 else 30
            for _ in range(iters):
                ev_s.record()
                _ = ops.cutlass_scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.bfloat16)
                ev_e.record()
                ev_e.synchronize()
                vals.append(ev_s.elapsed_time(ev_e))
            vals.sort()
            ms = vals[len(vals) // 2]
            tops = (2.0 * d * d * d) / (ms * 1e-3) / 1e12
            res["vllm_cutlass_scaled_mm"].append({"M": d, "N": d, "K": d, "ms": round(ms, 4), "tops": round(tops, 2)})
            print(f"  [vllm scaled_mm INT8] {d}x{d}x{d}: {tops:7.2f} TOPS ({ms:.3f} ms)", flush=True)
            del a, b, scale_a, scale_b
            torch.musa.empty_cache()
    except Exception as exc:
        msg = f"vllm cutlass_scaled_mm INT8 probe: {type(exc).__name__}: {str(exc)[:180]}"
        res["notes"].append(msg)
        print(" ", msg, flush=True)

    return res


def exhaustive_65536_silu_audit(device: str = "musa:0") -> dict:
    """Test ALL 65,536 bit patterns of BF16 and FP16 (all finite values) through our mp_22 fused_silu_and_mul kernel."""
    from s4000_opt.ops import fused_silu_and_mul

    out = {}
    for name, dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
        all_bits = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16)
        vals = all_bits.view(dtype)
        finite_mask = torch.isfinite(vals)
        finite_vals = vals[finite_mask]
        # Pad to multiple of 16
        pad = (16 - (finite_vals.numel() % 16)) % 16
        if pad:
            finite_vals = torch.cat([finite_vals, torch.zeros(pad, dtype=dtype)])
        n = finite_vals.numel()
        # Test gate = all finite values, up = 1.0 (shape [n/64, 128])
        rows_cnt = n // 64
        gate = finite_vals[: rows_cnt * 64].view(rows_cnt, 64).to(device)
        up = torch.ones_like(gate)
        inp = torch.cat([gate, up], dim=-1).contiguous()

        got = fused_silu_and_mul(inp).cpu()
        g_f32 = gate.cpu().float()
        ref = (g_f32 / (1.0 + torch.exp(-g_f32))).to(dtype)

        # Compare finite outputs
        valid = torch.isfinite(ref)
        diff_mask = got.view(torch.int16)[valid] != ref.view(torch.int16)[valid]
        num_diff_bits = int(diff_mask.sum().item())
        max_abs = float((got[valid].float() - ref[valid].float()).abs().max().item())
        has_nan = bool(torch.isnan(got[valid]).any().item())
        out[name] = {
            "total_finite_patterns_tested": int(valid.sum().item()),
            "differing_values_vs_fp32_ref": num_diff_bits,
            "max_abs_error": max_abs,
            "unexpected_nans": has_nan,
        }
        print(
            f"  [Exhaustive 65536 {name}] finite_tested={out[name]['total_finite_patterns_tested']} "
            f"| bit_diffs={num_diff_bits} | max_abs_err={max_abs:.2e} | nans={has_nan}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="results/phase1_l2_int8_exhaustive.json")
    args = parser.parse_args()

    print("=== 1. Graph-Batched L2 Cache & GDDR6 Hierarchy Sweep (mp_22) ===")
    l2 = bench_l2_graph_batched("musa:0")
    print("\n=== 2. INT8 GEMM Roofline (mp_22) ===")
    int8_res = bench_int8_gemm("musa:0")
    print("\n=== 3. Exhaustive All-65536 Finite BF16/FP16 Audit (fused_silu_and_mul) ===")
    exh = exhaustive_65536_silu_audit("musa:0")

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "l2_hierarchy_graph_batched": l2,
        "int8_gemm": int8_res,
        "exhaustive_65536_audit": exh,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
