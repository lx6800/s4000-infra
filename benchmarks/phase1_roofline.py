#!/usr/bin/env python3
"""Phase 1 Microbenchmark: MTT S4000 (mp_22) GDDR6/L2 Bandwidth & GEMM Roofline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


def _bench_musa(fn, warmup: int = 10, iters: int = 50) -> float:
    """Return median latency in milliseconds using MUSA events."""
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()

    times_ms = []
    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))
    times_ms.sort()
    return times_ms[len(times_ms) // 2]


def bench_memory_hierarchy(device: str = "musa:0") -> list[dict]:
    """Sweep copy working set size (read + write = 2 * bytes) to expose L2 and GDDR6 bandwidth."""
    sizes_kb = [
        16, 32, 64, 128, 256, 512,
        1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768,
        65536, 131072, 262144, 524288,
    ]
    rows = []
    for kb in sizes_kb:
        n_bytes = kb * 1024
        n_elems = n_bytes // 4  # float32
        src = torch.empty(n_elems, dtype=torch.float32, device=device)
        dst = torch.empty_like(src)
        src.fill_(1.0)

        # For tiny buffers, batch copies inside the timed region to amortize launch overhead
        reps = 1 if kb >= 4096 else (20 if kb >= 256 else 100)
        iters = 30 if kb >= 65536 else 50

        def run():
            for _ in range(reps):
                dst.copy_(src)

        ms = _bench_musa(run, warmup=5, iters=iters) / reps
        # Read n_bytes + write n_bytes = 2 * n_bytes
        bw_gbs = (2.0 * n_bytes) / (ms * 1e-3) / 1e9
        rows.append(
            {
                "buffer_kb": kb,
                "working_set_mb": round(2.0 * n_bytes / (1024**2), 4),
                "latency_ms": round(ms, 5),
                "bandwidth_gbs": round(bw_gbs, 2),
            }
        )
        del src, dst
        torch.musa.empty_cache()
    return rows


def bench_gemm_peak(device: str = "musa:0") -> list[dict]:
    """Square GEMM peak sustained TFLOPS across FP32, TF32, FP16, BF16."""
    configs = [
        ("fp32", torch.float32, False),
        ("tf32", torch.float32, True),
        ("fp16", torch.float16, False),
        ("bf16", torch.bfloat16, False),
    ]
    dims = [1024, 2048, 4096, 8192]
    rows = []
    for label, dtype, allow_tf32 in configs:
        if hasattr(torch.backends, "mudnn"):
            torch.backends.mudnn.allow_tf32 = allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")

        for d in dims:
            a = torch.randn((d, d), dtype=dtype, device=device)
            b = torch.randn((d, d), dtype=dtype, device=device)
            iters = 15 if d >= 8192 else 40
            ms = _bench_musa(lambda: torch.matmul(a, b), warmup=5, iters=iters)
            tflops = (2.0 * d * d * d) / (ms * 1e-3) / 1e12
            rows.append(
                {
                    "dtype": label,
                    "M": d,
                    "N": d,
                    "K": d,
                    "latency_ms": round(ms, 4),
                    "tflops": round(tflops, 2),
                }
            )
            del a, b
            torch.musa.empty_cache()
    return rows


def bench_gemm_m_sweep(device: str = "musa:0") -> list[dict]:
    """LLM linear projection M-sweep (BF16 & FP16) to measure exact Ridge Point."""
    shapes = [
        ("qwen_proj_5120x5120", 5120, 5120),
        ("qwen_mlp_5120x13824", 13824, 5120),
    ]
    m_list = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    rows = []
    for shape_name, n, k in shapes:
        for dtype_name, dtype in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
            w = torch.randn((k, n), dtype=dtype, device=device)
            for m in m_list:
                x = torch.randn((m, k), dtype=dtype, device=device)
                ms = _bench_musa(lambda: torch.matmul(x, w), warmup=5, iters=30)
                flops = 2.0 * m * n * k
                tflops = flops / (ms * 1e-3) / 1e12
                # Traffic bytes: read A(M*K) + read B(K*N) + write C(M*N), 2 bytes each
                bytes_moved = 2.0 * (m * k + k * n + m * n)
                eff_bw_gbs = bytes_moved / (ms * 1e-3) / 1e9
                arith_intensity = flops / bytes_moved
                rows.append(
                    {
                        "shape": shape_name,
                        "dtype": dtype_name,
                        "M": m,
                        "N": n,
                        "K": k,
                        "arithmetic_intensity": round(arith_intensity, 2),
                        "latency_ms": round(ms, 4),
                        "tflops": round(tflops, 2),
                        "effective_bw_gbs": round(eff_bw_gbs, 2),
                    }
                )
                del x
            del w
            torch.musa.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("-o", "--output", default="results/phase1_roofline.json")
    args = parser.parse_args()

    props = torch.musa.get_device_properties(args.device)
    cap = torch.musa.get_device_capability(args.device)
    print(f"Running Phase 1 Roofline on {args.device}: {props.name} (mp_{cap[0]}{cap[1]}, {props.multi_processor_count} MPs)")

    mem_rows = bench_memory_hierarchy(args.device)
    print("\n--- Memory Hierarchy (copy) ---")
    for r in mem_rows:
        print(f"  buf={r['buffer_kb']:7d} KB (ws={r['working_set_mb']:7.2f} MB): {r['bandwidth_gbs']:7.2f} GB/s ({r['latency_ms']:.4f} ms)")

    peak_rows = bench_gemm_peak(args.device)
    print("\n--- Square GEMM Peak TFLOPS ---")
    for r in peak_rows:
        print(f"  {r['dtype']:4s} {r['M']:4d}x{r['N']:4d}x{r['K']:4d}: {r['tflops']:7.2f} TFLOPS ({r['latency_ms']:.3f} ms)")

    sweep_rows = bench_gemm_m_sweep(args.device)
    print("\n--- LLM Linear M-Sweep (5120x5120 BF16) ---")
    for r in sweep_rows:
        if r["shape"] == "qwen_proj_5120x5120" and r["dtype"] == "bf16":
            print(f"  M={r['M']:4d} (AI={r['arithmetic_intensity']:6.1f}): {r['tflops']:6.2f} TFLOPS | {r['effective_bw_gbs']:6.1f} GB/s ({r['latency_ms']:.4f} ms)")

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": args.device,
        "gpu_name": props.name,
        "arch": f"mp_{cap[0]}{cap[1]}",
        "multi_processor_count": props.multi_processor_count,
        "memory_hierarchy": mem_rows,
        "gemm_peak": peak_rows,
        "gemm_m_sweep": sweep_rows,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
