#!/usr/bin/env python3
"""Phase 7A: Native mp_22 W8A16 & W4A16 (group-128) Warp-Cooperative Decode GEMV Benchmark."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

from s4000_opt.quant_gemv import (
    load_quant_gemv_lib,
    quantize_w4_g128,
    quantize_w8_per_channel,
    w4a16_g128_gemv,
    w8a16_gemv,
)


def pick_best_device() -> torch.device:
    best_i, best_free = 0, -1
    for i in range(torch.musa.device_count()):
        free, _ = torch.musa.mem_get_info(i)
        if free > best_free:
            best_i, best_free = i, free
    print(f"[Phase 7A] Selected musa:{best_i} (free={best_free / 1024**3:.2f} GiB)")
    return torch.device(f"musa:{best_i}")


def bench_fn(fn, warmup: int = 20, iters: int = 100, device: torch.device = torch.device("musa:0")) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize(device)
    return (time.perf_counter() - t0) * 1e6 / iters  # microseconds


def main() -> None:
    device = pick_best_device()
    torch.musa.set_device(device)
    load_quant_gemv_lib(force_rebuild=True)

    shapes = [
        ("Qwen3-8B_QKV_4096x6144", 6144, 4096),
        ("Qwen3-8B_MLP_4096x12288", 12288, 4096),
        ("Qwen3-32B_Attn_5120x5120", 5120, 5120),
        ("Qwen3-32B_MLP_5120x13824", 13824, 5120),
        ("DSv3_MLP_7168x18432", 18432, 7168),
    ]
    m_list = [1, 2, 4, 8]
    rows = []

    print(
        f"{'Shape':<26} {'M':>2} | {'BF16 us':>8} {'BF16 GB/s':>9} | "
        f"{'W8A16 us':>8} {'Speedup':>7} {'W8 GB/s':>8} {'Cos':>8} | "
        f"{'W4A16 us':>8} {'Speedup':>7} {'W4 GB/s':>8} {'Cos':>8}"
    )
    print("-" * 124)

    for name, N, K in shapes:
        torch.manual_seed(42)
        w_bf16 = (torch.randn((N, K), device=device, dtype=torch.float32) * (K ** -0.5)).to(torch.bfloat16).contiguous()
        w_bf16_t = w_bf16.t().contiguous()
        w8_q, w8_sc = quantize_w8_per_channel(w_bf16)
        w4_q, w4_sc, w4_zp = quantize_w4_g128(w_bf16)

        # Dequantized exact references on GPU to verify kernel bit-accuracy vs math
        w8_deq = (w8_q.float() * w8_sc.unsqueeze(1)).to(torch.bfloat16)
        wf4 = w4_q.view(N, K // 2)
        q_lo = (wf4 & 0x0F).float()
        q_hi = ((wf4 >> 4) & 0x0F).float()
        q_full = torch.stack([q_lo, q_hi], dim=2).view(N, K // 128, 128)
        w4_deq = ((q_full - w4_zp.unsqueeze(2)) * w4_sc.unsqueeze(2)).view(N, K).to(torch.bfloat16)

        for M in m_list:
            x = torch.randn((M, K), device=device, dtype=torch.bfloat16).contiguous()
            y_bf16 = torch.empty((M, N), device=device, dtype=torch.bfloat16)
            y_w8 = torch.empty((M, N), device=device, dtype=torch.bfloat16)
            y_w4 = torch.empty((M, N), device=device, dtype=torch.bfloat16)

            # Correctness check
            ref_bf16 = F.linear(x, w_bf16)
            ref_w8_math = F.linear(x.float(), w8_deq.float())
            ref_w4_math = F.linear(x.float(), w4_deq.float())

            w8a16_gemv(x, w8_q, w8_sc, y_w8)
            w4a16_g128_gemv(x, w4_q, w4_sc, w4_zp, y_w4)
            torch.musa.synchronize(device)

            cos_w8_vs_bf16 = F.cosine_similarity(y_w8.float().flatten(), ref_bf16.float().flatten(), dim=0).item()
            cos_w4_vs_bf16 = F.cosine_similarity(y_w4.float().flatten(), ref_bf16.float().flatten(), dim=0).item()
            max_err_w8_kernel = (y_w8.float() - ref_w8_math).abs().max().item()
            max_err_w4_kernel = (y_w4.float() - ref_w4_math).abs().max().item()

            # Timings
            bf16_us = bench_fn(lambda: torch.matmul(x, w_bf16_t, out=y_bf16), device=device)
            w8_us = bench_fn(lambda: w8a16_gemv(x, w8_q, w8_sc, y_w8), device=device)
            w4_us = bench_fn(lambda: w4a16_g128_gemv(x, w4_q, w4_sc, w4_zp, y_w4), device=device)

            # Bytes read/written
            bf16_bytes = (N * K + M * K + M * N) * 2
            w8_bytes = N * K * 1 + N * 4 + (M * K + M * N) * 2
            w4_bytes = (N * K) // 2 + (N * (K // 128)) * 8 + (M * K + M * N) * 2

            bf16_gbps = bf16_bytes / (bf16_us * 1e-6) / 1e9
            w8_gbps = w8_bytes / (w8_us * 1e-6) / 1e9
            w4_gbps = w4_bytes / (w4_us * 1e-6) / 1e9

            sp_w8 = bf16_us / w8_us
            sp_w4 = bf16_us / w4_us

            print(
                f"{name:<26} {M:>2} | {bf16_us:>8.1f} {bf16_gbps:>9.1f} | "
                f"{w8_us:>8.1f} {sp_w8:>6.2f}x {w8_gbps:>8.1f} {cos_w8_vs_bf16:>8.5f} | "
                f"{w4_us:>8.1f} {sp_w4:>6.2f}x {w4_gbps:>8.1f} {cos_w4_vs_bf16:>8.5f}"
            )
            rows.append(
                {
                    "shape": name,
                    "M": M,
                    "N": N,
                    "K": K,
                    "bf16_us": round(bf16_us, 2),
                    "bf16_gbps": round(bf16_gbps, 2),
                    "w8a16_us": round(w8_us, 2),
                    "w8a16_speedup": round(sp_w8, 3),
                    "w8a16_gbps": round(w8_gbps, 2),
                    "w8a16_cos_vs_bf16": round(cos_w8_vs_bf16, 6),
                    "w8a16_kernel_max_err": round(max_err_w8_kernel, 5),
                    "w4a16_us": round(w4_us, 2),
                    "w4a16_speedup": round(sp_w4, 3),
                    "w4a16_gbps": round(w4_gbps, 2),
                    "w4a16_cos_vs_bf16": round(cos_w4_vs_bf16, 6),
                    "w4a16_kernel_max_err": round(max_err_w4_kernel, 5),
                }
            )

        del w_bf16, w_bf16_t, w8_q, w8_sc, w4_q, w4_sc, w4_zp, w8_deq, w4_deq
        torch.musa.empty_cache()

    out_path = Path("results/phase7a_w4a16_w8a16_gemv.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase7a_w4a16_w8a16_gemv",
        "device": torch.musa.get_device_name(device),
        "weight_vram_compression": {"w8a16": "2.0x", "w4a16_g128": "3.76x_effective_with_meta"},
        "max_w8a16_speedup": max(r["w8a16_speedup"] for r in rows),
        "max_w4a16_speedup": max(r["w4a16_speedup"] for r in rows),
        "peak_w8a16_gbps": max(r["w8a16_gbps"] for r in rows),
        "peak_w4a16_gbps": max(r["w4a16_gbps"] for r in rows),
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")
    print(
        f"Summary: Peak W8A16 speedup={payload['max_w8a16_speedup']:.2f}x ({payload['peak_w8a16_gbps']:.1f} GB/s), "
        f"Peak W4A16 speedup={payload['max_w4a16_speedup']:.2f}x ({payload['peak_w4a16_gbps']:.1f} GB/s)"
    )


if __name__ == "__main__":
    main()
