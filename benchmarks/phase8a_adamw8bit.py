#!/usr/bin/env python3
"""Phase 8A: Native mp_22 Fused AdamW & Blockwise-256 8-bit AdamW (bitsandbytes-class) Benchmark & Convergence Audit."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch_musa  # noqa: F401

from s4000_opt.adamw8bit import (
    allocate_adamw8bit_state,
    fused_adamw_8bit_step,
    fused_adamw_fp32_step,
    load_adamw8bit_lib,
)


def bench(fn, device: torch.device, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize(device)
    return (time.perf_counter() - t0) * 1e6 / iters


def main() -> None:
    device = torch.device("musa:0")
    torch.musa.set_device(device)
    load_adamw8bit_lib(force_rebuild=True)

    # 1. Throughput & Bandwidth benchmark across LLM parameter tensor sizes (4M -> 128M params)
    sizes = [
        ("Attn_16M", 16 * 1024 * 1024),
        ("MLP_64M", 64 * 1024 * 1024),
        ("Shard_128M", 128 * 1024 * 1024),
    ]

    print(
        f"{'Tensor':<12} | {'PyTorch us':>10} | {'FusedFP32 us':>12} {'Sp':>6} {'GB/s':>7} | "
        f"{'8bit-FP32 us':>12} {'Sp':>6} {'GB/s':>7} | {'8bit-BF16SR us':>14} {'Sp':>6} {'GB/s':>7}"
    )
    print("-" * 116)

    perf_rows = []
    for name, N in sizes:
        torch.manual_seed(42)
        p_pt = nn.Parameter(torch.randn(N, device=device, dtype=torch.float32))
        p_pt.grad = torch.randn(N, device=device, dtype=torch.float32) * 0.01
        opt_pt = torch.optim.AdamW([p_pt], lr=1e-3, weight_decay=0.01)

        p_f32 = p_pt.detach().clone()
        g_f32 = p_pt.grad.detach().clone()
        m_f32 = torch.zeros_like(p_f32)
        v_f32 = torch.zeros_like(p_f32)

        p_8f = p_pt.detach().clone()
        st_8f = allocate_adamw8bit_state(p_8f)

        p_8b = p_pt.detach().to(torch.bfloat16).contiguous()
        g_8b = g_f32.to(torch.bfloat16).contiguous()
        st_8b = allocate_adamw8bit_state(p_8b)

        # Single-step accuracy check against PyTorch AdamW
        opt_pt.step()
        fused_adamw_fp32_step(p_f32, g_f32, m_f32, v_f32, step=1)
        fused_adamw_8bit_step(p_8f, g_f32, st_8f, step=1)
        fused_adamw_8bit_step(p_8b, g_8b, st_8b, step=1)
        torch.musa.synchronize(device)

        err_f32 = (p_f32 - p_pt.detach()).abs().max().item()
        err_8f = (p_8f - p_pt.detach()).abs().max().item()

        step_c = [1]
        def run_pt():
            opt_pt.step()

        def run_f32():
            step_c[0] += 1
            fused_adamw_fp32_step(p_f32, g_f32, m_f32, v_f32, step=step_c[0])

        def run_8f():
            step_c[0] += 1
            fused_adamw_8bit_step(p_8f, g_f32, st_8f, step=step_c[0])

        def run_8b():
            step_c[0] += 1
            fused_adamw_8bit_step(p_8b, g_8b, st_8b, step=step_c[0])

        t_pt = bench(run_pt, device)
        t_f32 = bench(run_f32, device)
        t_8f = bench(run_8f, device)
        t_8b = bench(run_8b, device)

        # Bytes transferred per step:
        # Fused FP32: read(p,g,m,v)=16B + write(p,m,v)=12B = 28B/param
        # 8bit FP32:  read(p=4,g=4,mq=1,vq=1)=10B + write(p=4,mq=1,vq=1)=6B = 16.06B/param
        # 8bit BF16:  read(p=2,g=2,mq=1,vq=1)=6B + write(p=2,mq=1,vq=1)=4B = 10.06B/param
        bw_f32 = (N * 28.0) / (t_f32 * 1e-6) / 1e9
        bw_8f = (N * 16.0625) / (t_8f * 1e-6) / 1e9
        bw_8b = (N * 10.0625) / (t_8b * 1e-6) / 1e9

        print(
            f"{name:<12} | {t_pt:>10.1f} | {t_f32:>12.1f} {t_pt/t_f32:>5.2f}x {bw_f32:>7.1f} | "
            f"{t_8f:>12.1f} {t_pt/t_8f:>5.2f}x {bw_8f:>7.1f} | {t_8b:>14.1f} {t_pt/t_8b:>5.2f}x {bw_8b:>7.1f}"
        )
        perf_rows.append(
            {
                "name": name,
                "numel": N,
                "pytorch_eager_us": round(t_pt, 1),
                "fused_fp32_us": round(t_f32, 1),
                "fused_fp32_speedup": round(t_pt / t_f32, 2),
                "fused_fp32_gbps": round(bw_f32, 1),
                "fused_fp32_max_err": round(err_f32, 7),
                "adamw8bit_fp32_us": round(t_8f, 1),
                "adamw8bit_fp32_speedup": round(t_pt / t_8f, 2),
                "adamw8bit_fp32_gbps": round(bw_8f, 1),
                "adamw8bit_fp32_step1_err": round(err_8f, 7),
                "adamw8bit_bf16sr_us": round(t_8b, 1),
                "adamw8bit_bf16sr_speedup": round(t_pt / t_8b, 2),
                "adamw8bit_bf16sr_gbps": round(bw_8b, 1),
            }
        )
        del p_pt, opt_pt, p_f32, g_f32, m_f32, v_f32, p_8f, st_8f, p_8b, g_8b, st_8b
        torch.musa.empty_cache()

    # 2. Real 100-step Multi-Layer MLP Training Convergence Audit (FP32 AdamW vs 8-bit AdamW vs BF16-SR 8-bit AdamW)
    torch.manual_seed(2026)
    X = torch.randn(512, 1024, device=device)
    W_true = torch.randn(1024, 1024, device=device) * 0.05
    Y = torch.sin(X @ W_true) + 0.1 * (X @ W_true)

    def make_w():
        torch.manual_seed(777)
        return torch.randn(1024, 1024, device=device) * 0.02

    w_pt = nn.Parameter(make_w())
    opt_ref = torch.optim.AdamW([w_pt], lr=3e-3, weight_decay=0.01)

    w_8f = make_w()
    st_8f = allocate_adamw8bit_state(w_8f)

    w_8b = make_w().to(torch.bfloat16)
    st_8b = allocate_adamw8bit_state(w_8b)

    for step in range(1, 101):
        # Reference PyTorch FP32 AdamW
        opt_ref.zero_grad()
        loss_pt = ((X @ w_pt - Y) ** 2).mean()
        loss_pt.backward()
        opt_ref.step()

        # S4000 8-bit FP32 AdamW
        diff_8f = X @ w_8f - Y
        loss_8f = (diff_8f ** 2).mean()
        grad_8f = (2.0 / diff_8f.numel()) * (X.t() @ diff_8f)
        fused_adamw_8bit_step(w_8f, grad_8f, st_8f, step=step, lr=3e-3, weight_decay=0.01)

        # S4000 8-bit BF16 Stochastic-Rounding AdamW (ZERO FP32 master weights!)
        diff_8b = X.to(torch.bfloat16) @ w_8b - Y.to(torch.bfloat16)
        loss_8b = (diff_8b.float() ** 2).mean()
        grad_8b = ((2.0 / diff_8b.numel()) * (X.t() @ diff_8b.float())).to(torch.bfloat16)
        fused_adamw_8bit_step(w_8b, grad_8b, st_8b, step=step, lr=3e-3, weight_decay=0.01)

    torch.musa.synchronize(device)
    conv = {
        "steps": 100,
        "pytorch_fp32_final_loss": round(loss_pt.item(), 6),
        "s4000_8bit_fp32_final_loss": round(loss_8f.item(), 6),
        "s4000_8bit_bf16sr_final_loss": round(loss_8b.item(), 6),
        "loss_gap_8bit_fp32": round(abs(loss_8f.item() - loss_pt.item()), 6),
        "loss_gap_8bit_bf16sr": round(abs(loss_8b.item() - loss_pt.item()), 6),
    }
    print(f"\n[Phase 8A] 100-Step Convergence Audit: {conv}")

    # 8B model memory projection
    state_vram_ratio = 8.0 / (2.0 + 8.0 / 256.0)
    out_path = Path("results/phase8a_adamw8bit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase8a_adamw8bit",
        "device": torch.musa.get_device_name(device),
        "optimizer_state_vram_compression": round(state_vram_ratio, 2),
        "qwen3_8b_optimizer_state_gib": {"fp32_adamw": 59.6, "s4000_8bit_adamw": round(59.6 / state_vram_ratio, 2)},
        "max_speedup_fused_fp32": max(r["fused_fp32_speedup"] for r in perf_rows),
        "max_speedup_8bit_fp32": max(r["adamw8bit_fp32_speedup"] for r in perf_rows),
        "max_speedup_8bit_bf16sr": max(r["adamw8bit_bf16sr_speedup"] for r in perf_rows),
        "convergence_100steps": conv,
        "results": perf_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
