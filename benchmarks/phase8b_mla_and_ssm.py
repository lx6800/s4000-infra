#!/usr/bin/env python3
"""Phase 8B: DeepSeek-V3 Absorbed MLA Decode (4K->64K) + Mamba-2 Selective SSM Scan Benchmark."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

from s4000_opt.mla_ssm import load_mla_ssm_lib, mla_absorbed_decode, selective_ssm_scan


def bench(fn, device: torch.device, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize(device)
    return (time.perf_counter() - t0) * 1e6 / iters


def eager_mla(q_nope: torch.Tensor, q_rope: torch.Tensor, c_kv: torch.Tensor, k_rope: torch.Tensor, sm_scale: float):
    # [B, H, 512] x [B, S, 512]^T + [B, H, 64] x [B, S, 64]^T
    scores = (
        torch.matmul(q_nope.float(), c_kv.float().transpose(-1, -2))
        + torch.matmul(q_rope.float(), k_rope.float().transpose(-1, -2))
    ) * sm_scale
    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, c_kv.float()).to(torch.bfloat16)


def eager_ssm_scan(u, dt, A, B_in, C_in, D_skip):
    B, L, D = u.shape
    N = A.shape[1]
    h = torch.zeros((B, D, N), device=u.device, dtype=torch.float32)
    outs = []
    uf, dtf = u.float(), dt.float()
    Bf, Cf = B_in.float(), C_in.float()
    for t in range(L):
        dA = torch.exp(dtf[:, t, :].unsqueeze(-1) * A.unsqueeze(0))
        h = dA * h + (dtf[:, t, :] * uf[:, t, :]).unsqueeze(-1) * Bf[:, t, :].unsqueeze(1)
        yt = (h * Cf[:, t, :].unsqueeze(1)).sum(dim=-1) + D_skip.unsqueeze(0) * uf[:, t, :]
        outs.append(yt)
    return torch.stack(outs, dim=1).to(torch.bfloat16), h


def main() -> None:
    device = torch.device("musa:0")
    torch.musa.set_device(device)
    load_mla_ssm_lib(force_rebuild=True)

    # -------------------------------------------------------------------------
    # Part 1: DeepSeek-V3 Absorbed MLA Decode (H=128 heads, d_latent=512, d_rope=64)
    # -------------------------------------------------------------------------
    print("=== Part 1: DeepSeek-V3 Absorbed MLA Decode (H=128, d_latent=512, d_rope=64, 56.9x KV savings vs MHA) ===")
    print(f"{'SeqLen':>8} | {'Eager us':>9} | {'MLA-S4000 us':>12} | {'Speedup':>8} | {'Cosine':>9} | {'MaxErr':>8} | {'KV MB/L':>8}")
    print("-" * 78)

    H = 128
    sm_scale = 1.0 / math.sqrt(192.0)
    mla_rows = []
    for S in [4096, 16384, 32768, 65536]:
        torch.manual_seed(42)
        qn = torch.randn((1, H, 512), device=device, dtype=torch.bfloat16) * 0.2
        qr = torch.randn((1, H, 64), device=device, dtype=torch.bfloat16) * 0.2
        ckv = torch.randn((1, S, 512), device=device, dtype=torch.bfloat16) * 0.2
        kr = torch.randn((1, S, 64), device=device, dtype=torch.bfloat16) * 0.2

        splits = 16 if S <= 8192 else 32
        ws = (
            torch.empty((1, H, 512), dtype=torch.bfloat16, device=device),
            torch.empty((1, H, splits, 512), dtype=torch.float32, device=device),
            torch.empty((1, H, splits), dtype=torch.float32, device=device),
            torch.empty((1, H, splits), dtype=torch.float32, device=device),
        )
        ref = eager_mla(qn, qr, ckv, kr, sm_scale)
        out = mla_absorbed_decode(qn, qr, ckv, kr, num_splits=splits, sm_scale=sm_scale, workspace=ws)
        torch.musa.synchronize(device)

        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        max_err = (out.float() - ref.float()).abs().max().item()

        t_eager = bench(lambda: eager_mla(qn, qr, ckv, kr, sm_scale), device, warmup=5, iters=20)
        t_mla = bench(lambda: mla_absorbed_decode(qn, qr, ckv, kr, num_splits=splits, sm_scale=sm_scale, workspace=ws), device, warmup=10, iters=30)
        sp = t_eager / t_mla
        kv_mb = S * (512 + 64) * 2 / 1e6

        print(f"{S:>8} | {t_eager:>9.1f} | {t_mla:>12.1f} | {sp:>7.2f}x | {cos:>9.6f} | {max_err:>8.5f} | {kv_mb:>7.1f}M")
        mla_rows.append(
            {
                "seq_len": S,
                "num_heads": H,
                "eager_us": round(t_eager, 1),
                "mla_s4000_us": round(t_mla, 1),
                "speedup": round(sp, 2),
                "cosine_sim": round(cos, 6),
                "max_abs_err": round(max_err, 5),
                "mla_kv_mb_per_layer": round(kv_mb, 2),
                "mha_kv_mb_per_layer": round(S * H * 128 * 2 * 2 / 1e6, 2),
            }
        )
        del qn, qr, ckv, kr, ws, ref, out
        torch.musa.empty_cache()

    # -------------------------------------------------------------------------
    # Part 2: Mamba-2 / Selective SSM Single-Kernel Register-Recurrent Scan
    # -------------------------------------------------------------------------
    print("\n=== Part 2: Mamba / Selective SSM Single-Kernel Scan (vs PyTorch Eager Recurrence) ===")
    print(f"{'Config (B,L,D,N)':<24} | {'Eager ms':>10} | {'S4000 us':>10} | {'Speedup':>9} | {'Cosine':>9} | {'MaxErr':>8}")
    print("-" * 82)

    ssm_configs = [
        (1, 1024, 2048, 16),
        (1, 2048, 2048, 16),
        (1, 4096, 2048, 16),
        (2, 2048, 4096, 16),
        (1, 2048, 2048, 64),
    ]
    ssm_rows = []
    for B, L, D, N in ssm_configs:
        torch.manual_seed(7)
        u = torch.randn((B, L, D), device=device, dtype=torch.bfloat16) * 0.5
        dt = (torch.rand((B, L, D), device=device, dtype=torch.float32) * 0.08 + 0.01).to(torch.bfloat16)
        A = -(torch.rand((D, N), device=device, dtype=torch.float32) * 2.0 + 0.5)
        B_in = torch.randn((B, L, N), device=device, dtype=torch.bfloat16) * 0.2
        C_in = torch.randn((B, L, N), device=device, dtype=torch.bfloat16) * 0.2
        D_skip = torch.ones((D,), device=device, dtype=torch.float32)

        y_out = torch.empty_like(u)
        h_fin = torch.empty((B, D, N), device=device, dtype=torch.float32)

        ref_y, ref_h = eager_ssm_scan(u, dt, A, B_in, C_in, D_skip)
        selective_ssm_scan(u, dt, A, B_in, C_in, D_skip, y_out, h_fin)
        torch.musa.synchronize(device)

        cos = F.cosine_similarity(y_out.float().flatten(), ref_y.float().flatten(), dim=0).item()
        max_err = (y_out.float() - ref_y.float()).abs().max().item()

        # Eager takes tens to hundreds of ms -> use 2 warmup / 5 iters
        t_eager_us = bench(lambda: eager_ssm_scan(u, dt, A, B_in, C_in, D_skip), device, warmup=2, iters=4)
        t_ssm_us = bench(lambda: selective_ssm_scan(u, dt, A, B_in, C_in, D_skip, y_out, h_fin), device, warmup=10, iters=40)
        sp = t_eager_us / t_ssm_us

        label = f"B={B},L={L},D={D},N={N}"
        print(f"{label:<24} | {t_eager_us/1000:>9.2f}m | {t_ssm_us:>9.1f}u | {sp:>8.1f}x | {cos:>9.6f} | {max_err:>8.5f}")
        ssm_rows.append(
            {
                "B": B,
                "L": L,
                "D": D,
                "D_state": N,
                "eager_ms": round(t_eager_us / 1000.0, 2),
                "s4000_us": round(t_ssm_us, 1),
                "speedup": round(sp, 2),
                "cosine_sim": round(cos, 6),
                "max_abs_err": round(max_err, 5),
            }
        )
        del u, dt, A, B_in, C_in, D_skip, y_out, h_fin, ref_y, ref_h
        torch.musa.empty_cache()

    out_path = Path("results/phase8b_mla_and_ssm.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "phase8b_mla_and_ssm",
        "device": torch.musa.get_device_name(device),
        "mla_kv_compression_vs_mha": 56.89,
        "max_mla_speedup": max(r["speedup"] for r in mla_rows),
        "max_ssm_speedup": max(r["speedup"] for r in ssm_rows),
        "mla_results": mla_rows,
        "ssm_results": ssm_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
